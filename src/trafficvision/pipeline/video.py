"""Annotate every frame with the frozen V5 recovery pipeline and batched OCR."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
from queue import Full, Queue
import subprocess
from threading import Event
import time
from types import SimpleNamespace

import os

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import cv2
from trafficvision.paths import (
    DEFAULT_OCR_MODEL,
    DEFAULT_VEHICLE_MODEL,
    DEFAULT_PLATE_MODEL,
    DEFAULT_VERIFIER,
    VIDEO_CONFIG,
    BASELINE,
)
from trafficvision.recognition.ocr import PlateOCR
from trafficvision.detection.vehicle import RFDETRVehicles
from trafficvision.detection.plate import plates_on_vehicles
from trafficvision.tracking.bytetrack import VehicleTracker
from PIL import Image
import torch

from trafficvision.visualization.overlay import CarPlates, draw_frame
from trafficvision.verification.recovery import recover_batches
from trafficvision.verification.model import Crops, IMAGE_SIZE, LABELS, build_model


OCR_BATCH_FRAMES = 16


def prefetch_frames(cap: cv2.VideoCapture, limit: int, depth: int = 4):
    """Read ahead on a single decoder thread with a bounded queue."""
    queue = Queue(maxsize=depth)
    stop = Event()

    def enqueue(item):
        while not stop.is_set():
            try:
                queue.put(item, timeout=0.1)
                return True
            except Full:
                continue
        return False

    def decode():
        try:
            for index in range(limit):
                if stop.is_set():
                    break
                ok, frame = cap.read()
                if not ok or not enqueue((index, frame)):
                    break
        finally:
            enqueue(None)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(decode)
        try:
            while (item := queue.get()) is not None:
                yield item
            future.result()
        finally:
            stop.set()


def load_verifier(path: Path, device: str) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        checkpoint["labels"] != LABELS
        or tuple(checkpoint["image_size"]) != IMAGE_SIZE
        or not checkpoint["imagenet_normalization"]
        or not checkpoint["linear_head"]
    ):
        raise ValueError(
            f"{path} lacks the frozen V5 verifier preprocessing or classifier"
        )
    net = build_model()
    net.classifier = torch.nn.Linear(net.classifier[0].in_features, len(LABELS))
    net.load_state_dict(checkpoint["state_dict"])
    return net.to(device).eval()


def detect_frames(frames, vehicles, tracker, reader, verifier, args, pending):
    transform = Crops([], True).transform
    for index, frame in frames:
        cars = tracker(vehicles(frame))
        height, width = frame.shape[:2]
        plates = plates_on_vehicles(frame, None, cars, reader, args, width, height)
        if plates:
            crops = []
            for plate in plates:
                x, y, right, bottom = plate["box"]
                crop = frame[
                    max(0, int(y)) : math.ceil(bottom),
                    max(0, int(x)) : math.ceil(right),
                ]
                crops.append(
                    transform(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
                )
            with torch.inference_mode():
                scores = (
                    verifier(torch.stack(crops).to(args.device))
                    .softmax(1)[:, 1]
                    .tolist()
                )
            for plate, score in zip(plates, scores, strict=True):
                plate["score"] = score
        pending[index] = (frame, cars, plates)
        yield index, [(car["id"], car["xy"]) for car in cars], plates


def read_accepted(batch, pending, reader, min_width):
    """Use one OCR call for the accepted, eligible crops of up to 16 frames."""
    frames = []
    for index, decisions in batch:
        frame, cars, proposals = pending.pop(index)
        plates = [
            plate for plate, keep in zip(proposals, decisions, strict=True) if keep
        ]
        frames.append((index, frame, cars, plates))

    targets = []

    def inputs():
        for _, frame, _, plates in frames:
            eligible = [
                plate
                for plate in plates
                if plate["box"][2] - plate["box"][0] >= min_width
            ]
            if eligible:
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                for plate in eligible:
                    targets.append(plate)
                    yield image, plate["box"]

    readings = reader.read_boxes(inputs())
    for plate, text in zip(targets, readings, strict=True):
        plate["text"], plate["text_alt"] = text or ("", None)
    return frames


@contextmanager
def video_encoder(output, fps, width, height):
    rate = str(Fraction(fps).limit_denominator(100000))
    with subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            rate,
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ],
        stdin=subprocess.PIPE,
    ) as encoder:
        try:
            yield encoder.stdin
        finally:
            encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg could not write {output}")


def render_frames(batches, video, log, min_reads, limit):
    votes = CarPlates(min_reads)
    seen = set()
    queued = deque()
    start = time.monotonic()

    def render(frame, vehicles, plates, total):
        draw_frame(frame, vehicles, plates, total)
        video.write(memoryview(frame).cast("B"))

    with ThreadPoolExecutor(max_workers=1) as pool:
        for batch in batches:
            for index, frame, cars, plates in batch:
                seen.update(car["id"] for car in cars)
                for plate in plates:
                    track = plate["car"]
                    x, y, right, bottom = plate["box"]
                    votes.add(track, plate["text"], right - x)
                    if log is not None:
                        log.writerow(
                            [
                                index,
                                track,
                                x,
                                y,
                                right,
                                bottom,
                                plate["confidence"],
                                plate["score"],
                                plate["text"],
                                votes.text(track),
                            ]
                        )
                overlay = [
                    {
                        "xy": car["xy"],
                        "label": car["label"],
                        "num": car["id"],
                        "text": votes.text(car["id"]),
                    }
                    for car in cars
                ]
                if len(queued) == 4:
                    queued.popleft().result()
                queued.append(pool.submit(render, frame, overlay, plates, len(seen)))
            if (index + 1) % (OCR_BATCH_FRAMES * 4) == 0:
                print(
                    f"Processed {index + 1}/{limit} frames in {time.monotonic() - start:.1f}s",
                    flush=True,
                )
        for future in queued:
            future.result()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--vehicle-model", type=Path, default=DEFAULT_VEHICLE_MODEL)
    parser.add_argument("--plate-model", type=Path, default=DEFAULT_PLATE_MODEL)
    parser.add_argument("--ocr-model", type=Path, default=DEFAULT_OCR_MODEL)
    parser.add_argument("--verifier", type=Path, default=DEFAULT_VERIFIER)
    parser.add_argument(
        "--log-csv", type=Path, help="write accepted boxes, raw OCR and votes"
    )
    args = parser.parse_args()
    if args.seconds is not None and (
        not math.isfinite(args.seconds) or args.seconds <= 0
    ):
        parser.error("--seconds must be finite and positive")
    for option in ("vehicle_model", "plate_model", "ocr_model", "verifier"):
        if not getattr(args, option).is_file():
            parser.error(
                f"--{option.replace('_', '-')} file not found: {getattr(args, option)}"
            )
    output_paths = [
        path.resolve()
        for path in (args.input, args.output, args.log_csv)
        if path is not None
    ]
    if len(set(output_paths)) != len(output_paths):
        parser.error("input, output and log must use different paths")

    config = json.loads(VIDEO_CONFIG.read_text())
    detector_args = SimpleNamespace(
        **config,
        device=args.device,
        plate_imgsz=640,
        audit=None,
        sharpness_vote=False,
    )
    threshold = json.loads(BASELINE.read_text())["threshold"]
    cv2.setNumThreads(1)
    torch.set_num_threads(2)

    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(args.input))
        stack.callback(cap.release)
        if not cap.isOpened():
            raise ValueError(f"Cannot open input video {args.input}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
            raise ValueError("Invalid video dimensions or frame rate")
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        limit = (
            math.ceil(fps * args.seconds)
            if args.seconds is not None
            else (count or 2**63 - 1)
        )
        if count > 0:
            limit = min(limit, count)

        vehicles = RFDETRVehicles(args.vehicle_model, detector_args.vehicle_conf)
        tracker = VehicleTracker(detector_args.vehicle_conf, fps, stride=1)
        reader = PlateOCR(
            confidence=detector_args.plate_conf,
            device=args.device,
            ocr_model=args.ocr_model,
            plate_model=args.plate_model,
        )
        verifier = load_verifier(args.verifier, args.device)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        video = stack.enter_context(video_encoder(args.output, fps, width, height))
        log = None
        if args.log_csv is not None:
            args.log_csv.parent.mkdir(parents=True, exist_ok=True)
            log = csv.writer(stack.enter_context(args.log_csv.open("w", newline="")))
            log.writerow(
                [
                    "frame",
                    "track",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                    "detector",
                    "verifier",
                    "text",
                    "voted",
                ]
            )

        frames = stack.enter_context(closing(prefetch_frames(cap, limit)))
        pending = {}
        detections = detect_frames(
            frames, vehicles, tracker, reader, verifier, detector_args, pending
        )
        decisions = recover_batches(detections, threshold, batch_size=OCR_BATCH_FRAMES)
        recognized = (
            read_accepted(batch, pending, reader, detector_args.ocr_min_width)
            for batch in decisions
        )
        render_frames(recognized, video, log, detector_args.min_plate_reads, limit)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
