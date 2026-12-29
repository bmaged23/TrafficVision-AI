"""Compare V4 detections with frozen V5 verifier on the first minute."""

from trafficvision.detection.vehicle import RFDETRVehicles
from trafficvision.detection.plate import plates_on_vehicles
from trafficvision.tracking.bytetrack import VehicleTracker
from trafficvision.paths import DEFAULT_VEHICLE_MODEL
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import cv2
import json
from types import SimpleNamespace
import torch
import math
from trafficvision.verification.model import build_model, Crops, LABELS

d = Path("data/staged/v5")
src = "data/staged/video-demo/traffic-full.mp4"


def main(source=src, name="minute", limit=None, verifier="pilot.pt"):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    ck = torch.load(d / verifier, map_location="cpu", weights_only=True)
    assert ck["labels"] == LABELS and ck["imagenet_normalization"] and ck["linear_head"]
    print(source, flush=True)
    net = build_model()
    net.classifier = torch.nn.Linear(net.classifier[0].in_features, 2)
    net.load_state_dict(ck["state_dict"])
    net.cuda().eval()
    transform = Crops([], True).transform
    args = SimpleNamespace(
        **json.loads(Path("configs/inference/video-demo.json").read_text()),
        plate_imgsz=640,
        device="cuda:0",
        audit=None,
        sharpness_vote=False,
    )
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert fps > 0
    vehicles = RFDETRVehicles(DEFAULT_VEHICLE_MODEL, args.vehicle_conf)
    tracker = VehicleTracker(args.vehicle_conf, fps, 1)
    plate = SimpleNamespace(
        detector=YOLO("data/staged/v4/download/plate_v4/weights/best.pt"),
        read_box=lambda *_: None,
    )
    with (d / (name + ".jsonl")).open("w", buffering=1) as out:
        for i in range(limit or math.ceil(fps * 60)):
            ok, frame = cap.read()
            assert ok
            cars = tracker(vehicles(frame))
            h, w = frame.shape[:2]
            boxes = plates_on_vehicles(frame, None, cars, plate, args, w, h)
            patches = []
            for p in boxes:
                x, y, r, b = p["box"]
                patch = frame[
                    max(0, int(y)) : math.ceil(b), max(0, int(x)) : math.ceil(r)
                ]
                patches.append(
                    transform(Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)))
                )
            if patches:
                with torch.inference_mode():
                    scores = net(torch.stack(patches).cuda()).softmax(1)[:, 1].tolist()
                for p, score in zip(boxes, scores):
                    p["score"] = score
            print(json.dumps([i, [[v["id"], v["xy"]] for v in cars], boxes]), file=out)
            if i % 25 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    import sys

    if "--external" in sys.argv:
        for clip in ("street", "highway"):
            main(
                str(d / "check" / (clip + ".mp4")),
                "check/" + clip,
                120,
                "baseline-vertical/trial.pt",
            )
    else:
        main()
