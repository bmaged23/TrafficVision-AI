"""Compare calibrated verifier checkpoints on the same negative holdouts."""

import csv
import torch
import cv2
from PIL import Image
from training.plate_verification.train_vertical import d, transform, build_model
from datasets.hard_negative_mining.vertical_slots import regions
from datasets.hard_negative_mining.regions import regions as details


def main():
    torch.set_num_threads(2)
    rows = list(regions("test"))
    other = list(details("test"))

    def score(net, images):
        xs = torch.stack(
            [
                transform(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
                for im in images
            ]
        )
        with torch.inference_mode():
            return net(xs).softmax(1)[:, 1].tolist()

    with (d / "vertical/V5-grille-check.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "checkpoint",
                "threshold",
                "US_kept_of_152",
                "grille_FP_of_25",
                "blurred_FP_of_25",
                "previous_FP_of_9",
                "Jeep_video_FP_of_11",
                "BMW_video_FP_of_44",
            ]
        )
        for run in ("hard", "vertical"):
            net = build_model()
            net.classifier = torch.nn.Linear(net.classifier[0].in_features, 2)
            net.load_state_dict(
                torch.load(d / run / "trial.pt", map_location="cpu", weights_only=True)[
                    "state_dict"
                ]
            )
            net.eval()
            cal = list(csv.DictReader((d / run / "V5-calibration.csv").open()))[-1]
            threshold = float(cal["threshold"])
            scores = [
                score(net, [im for im, _, _ in rows]),
                score(
                    net,
                    [
                        cv2.GaussianBlur(
                            cv2.resize(im, (30, 10), interpolation=cv2.INTER_AREA),
                            (3, 3),
                            0.65,
                        )
                        for im, _, _ in rows
                    ],
                ),
                score(net, [im for im, _ in other]),
            ]
            video = list(csv.DictReader((d / run / "V5-scaled-decisions.csv").open()))
            assert len(video) == 5178
            values = [
                run,
                threshold,
                cal["test_plates_kept"],
                *[sum(v >= threshold for v in group) for group in scores],
                *[
                    sum(
                        int(r["calibrated_history_kept"])
                        for r in video
                        if int(r["track"]) == t
                    )
                    for t in (50, 45)
                ],
            ]
            print(values)
            writer.writerow(values)


if __name__ == "__main__":
    main()
