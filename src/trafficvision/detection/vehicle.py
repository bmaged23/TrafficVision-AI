"""RF-DETR vehicle inference."""

import cv2
from PIL import Image
from trafficvision.tracking.bytetrack import TRACK_LOW


class RFDETRVehicles:
    """RF-DETR Medium vehicle detector (classes: bicycle, car, motorcycle, bus, truck)."""

    def __init__(self, path, conf: float) -> None:
        from rfdetr import RFDETR

        self.model = RFDETR.from_checkpoint(str(path))
        self.conf = conf
        cn = getattr(self.model, "class_names", None)
        self.names = dict(cn) if isinstance(cn, dict) else dict(enumerate(cn))

    def __call__(self, frame_bgr) -> list[dict]:
        det = self.model.predict(
            Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)),
            threshold=min(self.conf, TRACK_LOW),
        )
        conf = (
            det.confidence.tolist()
            if det.confidence is not None
            else [1.0] * len(det.xyxy)
        )
        return [
            {
                "xy": [float(v) for v in xy],
                "label": str(self.names[int(c)]),
                "cls": int(c),
                "conf": float(s),
            }
            for xy, c, s in zip(det.xyxy.tolist(), det.class_id.tolist(), conf)
        ]
