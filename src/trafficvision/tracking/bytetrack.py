"""ByteTrack adapter for vehicle dictionaries."""

TRACK_LOW = 0.3  # vehicle boxes down to this score are passed to the tracker to keep existing tracks alive


class _Dets:
    """Minimal detections object in the form Ultralytics' ByteTrack expects."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls

    @property
    def xywh(self):
        import numpy as np

        x = self.xyxy
        return (
            np.stack(
                [
                    (x[:, 0] + x[:, 2]) / 2,
                    (x[:, 1] + x[:, 3]) / 2,
                    x[:, 2] - x[:, 0],
                    x[:, 3] - x[:, 1],
                ],
                1,
            )
            if len(x)
            else np.zeros((0, 4))
        )

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, i):
        return _Dets(self.xyxy[i], self.conf[i], self.cls[i])


class VehicleTracker:
    """Give every vehicle a stable ID across frames (ByteTrack: box overlap plus motion prediction)."""

    def __init__(self, conf, fps, stride, id_offset=0):
        self.id_offset = id_offset
        from types import SimpleNamespace
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.t = BYTETracker(
            SimpleNamespace(
                track_high_thresh=conf,
                track_low_thresh=TRACK_LOW,
                new_track_thresh=conf,
                track_buffer=max(1, int(2 * fps / stride)),
                match_thresh=0.8,
                fuse_score=True,
            )
        )

    def __call__(self, veh: list[dict]) -> list[dict]:
        import numpy as np

        if not veh:
            self.t.update(_Dets(np.zeros((0, 4)), np.zeros(0), np.zeros(0)))
            return []
        d = _Dets(
            np.array([v["xy"] for v in veh], float),
            np.array([v.get("conf", 1.0) for v in veh], float),
            np.array([v.get("cls", 0) for v in veh], float),
        )
        out = []
        for row in self.t.update(d):
            v = dict(veh[int(row[7])])
            v["id"] = int(row[4]) + self.id_offset
            out.append(v)
        return out
