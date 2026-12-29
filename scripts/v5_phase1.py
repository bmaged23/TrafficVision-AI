"""Evaluate short contiguous windows with frozen V5, keeping raw scores for audit."""
import sys, json, hashlib
from pathlib import Path

out=Path("data/staged/v5/Phase1")
sources={"rain":"Interstate_110*.webm","junction":"Traffic%20IP*.mp4","snow":"Roads.mp4","city":"CCTV*.mp4","night":"6.webm","bridge":"night.mp4"}
base=Path("data/staged/v5/baseline-vertical")


def check():
    meta=json.loads((base/"manifest.json").read_text())
    for name,digest in meta["files"].items():
        f=base/Path(name).name
        assert hashlib.sha256(f.read_bytes()).hexdigest()==digest
        if name.endswith((".py","video-demo.json","best.pt")):
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    return meta


if __name__=="__main__":
    from v5_video import main
    from annotate_traffic_video import DEFAULT_VEHICLE_MODEL
    meta=check()
    assert hashlib.sha256(DEFAULT_VEHICLE_MODEL.read_bytes()).hexdigest()==meta["vehicle_sha256"]
    for clip in sys.argv[1:]:
        src=next(out.glob(sources[clip]))
        main(str(src),str(out/clip),100,"baseline-vertical/trial.pt")
        print("done",clip,flush=True)
