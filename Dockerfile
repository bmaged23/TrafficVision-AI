FROM python:3.13.18-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    KERAS_BACKEND=torch \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    XDG_CACHE_HOME=/tmp/trafficvision-cache \
    YOLO_AUTOINSTALL=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY docker/requirements-v5.txt /tmp/requirements-v5.txt
RUN python -m pip install --no-cache-dir --only-binary=:all: \
        --extra-index-url https://download.pytorch.org/whl/cu126 \
        -r /tmp/requirements-v5.txt \
    && python -m pip check

COPY scripts/annotate_traffic_v5.py scripts/annotate_traffic_video.py scripts/v5_train_verifier.py scripts/
COPY trafficvision/api.py trafficvision/
COPY release/v5-manifest.json release/
COPY scripts/release/v5_artifacts.py scripts/release/
COPY trafficvision/overlay.py trafficvision/plate_ocr.py trafficvision/plate_selection.py trafficvision/v5_recovery.py trafficvision/v5_temporal.py trafficvision/
COPY configs/video-demo.json configs/
COPY docs/v5-baseline.json docs/

COPY data/staged/vehicle-runs-rfdetr-v1/best_vehicle_rfdetr_medium.pth data/staged/vehicle-runs-rfdetr-v1/
COPY data/staged/v4/download/plate_v4/weights/best.pt data/staged/v4/download/plate_v4/weights/
COPY data/staged/v5/vertical/trial.pt data/staged/v5/vertical/
COPY data/staged/ocr-finetune/models/model.yaml data/staged/ocr-finetune/models/plate.yaml data/staged/ocr-finetune/models/
COPY experiments/m2/ocr-model/best.keras experiments/m2/ocr-model/
COPY experiments/m2/ocr-blend-v4e3-a70/model.keras experiments/m2/ocr-blend-v4e3-a70/

RUN --network=none python scripts/release/v5_artifacts.py verify
RUN --network=none python scripts/annotate_traffic_v5.py --help \
    && rm -rf /tmp/Ultralytics /tmp/matplotlib /tmp/trafficvision-cache
ENTRYPOINT ["python", "/app/scripts/annotate_traffic_v5.py", "--device", "cuda:0"]
