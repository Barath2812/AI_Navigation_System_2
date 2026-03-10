This folder contains the TFLite model file(s) required by the Flutter app.

## Available models

| File | Size | Purpose |
|------|------|---------|
| `yolov8n_float32.tflite` | ~12 MB | YOLOv8n object detection (80 COCO classes) |

## Adding depth estimation (optional)

To enable depth estimation, export MiDaS Small to TFLite and place it here:

    midas_small.tflite  (~15 MB)

Then uncomment the asset entry in `pubspec.yaml` and the app will
automatically load it.

## How to export YOLOv8n to TFLite (for reference)

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=tflite imgsz=640
```

This produces `yolov8n_float32.tflite` which should be copied here.
