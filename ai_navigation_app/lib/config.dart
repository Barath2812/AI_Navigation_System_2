// config.dart — Central constants for the AI Navigation app.

// ── Detection thresholds ──────────────────────────────────────────────────
const double objectConfidenceThreshold = 0.5;
const double safeDistanceThreshold = 1.5; // metres
const double stopDistanceThreshold = 0.7; // metres

// ── Model input sizes ─────────────────────────────────────────────────────
const int yoloInputSize = 640;   // YOLOv8n requires 640×640 input
const int midasInputSize = 256;  // Reserved for depth model (not yet loaded)

// ── Asset paths ───────────────────────────────────────────────────────────
const String yoloModelPath  = 'assets/models/yolov8n_float32.tflite';
// MiDaS TFLite not yet available — depth estimation is disabled until added.
const String midasModelPath = 'assets/models/midas_small.tflite';

// ── Inference throttle ────────────────────────────────────────────────────
/// Run full pipeline at most once per this many milliseconds.
const int inferenceThrottleMs = 1000;

// ── COCO class names (80 classes) ─────────────────────────────────────────
const List<String> cocoClasses = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
  'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
  'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
  'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag',
  'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
  'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
  'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon',
  'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
  'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant',
  'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
  'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
  'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
  'hair drier', 'toothbrush',
];
