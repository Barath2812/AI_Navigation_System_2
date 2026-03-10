// object_detection.dart
// Runs YOLOv8n TFLite inference on a CameraImage frame.
// Model: assets/models/yolov8n_float32.tflite
// Output: List of DetectedObject with label, confidence, bounding box.

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

import '../config.dart';

class DetectedObject {
  final String label;
  final double confidence;

  /// [x1, y1, x2, y2] in original frame pixel coordinates
  final List<int> boundingBox;

  double distance;
  String direction;

  DetectedObject({
    required this.label,
    required this.confidence,
    required this.boundingBox,
    this.distance = -1.0,
    this.direction = 'center',
  });
}

class ObjectDetector {
  Interpreter? _interpreter;
  bool _isLoaded = false;

  /// Call once before using detect().
  Future<void> loadModel() async {
    if (_isLoaded) return;
    try {
      _interpreter = await Interpreter.fromAsset(yoloModelPath);
      _isLoaded = true;
      debugPrint('[ObjectDetector] YOLOv8n TFLite loaded OK');
      _logTensorShapes();
    } catch (e) {
      debugPrint('[ObjectDetector] Failed to load model: $e');
    }
  }

  void _logTensorShapes() {
    if (_interpreter == null) return;
    final inShape = _interpreter!.getInputTensor(0).shape;
    final outShape = _interpreter!.getOutputTensor(0).shape;
    debugPrint('[ObjectDetector] Input shape : $inShape');
    debugPrint('[ObjectDetector] Output shape: $outShape');
  }

  /// Runs YOLO inference on [image] and returns detected objects.
  /// [frameWidth] and [frameHeight] are the original camera frame dimensions.
  Future<List<DetectedObject>> detect(
    CameraImage image,
    int frameWidth,
    int frameHeight,
  ) async {
    if (!_isLoaded || _interpreter == null) return [];

    try {
      // 1. Convert CameraImage (YUV420) → RGB img.Image
      final rgbImage = _cameraImageToRgb(image);

      // 2. Resize to 640×640
      final resized = img.copyResize(
        rgbImage,
        width: yoloInputSize,
        height: yoloInputSize,
        interpolation: img.Interpolation.linear,
      );

      // 3. Build input tensor: shape [1, 640, 640, 3], float32 [0, 1]
      //    tflite_flutter expects a nested List that matches the shape.
      final inputBuffer = _buildInputBuffer(resized);

      // 4. Prepare output tensor.
      //    YOLOv8n float32 TFLite output shape: [1, 84, 8400]
      //    (same layout as the ONNX export: 84 rows × 8400 boxes)
      final outputShape = _interpreter!.getOutputTensor(0).shape;
      final outputBuffer = _allocateOutput(outputShape);

      // 5. Run inference
      _interpreter!.run(inputBuffer, outputBuffer);

      // 6. Parse detections
      return _parseOutput(outputBuffer, outputShape, frameWidth, frameHeight);
    } catch (e) {
      debugPrint('[ObjectDetector] Error during detect: $e');
      return [];
    }
  }

  // ── Input helpers ───────────────────────────────────────────────────────

  /// Convert CameraImage YUV420 → RGB img.Image.
  img.Image _cameraImageToRgb(CameraImage image) {
    final yPlane = image.planes[0];
    final uPlane = image.planes[1];
    final vPlane = image.planes[2];
    final width = image.width;
    final height = image.height;

    final result = img.Image(width: width, height: height);

    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        final yVal = yPlane.bytes[y * yPlane.bytesPerRow + x];

        final uvIndex =
            (y ~/ 2) * uPlane.bytesPerRow + (x ~/ 2) * uPlane.bytesPerPixel!;
        final uVal = uPlane.bytes[uvIndex] - 128;
        final vVal = vPlane.bytes[uvIndex] - 128;

        final r = (yVal + 1.370705 * vVal).round().clamp(0, 255);
        final g =
            (yVal - 0.337633 * uVal - 0.698001 * vVal).round().clamp(0, 255);
        final b = (yVal + 1.732446 * uVal).round().clamp(0, 255);

        result.setPixelRgb(x, y, r, g, b);
      }
    }
    return result;
  }

  /// Build a List<List<List<List<double>>>> of shape [1, H, W, 3] for TFLite.
  List _buildInputBuffer(img.Image image) {
    final h = yoloInputSize;
    final w = yoloInputSize;
    // Batch of 1
    return [
      List.generate(h, (y) {
        return List.generate(w, (x) {
          final pixel = image.getPixel(x, y);
          return [pixel.r / 255.0, pixel.g / 255.0, pixel.b / 255.0];
        });
      }),
    ];
  }

  // ── Output helpers ──────────────────────────────────────────────────────

  /// Allocate a zeroed nested list matching [shape].
  dynamic _allocateOutput(List<int> shape) {
    if (shape.length == 1) {
      return List<double>.filled(shape[0], 0.0);
    }
    return List.generate(
      shape[0],
      (_) => _allocateOutput(shape.sublist(1)),
    );
  }

  /// Parse YOLO output into DetectedObject list.
  ///
  /// Supported output layouts:
  ///   • `[1, 84, N]`  — channels-first  (typical ONNX-exported TFLite)
  ///   • `[1, N, 84]`  — channels-last   (some conversion tools)
  List<DetectedObject> _parseOutput(
    dynamic outputBuffer,
    List<int> shape,
    int frameWidth,
    int frameHeight,
  ) {
    // shape[0] is always the batch dimension (1).
    // Detect layout from remaining dims.
    final dim1 = shape[1];
    final dim2 = shape[2];

    final bool channelsFirst = dim1 == 84; // [1, 84, N]
    final int numBoxes = channelsFirst ? dim2 : dim1;

    /// Helper to extract a value from nested list by [row, col]
    /// using the correct layout order.
    double get(List batch, int row, int col) {
      if (channelsFirst) {
        return (batch[row] as List)[col] as double;
      } else {
        return (batch[col] as List)[row] as double;
      }
    }

    final batch = (outputBuffer as List)[0] as List;
    final results = <DetectedObject>[];
    final scaleX = frameWidth / yoloInputSize;
    final scaleY = frameHeight / yoloInputSize;

    for (int i = 0; i < numBoxes; i++) {
      final cx = get(batch, 0, i);
      final cy = get(batch, 1, i);
      final w  = get(batch, 2, i);
      final h  = get(batch, 3, i);

      double maxConf = 0.0;
      int classId = 0;
      for (int c = 4; c < 84; c++) {
        final score = get(batch, c, i);
        if (score > maxConf) {
          maxConf = score;
          classId = c - 4;
        }
      }

      if (maxConf < objectConfidenceThreshold) continue;
      if (classId >= cocoClasses.length) continue;

      final x1 = ((cx - w / 2) * scaleX).round().clamp(0, frameWidth);
      final y1 = ((cy - h / 2) * scaleY).round().clamp(0, frameHeight);
      final x2 = ((cx + w / 2) * scaleX).round().clamp(0, frameWidth);
      final y2 = ((cy + h / 2) * scaleY).round().clamp(0, frameHeight);

      results.add(DetectedObject(
        label: cocoClasses[classId],
        confidence: maxConf,
        boundingBox: [x1, y1, x2, y2],
      ));
    }

    return results;
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _isLoaded = false;
  }
}
