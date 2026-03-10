// depth_estimation.dart
// Runs MiDaS Small TFLite inference on a CameraImage frame.
// Model: assets/models/midas_small.tflite  (add this file to enable depth)
// Output: a Float32List depth map (flattened midasInputSize × midasInputSize).
//
// If the model asset is missing, estimateDepth() returns a flat neutral map
// so the rest of the app continues to work without depth information.

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

import '../config.dart';

class DepthEstimator {
  Interpreter? _interpreter;
  bool _isLoaded = false;

  /// Call once before using estimateDepth().
  /// Silently skips loading if the model asset is not bundled yet.
  Future<void> loadModel() async {
    if (_isLoaded) return;
    try {
      _interpreter = await Interpreter.fromAsset(midasModelPath);
      _isLoaded = true;
      debugPrint('[DepthEstimator] MiDaS Small TFLite loaded OK');
      final inShape  = _interpreter!.getInputTensor(0).shape;
      final outShape = _interpreter!.getOutputTensor(0).shape;
      debugPrint('[DepthEstimator] Input shape : $inShape');
      debugPrint('[DepthEstimator] Output shape: $outShape');
    } catch (e) {
      // Model not bundled yet — depth estimation is disabled.
      debugPrint('[DepthEstimator] Model not available, depth disabled: $e');
    }
  }

  /// Runs MiDaS inference on [image].
  /// Returns a flattened [midasInputSize × midasInputSize] Float32List
  /// where each value is a relative inverse-depth (higher = closer).
  /// Returns a zeroed map if the model was not loaded.
  Future<Float32List> estimateDepth(CameraImage image) async {
    final empty = Float32List(midasInputSize * midasInputSize);
    if (!_isLoaded || _interpreter == null) return empty;

    try {
      // 1. Convert CameraImage → RGB img.Image
      final rgbImage = _cameraImageToRgb(image);

      // 2. Resize to midasInputSize × midasInputSize (default 256×256)
      final resized = img.copyResize(
        rgbImage,
        width: midasInputSize,
        height: midasInputSize,
        interpolation: img.Interpolation.linear,
      );

      // 3. Build input: shape [1, H, W, 3], ImageNet-normalised float32
      final inputBuffer = _buildInputBuffer(resized);

      // 4. Allocate output tensor
      final outputShape = _interpreter!.getOutputTensor(0).shape;
      final outputBuffer = _allocateOutput(outputShape);

      // 5. Run inference
      _interpreter!.run(inputBuffer, outputBuffer);

      // 6. Flatten output to Float32List
      return _flattenOutput(outputBuffer);
    } catch (e) {
      debugPrint('[DepthEstimator] Error during estimateDepth: $e');
      return empty;
    }
  }

  /// Sample the depth value at pixel (x, y) of the original camera frame,
  /// remapped into the midasInputSize depth map coordinate space.
  static double getDepthAt(
    Float32List depthMap,
    double x,
    double y,
    int frameWidth,
    int frameHeight,
  ) {
    final mx =
        ((x / frameWidth) * midasInputSize).clamp(0, midasInputSize - 1).toInt();
    final my =
        ((y / frameHeight) * midasInputSize).clamp(0, midasInputSize - 1).toInt();
    return depthMap[my * midasInputSize + mx].toDouble();
  }

  // ── Input helpers ───────────────────────────────────────────────────────

  img.Image _cameraImageToRgb(CameraImage image) {
    final yPlane = image.planes[0];
    final uPlane = image.planes[1];
    final vPlane = image.planes[2];
    final width  = image.width;
    final height = image.height;

    final result = img.Image(width: width, height: height);

    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        final yVal = yPlane.bytes[y * yPlane.bytesPerRow + x];
        final uvIdx =
            (y ~/ 2) * uPlane.bytesPerRow + (x ~/ 2) * uPlane.bytesPerPixel!;
        final uVal = uPlane.bytes[uvIdx] - 128;
        final vVal = vPlane.bytes[uvIdx] - 128;

        final r = (yVal + 1.370705 * vVal).round().clamp(0, 255);
        final g = (yVal - 0.337633 * uVal - 0.698001 * vVal)
            .round()
            .clamp(0, 255);
        final b = (yVal + 1.732446 * uVal).round().clamp(0, 255);

        result.setPixelRgb(x, y, r, g, b);
      }
    }
    return result;
  }

  ///   ImageNet mean/std normalisation: mean `[0.485, 0.456, 0.406]`,
  ///   std `[0.229, 0.224, 0.225]`.
  List _buildInputBuffer(img.Image image) {
    const mean = [0.485, 0.456, 0.406];
    const std  = [0.229, 0.224, 0.225];
    final h = midasInputSize;
    final w = midasInputSize;

    return [
      List.generate(h, (y) {
        return List.generate(w, (x) {
          final pixel = image.getPixel(x, y);
          return [
            (pixel.r / 255.0 - mean[0]) / std[0],
            (pixel.g / 255.0 - mean[1]) / std[1],
            (pixel.b / 255.0 - mean[2]) / std[2],
          ];
        });
      }),
    ];
  }

  // ── Output helpers ──────────────────────────────────────────────────────

  dynamic _allocateOutput(List<int> shape) {
    if (shape.length == 1) return List<double>.filled(shape[0], 0.0);
    return List.generate(shape[0], (_) => _allocateOutput(shape.sublist(1)));
  }

  /// Flatten arbirary-depth nested list to Float32List.
  Float32List _flattenOutput(dynamic raw) {
    final flat = <double>[];
    void flatten(dynamic val) {
      if (val is List) {
        for (final v in val) {
          flatten(v);
        }
      } else {
        flat.add((val as num).toDouble());
      }
    }
    flatten(raw);
    final result = Float32List(midasInputSize * midasInputSize);
    for (int i = 0; i < result.length && i < flat.length; i++) {
      result[i] = flat[i];
    }
    return result;
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _isLoaded = false;
  }
}
