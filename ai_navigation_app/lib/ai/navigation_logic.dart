// navigation_logic.dart
// Pure Dart port of ai_navigation_system/navigation_logic.py.
// No AI inference here — just rule-based logic from detection + depth data.

import 'package:flutter/foundation.dart';
import '../config.dart';
import 'object_detection.dart';
import 'depth_estimation.dart';

class NavigationLogic {
  /// Convert raw MiDaS inverse-depth value to approximate metres.
  /// Mirrors the Python: distance = 1000.0 / (depth_val + 1e-6)
  static double estimateDistance(double depthValue) {
    if (depthValue <= 0) return -1.0;
    final dist = 1000.0 / (depthValue + 1e-6);
    return dist.clamp(0.0, 10.0); // cap at 10 m
  }

  /// Determine if an object is to the left, center, or right of the frame.
  static String determineDirection(double xCenter, int frameWidth) {
    if (xCenter < frameWidth * 0.33) return 'left';
    if (xCenter < frameWidth * 0.66) return 'center';
    return 'right';
  }

  /// Build a human-readable navigation instruction based on distance & direction.
  static String? _warningMessage(
    String label,
    double distance,
    String direction,
  ) {
    if (distance < 0) return null;

    if (distance < stopDistanceThreshold) {
      return 'Stop. $label is very close.';
    } else if (distance < safeDistanceThreshold) {
      switch (direction) {
        case 'left':
          return '$label ahead on the left. Turn right.';
        case 'right':
          return '$label ahead on the right. Turn left.';
        default:
          return '$label ahead in the center. Obstacle ahead.';
      }
    } else {
      return 'Path is safe. Move forward.';
    }
  }

  /// Given a list of DetectedObjects (already annotated with distance/direction),
  /// return the highest-priority navigation instruction.
  static String getInstruction(
    List<DetectedObject> objects,
    int frameWidth,
    int frameHeight,
    Float32List depthMap,
  ) {
    if (objects.isEmpty) return 'Move forward.';

    // Annotate each object with distance and direction
    for (final obj in objects) {
      final x1 = obj.boundingBox[0];
      final y1 = obj.boundingBox[1];
      final x2 = obj.boundingBox[2];
      final y2 = obj.boundingBox[3];

      final xCenter = (x1 + x2) / 2.0;
      final yCenter = (y1 + y2) / 2.0;

      final depthVal = DepthEstimator.getDepthAt(
        depthMap, xCenter, yCenter, frameWidth, frameHeight,
      );
      obj.distance = estimateDistance(depthVal);
      obj.direction = determineDirection(xCenter, frameWidth);

      debugPrint(
        '[Nav] ${obj.label} | dir=${obj.direction} | dist=${obj.distance.toStringAsFixed(1)}m',
      );
    }

    // Find the closest valid object
    final valid = objects.where((o) => o.distance > 0).toList();
    if (valid.isEmpty) return 'Move forward.';

    final closest = valid.reduce(
      (a, b) => a.distance < b.distance ? a : b,
    );

    return _warningMessage(closest.label, closest.distance, closest.direction)
        ?? 'Move forward.';
  }
}
