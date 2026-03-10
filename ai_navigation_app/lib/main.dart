import 'dart:async';
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'package:vibration/vibration.dart';

import 'ai/object_detection.dart';
import 'ai/depth_estimation.dart';
import 'ai/navigation_logic.dart';
import 'config.dart';

List<CameraDescription> cameras = [];

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  try {
    cameras = await availableCameras();
  } on CameraException catch (e) {
    debugPrint('Error getting cameras: $e');
  }
  runApp(const AINavigationApp());
}

class AINavigationApp extends StatelessWidget {
  const AINavigationApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'AI Navigation',
      theme: ThemeData.dark().copyWith(
        colorScheme: ColorScheme.dark(
          primary: const Color(0xFF00E5FF),
          secondary: const Color(0xFF00BFA5),
          surface: const Color(0xFF0A0A0A),
        ),
      ),
      home: const NavigationScreen(),
      debugShowCheckedModeBanner: false,
    );
  }
}

class NavigationScreen extends StatefulWidget {
  const NavigationScreen({super.key});

  @override
  State<NavigationScreen> createState() => _NavigationScreenState();
}

class _NavigationScreenState extends State<NavigationScreen>
    with WidgetsBindingObserver {
  // ── Camera ────────────────────────────────────────────────────────────────
  CameraController? _controller;

  // ── AI Models ─────────────────────────────────────────────────────────────
  final ObjectDetector _detector = ObjectDetector();
  final DepthEstimator _depthEstimator = DepthEstimator();

  // ── State ─────────────────────────────────────────────────────────────────
  bool _isActive = false;
  bool _isProcessingFrame = false;
  bool _modelsLoaded = false;
  String _currentInstruction = 'System ready';
  List<DetectedObject> _lastDetections = [];
  DateTime _lastInferenceTime = DateTime(0);

  // ── Morse Code ────────────────────────────────────────────────────────────
  String _currentMorse = '';
  Timer? _morseTimer;

  // ── TTS ───────────────────────────────────────────────────────────────────
  final FlutterTts _tts = FlutterTts();

  // ─────────────────────────────────────────────────────────────────────────

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _initTts();
    _initCamera();
    _loadModels();
  }

  Future<void> _initTts() async {
    await _tts.setLanguage('en-US');
    await _tts.setSpeechRate(0.5);
    await _tts.setVolume(1.0);
    await _tts.setPitch(1.0);
  }

  Future<void> _initCamera() async {
    if (cameras.isEmpty) return;
    _controller = CameraController(
      cameras.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.back,
        orElse: () => cameras.first,
      ),
      ResolutionPreset.low, // keeps inference fast
      enableAudio: false,
    );
    await _controller!.initialize();
    if (!mounted) return;
    setState(() {});
  }

  Future<void> _loadModels() async {
    try {
      await Future.wait([
        _detector.loadModel(),
        _depthEstimator.loadModel(),
      ]);
      setState(() => _modelsLoaded = true);
      debugPrint('[App] Models loaded successfully');
      await _speak('Navigation system ready');
    } catch (e) {
      debugPrint('[App] Model load error: $e');
      await _speak('Model load failed');
    }
  }

  // ── Inference Pipeline ───────────────────────────────────────────────────

  void _startNavigation() {
    if (_controller == null || !_controller!.value.isInitialized) return;
    if (_isActive || !_modelsLoaded) return;

    setState(() => _isActive = true);
    _speak('Navigation started');

    _controller!.startImageStream((CameraImage image) async {
      if (!_isActive || _isProcessingFrame) return;

      // Throttle: run inference at most every inferenceThrottleMs
      final now = DateTime.now();
      if (now.difference(_lastInferenceTime).inMilliseconds < inferenceThrottleMs) return;
      _lastInferenceTime = now;
      _isProcessingFrame = true;

      try {
        final frameWidth = image.width;
        final frameHeight = image.height;

        // Run YOLO + MiDaS in parallel
        final results = await Future.wait([
          _detector.detect(image, frameWidth, frameHeight),
          _depthEstimator.estimateDepth(image),
        ]);

        final detections = results[0] as List<DetectedObject>;
        final depthMap = results[1] as Float32List;

        // Get navigation instruction
        final instruction = NavigationLogic.getInstruction(
          detections,
          frameWidth,
          frameHeight,
          depthMap,
        );

        if (mounted) {
          setState(() {
            _lastDetections = detections;
            _currentInstruction = instruction;
          });
          await _speak(instruction);
        }
      } catch (e) {
        debugPrint('[App] Inference error: $e');
      } finally {
        _isProcessingFrame = false;
      }
    });
  }

  void _stopNavigation() {
    if (!_isActive) return;
    _controller?.stopImageStream();
    setState(() {
      _isActive = false;
      _currentInstruction = 'System paused';
      _lastDetections = [];
    });
    _speak('Navigation stopped');
  }

  // ── TTS & Haptics ────────────────────────────────────────────────────────

  Future<void> _speak(String text) async {
    await _tts.stop();
    await _tts.speak(text);
  }

  Future<void> _vibrate(int duration) async {
    if (await Vibration.hasVibrator() == true) {
      Vibration.vibrate(duration: duration);
    }
  }

  // ── Morse Code ───────────────────────────────────────────────────────────

  void _onTapDown(TapDownDetails _) => _morseTimer?.cancel();

  void _onTap() {
    _currentMorse += '.';
    _vibrate(50);
    _startMorseTimeout();
  }

  void _onLongPress() {
    _currentMorse += '-';
    _vibrate(200);
    _startMorseTimeout();
  }

  void _startMorseTimeout() {
    _morseTimer?.cancel();
    _morseTimer = Timer(
      const Duration(milliseconds: 800),
      _processMorseCommand,
    );
  }

  void _processMorseCommand() {
    final command = _currentMorse;
    _currentMorse = '';
    debugPrint('Morse: $command');

    switch (command) {
      case '...': // S → Start / Stop
        if (_isActive) {
          _stopNavigation();
        } else {
          _startNavigation();
        }
      case '---': // O → Status
        _speak(_isActive ? 'System active.' : 'System offline.');
      case '.-': // A → describe last detections
        if (_lastDetections.isEmpty) {
          _speak('No obstacles detected.');
        } else {
          final labels = _lastDetections.map((d) => d.label).take(3).join(', ');
          _speak('Detected: $labels');
        }
      default:
        _speak('Unknown command');
    }
  }

  // ── Lifecycle ─────────────────────────────────────────────────────────────

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused) _stopNavigation();
  }

  @override
  void dispose() {
    _morseTimer?.cancel();
    _controller?.dispose();
    _tts.stop();
    _detector.dispose();
    _depthEstimator.dispose();
    WidgetsBinding.instance.removeObserver(this);
    super.dispose();
  }

  // ── UI ───────────────────────────────────────────────────────────────────

  @override
  Widget build(BuildContext context) {
    final cameraReady = _controller != null && _controller!.value.isInitialized;

    return Scaffold(
      backgroundColor: Colors.black,
      body: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTapDown: _onTapDown,
        onTap: _onTap,
        onLongPress: _onLongPress,
        child: Stack(
          fit: StackFit.expand,
          children: [
            // ── Camera Preview ──────────────────────────────────────────
            if (cameraReady)
              CameraPreview(_controller!)
            else
              const Center(
                child: CircularProgressIndicator(color: Color(0xFF00E5FF)),
              ),

            // ── Model Loading Overlay ────────────────────────────────────
            if (!_modelsLoaded)
              Container(
                color: Colors.black.withValues(alpha: 0.7),
                child: const Center(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      CircularProgressIndicator(color: Color(0xFF00E5FF)),
                      SizedBox(height: 16),
                      Text(
                        'Loading AI Models…',
                        style: TextStyle(
                          color: Colors.white70,
                          fontSize: 16,
                          fontFamily: 'monospace',
                        ),
                      ),
                    ],
                  ),
                ),
              ),

            // ── Top Status Bar ───────────────────────────────────────────
            Positioned(
              top: 48,
              left: 20,
              right: 20,
              child: Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  // Active indicator
                  AnimatedContainer(
                    duration: const Duration(milliseconds: 300),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 12,
                      vertical: 6,
                    ),
                    decoration: BoxDecoration(
                      color: _isActive
                          ? Colors.red.withValues(alpha: 0.85)
                          : Colors.grey.withValues(alpha: 0.5),
                      borderRadius: BorderRadius.circular(20),
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(
                          Icons.circle,
                          color: _isActive ? Colors.white : Colors.grey,
                          size: 10,
                        ),
                        const SizedBox(width: 6),
                        Text(
                          _isActive ? 'LIVE' : 'IDLE',
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 13,
                            fontWeight: FontWeight.bold,
                            fontFamily: 'monospace',
                          ),
                        ),
                      ],
                    ),
                  ),

                  // Detection count badge
                  if (_isActive && _lastDetections.isNotEmpty)
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 6,
                      ),
                      decoration: BoxDecoration(
                        color: const Color(0xFF00E5FF).withValues(alpha: 0.85),
                        borderRadius: BorderRadius.circular(20),
                      ),
                      child: Text(
                        '${_lastDetections.length} object${_lastDetections.length == 1 ? '' : 's'}',
                        style: const TextStyle(
                          color: Colors.black,
                          fontSize: 13,
                          fontWeight: FontWeight.bold,
                          fontFamily: 'monospace',
                        ),
                      ),
                    ),
                ],
              ),
            ),

            // ── Instruction Banner ───────────────────────────────────────
            Positioned(
              top: 110,
              left: 20,
              right: 20,
              child: AnimatedContainer(
                duration: const Duration(milliseconds: 400),
                padding: const EdgeInsets.symmetric(
                  horizontal: 20,
                  vertical: 14,
                ),
                decoration: BoxDecoration(
                  color: _instructionColor(),
                  borderRadius: BorderRadius.circular(14),
                  boxShadow: [
                    BoxShadow(
                      color: _instructionColor().withValues(alpha: 0.4),
                      blurRadius: 12,
                      spreadRadius: 2,
                    ),
                  ],
                ),
                child: Text(
                  _currentInstruction,
                  textAlign: TextAlign.center,
                  style: const TextStyle(
                    color: Colors.white,
                    fontSize: 16,
                    fontWeight: FontWeight.w600,
                    height: 1.4,
                  ),
                ),
              ),
            ),

            // ── Detection List ───────────────────────────────────────────
            if (_isActive && _lastDetections.isNotEmpty)
              Positioned(
                top: 200,
                left: 20,
                right: 20,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: _lastDetections.take(5).map((obj) {
                    return Container(
                      margin: const EdgeInsets.only(bottom: 6),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 6,
                      ),
                      decoration: BoxDecoration(
                        color: Colors.black.withValues(alpha: 0.65),
                        borderRadius: BorderRadius.circular(8),
                        border: Border.all(
                          color: const Color(0xFF00E5FF).withValues(alpha: 0.3),
                        ),
                      ),
                      child: Row(
                        children: [
                          const Icon(
                            Icons.adjust,
                            color: Color(0xFF00E5FF),
                            size: 14,
                          ),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Text(
                              '${obj.label}  •  ${obj.direction}  •  '
                              '${obj.distance > 0 ? '${obj.distance.toStringAsFixed(1)} m' : 'dist unkn'}',
                              style: const TextStyle(
                                color: Colors.white70,
                                fontSize: 13,
                                fontFamily: 'monospace',
                              ),
                            ),
                          ),
                        ],
                      ),
                    );
                  }).toList(),
                ),
              ),

            // ── Bottom Help Card ─────────────────────────────────────────
            Align(
              alignment: Alignment.bottomCenter,
              child: Container(
                margin: const EdgeInsets.only(bottom: 44, left: 24, right: 24),
                padding: const EdgeInsets.symmetric(
                  horizontal: 24,
                  vertical: 18,
                ),
                decoration: BoxDecoration(
                  color: Colors.black.withValues(alpha: 0.75),
                  borderRadius: BorderRadius.circular(18),
                  border: Border.all(
                    color: Colors.white.withValues(alpha: 0.1),
                  ),
                ),
                child: const Text(
                  'Tap  =  ·     Long Press  =  —\n\n'
                  '· · ·  (S)  →  Start / Stop\n'
                  '— — —  (O)  →  Status\n'
                  '· —      (A)  →  What I see',
                  textAlign: TextAlign.center,
                  style: TextStyle(
                    color: Colors.white60,
                    fontSize: 14,
                    height: 1.7,
                    fontFamily: 'monospace',
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  /// Returns a color for the instruction banner based on urgency.
  Color _instructionColor() {
    final inst = _currentInstruction.toLowerCase();
    if (inst.startsWith('stop')) return Colors.red.shade700;
    if (inst.contains('turn') || inst.contains('obstacle')) {
      return Colors.orange.shade700;
    }
    if (inst.contains('safe') || inst.contains('forward')) {
      return const Color(0xFF00695C);
    }
    return Colors.blueGrey.shade800;
  }
}
