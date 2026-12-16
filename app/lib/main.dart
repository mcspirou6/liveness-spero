import 'dart:math' as math;
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

// Must match src/data.py (ImageNet normalisation).
const double meanR = 0.485, meanG = 0.456, meanB = 0.406;
const double stdR = 0.229, stdG = 0.224, stdB = 0.225;
const int modelSize = 128;

void main() {
  runApp(const LivenessApp());
}

class LivenessApp extends StatelessWidget {
  const LivenessApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Liveness on a Budget',
      theme: ThemeData(useMaterial3: true, colorSchemeSeed: const Color(0xFF1B3A5C)),
      home: const LivenessPage(),
    );
  }
}

class LivenessPage extends StatefulWidget {
  const LivenessPage({super.key});

  @override
  State<LivenessPage> createState() => _LivenessPageState();
}

class _LivenessPageState extends State<LivenessPage> {
  CameraController? _camera;
  Interpreter? _interpreter;
  bool _busy = false;
  bool _ready = false;
  String? _error;
  String _verdict = 'Tap "Check"';
  double? _pSpoof;
  int? _latencyMs;
  bool _isReal = true;

  @override
  void initState() {
    super.initState();
    _init();
  }

  Future<void> _init() async {
    try {
      final interpreter = Interpreter.fromAsset('assets/liveness_mobilenetv3.tflite');
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        throw Exception('No camera found');
      }
      final cam = cameras.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.front,
        orElse: () => cameras.first,
      );
      final controller = CameraController(cam, ResolutionPreset.medium, enableAudio: false);
      await controller.initialize();
      if (!mounted) return;
      setState(() {
        _interpreter = interpreter;
        _camera = controller;
        _ready = true;
      });
    } catch (e) {
      setState(() {
        _error = 'Init error: $e';
      });
    }
  }

  List<double> _softmax(List<double> x) {
    final m = x.reduce(math.max);
    final e = x.map((v) => math.exp(v - m)).toList();
    final s = e.reduce((a, b) => a + b);
    return e.map((v) => v / s).toList();
  }

  dynamic _buildInput(Uint8List rgb, int w, int h) {
    final shape = _interpreter!.getInputTensor(0).shape; // [1, H, W, 3] or [1, 3, H, W]
    final isNhwc = shape.length == 4 && shape[3] == 3;
    if (isNhwc) {
      return [
        List.generate(h, (y) {
          return List.generate(w, (x) {
            final i = (y * w + x) * 3;
            return [
              (rgb[i] / 255.0 - meanR) / stdR,
              (rgb[i + 1] / 255.0 - meanG) / stdG,
              (rgb[i + 2] / 255.0 - meanB) / stdB,
            ];
          });
        }),
      ];
    }
    return [
      List.generate(3, (c) {
        final m = c == 0 ? meanR : (c == 1 ? meanG : meanB);
        final s = c == 0 ? stdR : (c == 1 ? stdG : stdB);
        return List.generate(h, (y) {
          return List.generate(w, (x) {
            final i = (y * w + x) * 3;
            return (rgb[i + c] / 255.0 - m) / s;
          });
        });
      }),
    ];
  }

  Future<void> _check() async {
    if (_busy || !_ready || _camera == null || _interpreter == null) return;
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final shot = await _camera!.takePicture();
      final bytes = await shot.readAsBytes();
      var decoded = img.decodeImage(bytes);
      if (decoded == null) {
        throw Exception('Could not decode the photo');
      }
      decoded = img.bakeOrientation(decoded);

      // Centre square crop, then resize to the model input size.
      final side = math.min(decoded.width, decoded.height);
      final x0 = (decoded.width - side) ~/ 2;
      final y0 = (decoded.height - side) ~/ 2;
      final cropped = img.copyCrop(decoded, x: x0, y: y0, width: side, height: side);
      final resized = img.copyResize(
        cropped,
        width: modelSize,
        height: modelSize,
        interpolation: img.Interpolation.linear,
      );
      final rgb = resized.getBytes(order: img.ChannelOrder.rgb);
      final input = _buildInput(rgb, resized.width, resized.height);

      final output = [List<double>.filled(2, 0.0)];
      final sw = Stopwatch()..start();
      _interpreter!.run(input, output);
      sw.stop();

      final probs = _softmax(output[0]);
      final pSpoof = probs[1];
      setState(() {
        _pSpoof = pSpoof;
        _isReal = pSpoof < 0.5;
        _latencyMs = sw.elapsedMilliseconds;
        _verdict = _isReal ? 'LIVE' : 'SPOOF';
      });
    } catch (e) {
      setState(() {
        _error = 'Check failed: $e';
      });
    } finally {
      if (mounted) {
        setState(() {
          _busy = false;
        });
      }
    }
  }

  @override
  void dispose() {
    _camera?.dispose();
    _interpreter?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final color = _pSpoof == null ? Colors.black54 : (_isReal ? Colors.green.shade700 : Colors.red.shade700);
    return Scaffold(
      appBar: AppBar(title: const Text('Liveness on a Budget')),
      body: Column(
        children: [
          Expanded(
            child: _camera == null
                ? Center(child: Text(_error ?? 'Starting camera...'))
                : Center(
                    child: AspectRatio(
                      aspectRatio: _camera!.value.aspectRatio,
                      child: CameraPreview(_camera!),
                    ),
                  ),
          ),
          Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              children: [
                Text(
                  _verdict,
                  style: TextStyle(fontSize: 34, fontWeight: FontWeight.bold, color: color),
                ),
                if (_pSpoof != null)
                  Text('p(spoof) = ${_pSpoof!.toStringAsFixed(3)}   |   ${_latencyMs} ms on-device'),
                if (_error != null)
                  Padding(
                    padding: const EdgeInsets.only(top: 8),
                    child: Text(_error!, style: const TextStyle(color: Colors.red)),
                  ),
                const SizedBox(height: 12),
                FilledButton(
                  onPressed: _busy || !_ready ? null : _check,
                  child: Text(_busy ? 'Checking...' : 'Check'),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
