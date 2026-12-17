import 'dart:async';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

import 'yolo_models.dart';

const String kYoloModelAsset = 'assets/models/yolov8n.tflite';
const String kCocoLabelsAsset = 'assets/models/coco_labels_vi.json';

/// Plane dữ liệu từ `CameraImage` truyền sang Worker Isolate.
class CameraPlanePacket {
  final TransferableTypedData bytes;
  final int bytesPerRow;
  final int? bytesPerPixel;

  const CameraPlanePacket({
    required this.bytes,
    required this.bytesPerRow,
    required this.bytesPerPixel,
  });
}

/// Worker Isolate bền vững giữ `Interpreter` YOLOv8n (80 lớp COCO) chạy nền mượt mà.
class YoloDetectorWorker {
  Isolate? _isolate;
  ReceivePort? _receivePort;
  SendPort? _workerSendPort;
  Completer<void>? _initCompleter;

  bool _disposed = false;
  bool _ready = false;
  String? _initError;
  String _tensorSummary = '';
  CocoLabelsConfig? _labelsConfig;

  final Map<int, Completer<YoloDetectionFrame>> _pending = {};
  final List<int> _recentEpochsMs = [];
  int _nextReqId = 1;

  bool get isReady => _ready;
  String? get initError => _initError;
  String get tensorSummary => _tensorSummary;
  CocoLabelsConfig? get labelsConfig => _labelsConfig;

  Future<void> initialize() async {
    if (_disposed || _initCompleter != null) {
      return _initCompleter?.future ?? Future.value();
    }
    _initCompleter = Completer<void>();

    try {
      final modelData = await rootBundle.load(kYoloModelAsset);
      final labelsJson = await rootBundle.loadString(kCocoLabelsAsset);
      _labelsConfig = CocoLabelsConfig.fromJsonString(labelsJson);

      final modelBytes = modelData.buffer.asUint8List(
        modelData.offsetInBytes,
        modelData.lengthInBytes,
      );

      _receivePort = ReceivePort();
      _receivePort!.listen(_handleWorkerMessage);

      _isolate = await Isolate.spawn<_WorkerBoot>(
        _yoloIsolateMain,
        _WorkerBoot(
          replyPort: _receivePort!.sendPort,
          modelBytes: TransferableTypedData.fromList([modelBytes]),
          labelsJson: labelsJson,
        ),
        debugName: 'Nhom8YoloWorker',
      );

      await _initCompleter!.future;
    } catch (e) {
      _initError = 'Không tải được mô hình $kYoloModelAsset: $e';
      if (!(_initCompleter?.isCompleted ?? true)) {
        _initCompleter!.complete();
      }
    }
  }

  void _handleWorkerMessage(dynamic msg) {
    if (msg is _WorkerReady) {
      _workerSendPort = msg.sendPort;
      _ready = msg.ok;
      _initError = msg.error;
      _tensorSummary = msg.tensorSummary;
      if (!(_initCompleter?.isCompleted ?? true)) {
        _initCompleter!.complete();
      }
      return;
    }

    if (msg is _WorkerResult) {
      final c = _pending.remove(msg.requestId);
      if (c == null || c.isCompleted) return;

      final now = DateTime.now().millisecondsSinceEpoch;
      _recentEpochsMs.add(now);
      if (_recentEpochsMs.length > 8) _recentEpochsMs.removeAt(0);

      double fps = 0.0;
      if (_recentEpochsMs.length >= 2) {
        final span = _recentEpochsMs.last - _recentEpochsMs.first;
        if (span > 0) {
          fps = ((_recentEpochsMs.length - 1) * 1000.0) / span;
        }
      } else if (msg.inferenceMs > 0) {
        fps = math.min(30.0, 1000.0 / math.max(msg.inferenceMs, 16));
      }

      c.complete(
        YoloDetectionFrame(
          objects: msg.objects,
          inferenceMs: msg.inferenceMs,
          fps: fps,
          tensorSummary: _tensorSummary,
          errorMessage: msg.errorMessage,
        ),
      );
    }
  }

  Future<YoloDetectionFrame?> detectCameraFrame({
    required int width,
    required int height,
    required int formatGroup,
    required List<CameraPlanePacket> planes,
    required int sensorOrientation,
    required bool isFrontCamera,
    required double confidenceThreshold,
    double iouThreshold = 0.45,
  }) {
    if (_disposed || !_ready || _workerSendPort == null) {
      return Future.value(null);
    }
    final id = _nextReqId++;
    final completer = Completer<YoloDetectionFrame>();
    _pending[id] = completer;

    _workerSendPort!.send(
      _InferCameraMsg(
        requestId: id,
        width: width,
        height: height,
        formatGroup: formatGroup,
        planes: planes,
        sensorOrientation: sensorOrientation,
        isFrontCamera: isFrontCamera,
        confidenceThreshold: confidenceThreshold,
        iouThreshold: iouThreshold,
      ),
    );
    return completer.future;
  }

  Future<YoloDetectionFrame?> detectEncodedImage({
    required Uint8List imageBytes,
    required double confidenceThreshold,
    double iouThreshold = 0.45,
  }) {
    if (_disposed || !_ready || _workerSendPort == null) {
      return Future.value(null);
    }
    final id = _nextReqId++;
    final completer = Completer<YoloDetectionFrame>();
    _pending[id] = completer;

    _workerSendPort!.send(
      _InferImageMsg(
        requestId: id,
        encodedBytes: TransferableTypedData.fromList([imageBytes]),
        confidenceThreshold: confidenceThreshold,
        iouThreshold: iouThreshold,
      ),
    );
    return completer.future;
  }

  Future<void> dispose() async {
    if (_disposed) return;
    _disposed = true;
    for (final c in _pending.values) {
      if (!c.isCompleted) {
        c.complete(YoloDetectionFrame.empty(tensorSummary: _tensorSummary));
      }
    }
    _pending.clear();
    try {
      _workerSendPort?.send(const _DisposeMsg());
    } catch (_) {}
    _workerSendPort = null;
    _receivePort?.close();
    _receivePort = null;
    _isolate?.kill(priority: Isolate.immediate);
    _isolate = null;
  }
}

// ===== Isolate protocol messages =====

class _WorkerBoot {
  final SendPort replyPort;
  final TransferableTypedData modelBytes;
  final String labelsJson;

  const _WorkerBoot({
    required this.replyPort,
    required this.modelBytes,
    required this.labelsJson,
  });
}

class _WorkerReady {
  final SendPort? sendPort;
  final bool ok;
  final String? error;
  final String tensorSummary;

  const _WorkerReady({
    required this.sendPort,
    required this.ok,
    required this.error,
    required this.tensorSummary,
  });
}

class _InferCameraMsg {
  final int requestId;
  final int width;
  final int height;
  final int formatGroup; // 0 = yuv420, 1 = nv21, 2 = bgra8888
  final List<CameraPlanePacket> planes;
  final int sensorOrientation;
  final bool isFrontCamera;
  final double confidenceThreshold;
  final double iouThreshold;

  const _InferCameraMsg({
    required this.requestId,
    required this.width,
    required this.height,
    required this.formatGroup,
    required this.planes,
    required this.sensorOrientation,
    required this.isFrontCamera,
    required this.confidenceThreshold,
    required this.iouThreshold,
  });
}

class _InferImageMsg {
  final int requestId;
  final TransferableTypedData encodedBytes;
  final double confidenceThreshold;
  final double iouThreshold;

  const _InferImageMsg({
    required this.requestId,
    required this.encodedBytes,
    required this.confidenceThreshold,
    required this.iouThreshold,
  });
}

class _DisposeMsg {
  const _DisposeMsg();
}

class _WorkerResult {
  final int requestId;
  final List<DetectedObject> objects;
  final int inferenceMs;
  final String? errorMessage;

  const _WorkerResult({
    required this.requestId,
    required this.objects,
    required this.inferenceMs,
    this.errorMessage,
  });
}

// ===== Worker Isolate entry point =====

void _yoloIsolateMain(_WorkerBoot boot) {
  final cmdPort = ReceivePort();
  Interpreter? interpreter;
  InterpreterOptions? options;

  try {
    final labelsConfig = CocoLabelsConfig.fromJsonString(boot.labelsJson);
    final rawModel = boot.modelBytes.materialize().asUint8List();

    options = InterpreterOptions()..threads = 2;
    interpreter = Interpreter.fromBuffer(rawModel, options: options);

    final inTensor = interpreter.getInputTensor(0);
    final outTensor = interpreter.getOutputTensor(0);
    final inShape = inTensor.shape;
    final outShape = outTensor.shape;
    final inType = inTensor.type;
    final outType = outTensor.type;

    final isNchw = inShape.length == 4 && inShape[1] == 3 && inShape[3] != 3;
    final inH = isNchw ? inShape[2] : inShape[1];
    final inW = isNchw ? inShape[3] : inShape[2];
    final inC = isNchw ? inShape[1] : inShape[3];
    final summary = '$inShape → $outShape';

    final inputFloat = Float32List(inH * inW * inC);
    final inputUint8 = Uint8List(inH * inW * inC);

    boot.replyPort.send(
      _WorkerReady(
        sendPort: cmdPort.sendPort,
        ok: true,
        error: null,
        tensorSummary: summary,
      ),
    );

    cmdPort.listen((msg) {
      final active = interpreter;
      if (msg is _DisposeMsg) {
        if (active != null && !active.isDeleted) active.close();
        options?.delete();
        cmdPort.close();
        Isolate.exit();
      }

      if (msg is _InferCameraMsg && active != null) {
        final sw = Stopwatch()..start();
        _fillFromCamera(
          msg: msg,
          inW: inW,
          inH: inH,
          inC: inC,
          isNchw: isNchw,
          inType: inType,
          inputFloat: inputFloat,
          inputUint8: inputUint8,
        );
        final detections = _runAndDecode80Classes(
          interpreter: active,
          outShape: outShape,
          outType: outType,
          inW: inW,
          inH: inH,
          inputBytes: inType == TensorType.float32
              ? inputFloat.buffer.asUint8List()
              : inputUint8,
          labelsConfig: labelsConfig,
          confThreshold: msg.confidenceThreshold,
          iouThreshold: msg.iouThreshold,
        );
        sw.stop();
        boot.replyPort.send(
          _WorkerResult(
            requestId: msg.requestId,
            objects: detections,
            inferenceMs: sw.elapsedMilliseconds,
          ),
        );
        return;
      }

      if (msg is _InferImageMsg && active != null) {
        final sw = Stopwatch()..start();
        final encoded = msg.encodedBytes.materialize().asUint8List();
        final decoded = img.decodeImage(encoded);
        if (decoded == null) {
          sw.stop();
          boot.replyPort.send(
            _WorkerResult(
              requestId: msg.requestId,
              objects: const [],
              inferenceMs: sw.elapsedMilliseconds,
              errorMessage: 'Không giải mã được định dạng ảnh.',
            ),
          );
          return;
        }

        final resized = (decoded.width == inW && decoded.height == inH)
            ? decoded
            : img.copyResize(
                decoded,
                width: inW,
                height: inH,
                interpolation: img.Interpolation.linear,
              );

        final planeSize = inW * inH;
        for (int y = 0; y < inH; y++) {
          final rowOff = y * inW;
          for (int x = 0; x < inW; x++) {
            final px = resized.getPixel(x, y);
            _writePixel(
              idx: rowOff + x,
              planeSize: planeSize,
              inC: inC,
              isNchw: isNchw,
              inType: inType,
              r: px.r.toInt().clamp(0, 255),
              g: px.g.toInt().clamp(0, 255),
              b: px.b.toInt().clamp(0, 255),
              inputFloat: inputFloat,
              inputUint8: inputUint8,
            );
          }
        }

        final detections = _runAndDecode80Classes(
          interpreter: active,
          outShape: outShape,
          outType: outType,
          inW: inW,
          inH: inH,
          inputBytes: inType == TensorType.float32
              ? inputFloat.buffer.asUint8List()
              : inputUint8,
          labelsConfig: labelsConfig,
          confThreshold: msg.confidenceThreshold,
          iouThreshold: msg.iouThreshold,
        );
        sw.stop();
        boot.replyPort.send(
          _WorkerResult(
            requestId: msg.requestId,
            objects: detections,
            inferenceMs: sw.elapsedMilliseconds,
          ),
        );
      }
    });
  } catch (e) {
    if (interpreter != null && !interpreter.isDeleted) interpreter.close();
    options?.delete();
    boot.replyPort.send(
      _WorkerReady(
        sendPort: null,
        ok: false,
        error: 'Lỗi khởi tạo YOLOv8n: $e',
        tensorSummary: '',
      ),
    );
    cmdPort.close();
  }
}

void _fillFromCamera({
  required _InferCameraMsg msg,
  required int inW,
  required int inH,
  required int inC,
  required bool isNchw,
  required TensorType inType,
  required Float32List inputFloat,
  required Uint8List inputUint8,
}) {
  final srcW = msg.width;
  final srcH = msg.height;
  if (srcW <= 0 || srcH <= 0 || msg.planes.isEmpty) return;

  final p0 = msg.planes[0].bytes.materialize().asUint8List();
  final yRowStride = msg.planes[0].bytesPerRow;
  final p1 = msg.planes.length > 1
      ? msg.planes[1].bytes.materialize().asUint8List()
      : null;
  final uRowStride = msg.planes.length > 1 ? msg.planes[1].bytesPerRow : 0;
  final uPixelStride =
      msg.planes.length > 1 ? (msg.planes[1].bytesPerPixel ?? 1) : 1;
  final p2 = msg.planes.length > 2
      ? msg.planes[2].bytes.materialize().asUint8List()
      : null;
  final vRowStride = msg.planes.length > 2 ? msg.planes[2].bytesPerRow : 0;
  final vPixelStride =
      msg.planes.length > 2 ? (msg.planes[2].bytesPerPixel ?? 1) : 1;

  final rot = ((msg.sensorOrientation % 360) + 360) % 360;
  final planeSize = inW * inH;
  final invW = inW > 1 ? 1.0 / (inW - 1) : 1.0;
  final invH = inH > 1 ? 1.0 / (inH - 1) : 1.0;

  for (int dy = 0; dy < inH; dy++) {
    final vNorm = dy * invH;
    final rowOff = dy * inW;
    for (int dx = 0; dx < inW; dx++) {
      double uNorm = dx * invW;
      if (msg.isFrontCamera) uNorm = 1.0 - uNorm;

      double sxNorm;
      double syNorm;
      if (rot == 90) {
        sxNorm = vNorm;
        syNorm = 1.0 - uNorm;
      } else if (rot == 180) {
        sxNorm = 1.0 - uNorm;
        syNorm = 1.0 - vNorm;
      } else if (rot == 270) {
        sxNorm = 1.0 - vNorm;
        syNorm = uNorm;
      } else {
        sxNorm = uNorm;
        syNorm = vNorm;
      }

      final sx = (sxNorm * (srcW - 1)).round().clamp(0, srcW - 1);
      final sy = (syNorm * (srcH - 1)).round().clamp(0, srcH - 1);

      int r;
      int g;
      int b;
      if (msg.formatGroup == 2 && msg.planes.length == 1) {
        final off = sy * yRowStride + sx * 4;
        b = off < p0.length ? p0[off] : 0;
        g = off + 1 < p0.length ? p0[off + 1] : 0;
        r = off + 2 < p0.length ? p0[off + 2] : 0;
      } else if (p1 != null && p2 != null) {
        final yIdx = sy * yRowStride + sx;
        final uvx = sx >> 1;
        final uvy = sy >> 1;
        final uIdx = uvy * uRowStride + uvx * uPixelStride;
        final vIdx = uvy * vRowStride + uvx * vPixelStride;
        final yVal = yIdx < p0.length ? p0[yIdx] : 0;
        final uVal = (uIdx < p1.length ? p1[uIdx] : 128) - 128;
        final vVal = (vIdx < p2.length ? p2[vIdx] : 128) - 128;
        r = (yVal + ((359 * vVal) >> 8)).clamp(0, 255);
        g = (yVal - ((88 * uVal + 183 * vVal) >> 8)).clamp(0, 255);
        b = (yVal + ((454 * uVal) >> 8)).clamp(0, 255);
      } else if (p1 != null) {
        final yIdx = sy * yRowStride + sx;
        final uvx = sx >> 1;
        final uvy = sy >> 1;
        final vuIdx = uvy * uRowStride + uvx * 2;
        final yVal = yIdx < p0.length ? p0[yIdx] : 0;
        final vVal = (vuIdx < p1.length ? p1[vuIdx] : 128) - 128;
        final uVal = (vuIdx + 1 < p1.length ? p1[vuIdx + 1] : 128) - 128;
        r = (yVal + ((359 * vVal) >> 8)).clamp(0, 255);
        g = (yVal - ((88 * uVal + 183 * vVal) >> 8)).clamp(0, 255);
        b = (yVal + ((454 * uVal) >> 8)).clamp(0, 255);
      } else {
        final yIdx = sy * yRowStride + sx;
        final yVal = yIdx < p0.length ? p0[yIdx] : 0;
        r = yVal;
        g = yVal;
        b = yVal;
      }

      _writePixel(
        idx: rowOff + dx,
        planeSize: planeSize,
        inC: inC,
        isNchw: isNchw,
        inType: inType,
        r: r,
        g: g,
        b: b,
        inputFloat: inputFloat,
        inputUint8: inputUint8,
      );
    }
  }
}

void _writePixel({
  required int idx,
  required int planeSize,
  required int inC,
  required bool isNchw,
  required TensorType inType,
  required int r,
  required int g,
  required int b,
  required Float32List inputFloat,
  required Uint8List inputUint8,
}) {
  if (inType == TensorType.float32) {
    final rf = r / 255.0;
    final gf = g / 255.0;
    final bf = b / 255.0;
    if (isNchw) {
      inputFloat[idx] = rf;
      inputFloat[planeSize + idx] = gf;
      inputFloat[planeSize * 2 + idx] = bf;
    } else {
      final base = idx * inC;
      inputFloat[base] = rf;
      inputFloat[base + 1] = gf;
      inputFloat[base + 2] = bf;
    }
  } else {
    if (isNchw) {
      inputUint8[idx] = r;
      inputUint8[planeSize + idx] = g;
      inputUint8[planeSize * 2 + idx] = b;
    } else {
      final base = idx * inC;
      inputUint8[base] = r;
      inputUint8[base + 1] = g;
      inputUint8[base + 2] = b;
    }
  }
}

/// Giải mã ĐẦY ĐỦ 80 lớp COCO từ tensor đầu ra YOLOv8n `[1, 84, 5376]` + Per-class NMS.
List<DetectedObject> _runAndDecode80Classes({
  required Interpreter interpreter,
  required List<int> outShape,
  required TensorType outType,
  required int inW,
  required int inH,
  required Uint8List inputBytes,
  required CocoLabelsConfig labelsConfig,
  required double confThreshold,
  required double iouThreshold,
}) {
  interpreter.runInference([inputBytes]);
  final outRaw = interpreter.getOutputTensor(0).data;

  final numOut = outShape.fold<int>(1, (a, b) => a * b);
  final Float32List scores;
  if (outType == TensorType.float32) {
    if (outRaw.offsetInBytes % 4 == 0) {
      scores = Float32List.view(outRaw.buffer, outRaw.offsetInBytes, numOut);
    } else {
      final bd = ByteData.sublistView(outRaw);
      scores = Float32List(numOut);
      for (int i = 0; i < numOut; i++) {
        scores[i] = bd.getFloat32(i * 4, Endian.little);
      }
    }
  } else {
    scores = Float32List(numOut);
    for (int i = 0; i < math.min(numOut, outRaw.length); i++) {
      scores[i] = outRaw[i] / 255.0;
    }
  }

  if (outShape.length != 3) return const [];

  final d1 = outShape[1];
  final d2 = outShape[2];
  final channelFirst = d1 < d2; // [1, 84, 5376] -> true
  final channels = channelFirst ? d1 : d2;
  final anchors = channelFirst ? d2 : d1;
  final numClasses = math.max(1, channels - 4);

  double readVal(int c, int a) =>
      channelFirst ? scores[c * anchors + a] : scores[a * channels + c];

  double normProb(double v) {
    if (v >= 0.0 && v <= 1.0) return v;
    return 1.0 / (1.0 + math.exp(-v.clamp(-20.0, 20.0)));
  }

  // Kiểm tra tọa độ đang chuẩn hóa [0..1] hay pixel [0..inW]
  double maxCoord = 0.0;
  for (int a = 0; a < math.min(anchors, 32); a++) {
    for (int c = 0; c < 4; c++) {
      final v = readVal(c, a).abs();
      if (v > maxCoord) maxCoord = v;
    }
  }
  final isNormalized = maxCoord <= 2.0;

  final List<DetectedObject> candidates = [];
  for (int a = 0; a < anchors; a++) {
    int bestCls = 0;
    double bestConf = -1.0;
    for (int c = 0; c < numClasses; c++) {
      final p = normProb(readVal(4 + c, a));
      if (p > bestConf) {
        bestConf = p;
        bestCls = c;
      }
    }
    if (bestConf < confThreshold) continue;

    final cxRaw = readVal(0, a);
    final cyRaw = readVal(1, a);
    final wRaw = readVal(2, a);
    final hRaw = readVal(3, a);

    final cx = isNormalized ? cxRaw : cxRaw / inW;
    final cy = isNormalized ? cyRaw : cyRaw / inH;
    final bw = isNormalized ? wRaw : wRaw / inW;
    final bh = isNormalized ? hRaw : hRaw / inH;

    final left = (cx - bw * 0.5).clamp(0.0, 1.0);
    final top = (cy - bh * 0.5).clamp(0.0, 1.0);
    final right = (cx + bw * 0.5).clamp(0.0, 1.0);
    final bottom = (cy + bh * 0.5).clamp(0.0, 1.0);

    if (right - left < 0.03 || bottom - top < 0.03) continue;

    final label = labelsConfig.byIndex(bestCls);
    candidates.add(
      DetectedObject(
        classId: bestCls,
        labelEn: label.en,
        labelVi: label.vi,
        confidence: bestConf,
        left: left,
        top: top,
        right: right,
        bottom: bottom,
      ),
    );
  }

  return _perClassNms(candidates, iouThreshold: iouThreshold, maxDetections: 20);
}

/// Per-class Non-Maximum Suppression: chỉ xóa khung trùng thuộc CÙNG 1 lớp vật thể.
List<DetectedObject> _perClassNms(
  List<DetectedObject> boxes, {
  required double iouThreshold,
  required int maxDetections,
}) {
  if (boxes.isEmpty) return const [];
  final sorted = List<DetectedObject>.from(boxes)
    ..sort((a, b) => b.confidence.compareTo(a.confidence));
  final kept = <DetectedObject>[];

  for (final cand in sorted) {
    bool suppressed = false;
    for (final k in kept) {
      if (k.classId == cand.classId && _iou(cand, k) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.add(cand);
      if (kept.length >= maxDetections) break;
    }
  }
  return kept;
}

double _iou(DetectedObject a, DetectedObject b) {
  final l = math.max(a.left, b.left);
  final t = math.max(a.top, b.top);
  final r = math.min(a.right, b.right);
  final bm = math.min(a.bottom, b.bottom);
  final inter = math.max(0.0, r - l) * math.max(0.0, bm - t);
  if (inter <= 0.0) return 0.0;
  final union = a.area + b.area - inter;
  return union > 0.0 ? inter / union : 0.0;
}
