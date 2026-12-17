import 'dart:async';
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';
import 'package:permission_handler/permission_handler.dart';

import '../../core/app_theme.dart';
import 'yolo_detector_worker.dart';
import 'yolo_models.dart';

enum DetectMode {
  camera('Camera', Icons.videocam_outlined),
  gallery('Thư viện', Icons.photo_library_outlined);

  final String label;
  final IconData icon;
  const DetectMode(this.label, this.icon);
}

class YoloDetectScreen extends StatefulWidget {
  final bool autoStartCamera;

  const YoloDetectScreen({
    super.key,
    this.autoStartCamera = true,
  });

  @override
  State<YoloDetectScreen> createState() => _YoloDetectScreenState();
}

class _YoloDetectScreenState extends State<YoloDetectScreen>
    with WidgetsBindingObserver {
  final YoloDetectorWorker _worker = YoloDetectorWorker();
  final ImagePicker _picker = ImagePicker();

  DetectMode _mode = DetectMode.camera;
  double _confPercent = 45.0; // 25..90 (tránh lỗi sai số dấu phẩy động 0.9000000000000001)
  bool _showBilingual = true;

  double get _confThreshold => (_confPercent / 100.0).clamp(0.25, 0.90);

  bool _modelLoading = true;
  String? _modelError;

  // Camera state
  List<CameraDescription> _cameras = const [];
  int _cameraIdx = 0;
  CameraController? _cameraController;
  String? _cameraStatusMessage;
  bool _cameraPermDenied = false;
  bool _isInferring = false;
  bool _isSwitchingCamera = false;
  bool _disposed = false;
  int _lastFrameEpochMs = 0;

  // Static image state (Gallery mode)
  Uint8List? _staticImageBytes;
  bool _isProcessingStatic = false;

  // Latest detection output
  YoloDetectionFrame _frame = YoloDetectionFrame.empty();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) _bootstrap();
    });
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (_disposed) return;
    if (state == AppLifecycleState.inactive ||
        state == AppLifecycleState.paused) {
      unawaited(_releaseCamera());
    } else if (state == AppLifecycleState.resumed &&
        _mode == DetectMode.camera &&
        widget.autoStartCamera) {
      unawaited(_initCamera());
    }
  }

  Future<void> _bootstrap() async {
    await _worker.initialize();
    if (!mounted || _disposed) return;
    setState(() {
      _modelLoading = false;
      _modelError = _worker.isReady ? null : _worker.initError;
      _frame = YoloDetectionFrame.empty(tensorSummary: _worker.tensorSummary);
    });

    if (widget.autoStartCamera && _mode == DetectMode.camera) {
      await _initCamera();
    }
  }

  Future<void> _initCamera({int? preferredIdx}) async {
    setState(() {
      _cameraStatusMessage = 'Đang khởi động camera...';
      _cameraPermDenied = false;
    });

    try {
      var perm = await Permission.camera.status;
      if (!perm.isGranted) {
        perm = await Permission.camera.request();
      }
      if (!mounted || _disposed) return;
      if (!perm.isGranted) {
        setState(() {
          _cameraPermDenied = true;
          _cameraStatusMessage =
              'Chưa có quyền Camera. Hãy cấp quyền hoặc chuyển sang chế độ Thư viện.';
        });
        return;
      }

      await _releaseCamera();
      _cameras = await availableCameras();
      if (!mounted || _disposed) return;

      if (_cameras.isEmpty) {
        setState(() {
          _cameraStatusMessage =
              'Thiết bị không có camera khả dụng. Hãy chuyển sang chế độ Thư viện.';
        });
        return;
      }

      if (preferredIdx != null &&
          preferredIdx >= 0 &&
          preferredIdx < _cameras.length) {
        _cameraIdx = preferredIdx;
      } else {
        final backIdx = _cameras.indexWhere(
          (c) => c.lensDirection == CameraLensDirection.back,
        );
        _cameraIdx = backIdx >= 0 ? backIdx : 0;
      }

      final desc = _cameras[_cameraIdx];
      final ctrl = CameraController(
        desc,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: Platform.isIOS
            ? ImageFormatGroup.bgra8888
            : ImageFormatGroup.yuv420,
      );

      await ctrl.initialize();
      if (!mounted || _disposed) {
        await ctrl.dispose();
        return;
      }

      _cameraController = ctrl;
      await ctrl.startImageStream(_onCameraFrame);
      if (!mounted || _disposed) return;

      setState(() {
        _cameraStatusMessage = null;
      });
    } catch (e) {
      await _releaseCamera();
      if (!mounted || _disposed) return;
      setState(() {
        _cameraStatusMessage =
            'Không mở được camera ($e). Hãy chuyển sang chế độ Thư viện hoặc Ảnh mẫu.';
      });
    }
  }

  Future<void> _releaseCamera() async {
    final ctrl = _cameraController;
    _cameraController = null;
    _isInferring = false;
    if (ctrl == null) return;
    try {
      if (ctrl.value.isStreamingImages) {
        await ctrl.stopImageStream();
      }
    } catch (_) {}
    try {
      await ctrl.dispose();
    } catch (_) {}
  }

  void _onCameraFrame(CameraImage image) {
    if (_disposed ||
        !mounted ||
        _mode != DetectMode.camera ||
        _isSwitchingCamera ||
        !_worker.isReady) {
      return;
    }

    final now = DateTime.now().millisecondsSinceEpoch;
    if (_isInferring || (now - _lastFrameEpochMs) < 120) return;

    _isInferring = true;
    _lastFrameEpochMs = now;

    final int formatGroup;
    if (image.format.group == ImageFormatGroup.bgra8888) {
      formatGroup = 2;
    } else if (image.format.group == ImageFormatGroup.nv21) {
      formatGroup = 1;
    } else {
      formatGroup = 0;
    }

    final planes = image.planes
        .map(
          (p) => CameraPlanePacket(
            bytes: TransferableTypedData.fromList([Uint8List.fromList(p.bytes)]),
            bytesPerRow: p.bytesPerRow,
            bytesPerPixel: p.bytesPerPixel,
          ),
        )
        .toList(growable: false);

    final desc = _cameras[_cameraIdx];
    final isFront = desc.lensDirection == CameraLensDirection.front;

    _worker
        .detectCameraFrame(
      width: image.width,
      height: image.height,
      formatGroup: formatGroup,
      planes: planes,
      sensorOrientation: desc.sensorOrientation,
      isFrontCamera: isFront,
      confidenceThreshold: _confThreshold,
    )
        .then((res) {
      _isInferring = false;
      if (!mounted || _disposed || _mode != DetectMode.camera || res == null) {
        return;
      }
      setState(() => _frame = res);
    }).catchError((_) {
      _isInferring = false;
    });
  }

  Future<void> _switchCamera() async {
    if (_isSwitchingCamera || _cameras.length < 2) return;
    setState(() => _isSwitchingCamera = true);
    try {
      final nextIdx = (_cameraIdx + 1) % _cameras.length;
      setState(() {
        _frame = YoloDetectionFrame.empty(tensorSummary: _worker.tensorSummary);
      });
      await _initCamera(preferredIdx: nextIdx);
    } finally {
      if (mounted && !_disposed) {
        setState(() => _isSwitchingCamera = false);
      }
    }
  }

  Future<void> _switchMode(DetectMode target) async {
    if (target == _mode) return;
    setState(() {
      _mode = target;
      _frame = YoloDetectionFrame.empty(tensorSummary: _worker.tensorSummary);
    });

    if (target == DetectMode.camera) {
      _staticImageBytes = null;
      if (widget.autoStartCamera) {
        await _initCamera();
      }
    } else {
      await _releaseCamera();
      if (_staticImageBytes != null) {
        await _runStaticInference(_staticImageBytes!);
      } else {
        await _pickFromSource(ImageSource.gallery);
      }
    }
  }

  Future<void> _pickFromSource(ImageSource source) async {
    try {
      final file = await _picker.pickImage(source: source, maxWidth: 1280);
      if (file == null || !mounted || _disposed) return;
      final bytes = await file.readAsBytes();
      if (!mounted || _disposed) return;
      setState(() => _staticImageBytes = bytes);
      await _runStaticInference(bytes);
    } catch (e) {
      if (!mounted || _disposed) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Không chọn được ảnh: $e')),
      );
    }
  }

  Future<void> _runStaticInference(Uint8List bytes) async {
    if (!_worker.isReady || _isProcessingStatic) return;
    setState(() => _isProcessingStatic = true);
    try {
      final res = await _worker.detectEncodedImage(
        imageBytes: bytes,
        confidenceThreshold: _confThreshold,
      );
      if (!mounted || _disposed || res == null) return;
      setState(() => _frame = res);
    } finally {
      if (mounted && !_disposed) {
        setState(() => _isProcessingStatic = false);
      }
    }
  }

  void _showModelInfoSheet() {
    final labels = _worker.labelsConfig?.labels ?? const <CocoLabel>[];
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: StudioColors.card,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(24)),
      ),
      builder: (ctx) => DraggableScrollableSheet(
        expand: false,
        initialChildSize: 0.72,
        maxChildSize: 0.92,
        builder: (_, scrollCtrl) => ListView(
          controller: scrollCtrl,
          padding: const EdgeInsets.fromLTRB(20, 16, 20, 24),
          children: [
            Center(
              child: Container(
                width: 40,
                height: 4,
                decoration: BoxDecoration(
                  color: StudioColors.border,
                  borderRadius: BorderRadius.circular(999),
                ),
              ),
            ),
            const SizedBox(height: 14),
            const Text(
              'Thông số kỹ thuật YOLOv8n',
              style: TextStyle(
                color: StudioColors.ink,
                fontSize: 19,
                fontWeight: FontWeight.w900,
              ),
            ),
            const SizedBox(height: 12),
            _infoRow('Kiến trúc mô hình', 'Ultralytics YOLOv8n (Nano)'),
            _infoRow('Tệp trọng số', 'assets/models/yolov8n.tflite (3.4 MB)'),
            _infoRow('Bộ thực thi', 'tflite_flutter (On-device · 0 byte gửi đi)'),
            _infoRow(
              'Kích thước Tensor',
              _worker.tensorSummary.isEmpty
                  ? '[1, 512, 512, 3] → [1, 84, 5376]'
                  : _worker.tensorSummary,
            ),
            _infoRow('Thuật toán lọc trùng', 'Per-class NMS (IoU = 0.45)'),
            _infoRow('Bộ nhãn', 'COCO 2017 (${labels.length} lớp vật thể)'),
            const SizedBox(height: 16),
            Text(
              'Danh sách ${labels.length} lớp vật thể COCO:',
              style: const TextStyle(
                color: StudioColors.ink,
                fontSize: 14.5,
                fontWeight: FontWeight.w800,
              ),
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 6,
              runSpacing: 6,
              children: labels
                  .map(
                    (l) => Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 10,
                        vertical: 5,
                      ),
                      decoration: BoxDecoration(
                        color: StudioColors.cobaltSoft,
                        borderRadius: BorderRadius.circular(999),
                      ),
                      child: Text(
                        '${l.index}. ${l.vi} (${l.en})',
                        style: const TextStyle(
                          color: StudioColors.ink,
                          fontSize: 12,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                  )
                  .toList(),
            ),
          ],
        ),
      ),
    );
  }

  Widget _infoRow(String k, String v) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 8),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          SizedBox(
            width: 136,
            child: Text(
              k,
              style: const TextStyle(
                color: StudioColors.inkSoft,
                fontSize: 13,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
          Expanded(
            child: Text(
              v,
              style: const TextStyle(
                color: StudioColors.ink,
                fontSize: 13,
                fontWeight: FontWeight.w800,
              ),
            ),
          ),
        ],
      ),
    );
  }

  @override
  void dispose() {
    _disposed = true;
    WidgetsBinding.instance.removeObserver(this);
    unawaited(_releaseCamera());
    unawaited(_worker.dispose());
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'NHOM8 · YOLO Detect',
              style: TextStyle(
                fontSize: 18,
                fontWeight: FontWeight.w900,
                color: StudioColors.ink,
              ),
            ),
            Text(
              'YOLOv8n · 80 lớp COCO · On-device',
              style: TextStyle(
                fontSize: 11.5,
                fontWeight: FontWeight.w700,
                color: StudioColors.inkSoft,
              ),
            ),
          ],
        ),
        actions: [
          IconButton(
            tooltip: 'Thông số mô hình & 80 lớp COCO',
            icon: const Icon(Icons.info_outline_rounded),
            onPressed: _showModelInfoSheet,
          ),
        ],
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 24),
          children: [
            _buildModeTabs(),
            const SizedBox(height: 12),
            _buildViewport(),
            const SizedBox(height: 12),
            if (_mode == DetectMode.camera) _buildCameraActions(),
            if (_mode == DetectMode.gallery) _buildGalleryActions(),
            const SizedBox(height: 12),
            _buildThresholdCard(),
            const SizedBox(height: 12),
            _buildDetectionsSummaryCard(),
          ],
        ),
      ),
    );
  }

  Widget _buildModeTabs() {
    return Container(
      padding: const EdgeInsets.all(4),
      decoration: BoxDecoration(
        color: StudioColors.sand,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: StudioColors.border),
      ),
      child: Row(
        children: DetectMode.values.map((m) {
          final selected = m == _mode;
          return Expanded(
            child: InkWell(
              borderRadius: BorderRadius.circular(12),
              onTap: () => _switchMode(m),
              child: Container(
                padding: const EdgeInsets.symmetric(vertical: 10),
                decoration: BoxDecoration(
                  color: selected ? StudioColors.cobalt : Colors.transparent,
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    Icon(
                      m.icon,
                      size: 16,
                      color: selected ? StudioColors.ivory : StudioColors.ink,
                    ),
                    const SizedBox(width: 5),
                    Text(
                      m.label,
                      style: TextStyle(
                        fontSize: 13,
                        fontWeight: FontWeight.w800,
                        color: selected ? StudioColors.ivory : StudioColors.ink,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          );
        }).toList(),
      ),
    );
  }

  Widget _buildViewport() {
    final fpsText = _frame.fps > 0 ? _frame.fps.toStringAsFixed(1) : '—';
    return AspectRatio(
      aspectRatio: 3 / 4,
      child: Container(
        decoration: BoxDecoration(
          color: StudioColors.darkViewport,
          borderRadius: BorderRadius.circular(22),
          border: Border.all(
            color: StudioColors.cobalt.withValues(alpha: 0.35),
            width: 2,
          ),
        ),
        clipBehavior: Clip.antiAlias,
        child: Stack(
          fit: StackFit.expand,
          children: [
            _buildViewportMedia(),
            if (_frame.objects.isNotEmpty)
              CustomPaint(
                painter: YoloBoxesPainter(
                  objects: _frame.objects,
                  showBilingual: _showBilingual,
                ),
              ),
            Positioned(
              top: 10,
              left: 10,
              right: 10,
              child: Container(
                padding:
                    const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
                decoration: BoxDecoration(
                  color: StudioColors.darkViewport.withValues(alpha: 0.82),
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(
                    color: StudioColors.coral.withValues(alpha: 0.7),
                  ),
                ),
                child: Row(
                  children: [
                    Container(
                      width: 8,
                      height: 8,
                      decoration: BoxDecoration(
                        color: _worker.isReady
                            ? const Color(0xFF4ADE80)
                            : StudioColors.coral,
                        shape: BoxShape.circle,
                      ),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        _modelLoading
                            ? 'Đang nạp YOLOv8n...'
                            : _modelError != null
                                ? 'Lỗi nạp mô hình'
                                : 'YOLOv8n · $fpsText FPS · ${_frame.inferenceMs} ms · ${_frame.objects.length} vật thể',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(
                          color: StudioColors.ivory,
                          fontSize: 12,
                          fontWeight: FontWeight.w800,
                          fontFeatures: [FontFeature.tabularFigures()],
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
            if (_isProcessingStatic)
              Container(
                color: Colors.black38,
                child: const Center(
                  child: CircularProgressIndicator(color: StudioColors.coral),
                ),
              ),
          ],
        ),
      ),
    );
  }

  Widget _buildViewportMedia() {
    if (_modelError != null) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(20),
          child: Text(
            _modelError!,
            textAlign: TextAlign.center,
            style: const TextStyle(color: StudioColors.ivory, fontSize: 13.5),
          ),
        ),
      );
    }

    if (_mode == DetectMode.camera) {
      final ctrl = _cameraController;
      if (ctrl != null && ctrl.value.isInitialized) {
        final ps = ctrl.value.previewSize;
        if (ps == null) return CameraPreview(ctrl);
        final ratio = ps.height / ps.width;
        return FittedBox(
          fit: BoxFit.cover,
          clipBehavior: Clip.hardEdge,
          child: SizedBox(
            width: 300,
            height: 300 / ratio,
            child: CameraPreview(ctrl),
          ),
        );
      }
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Icon(
                Icons.videocam_outlined,
                color: StudioColors.coral,
                size: 42,
              ),
              const SizedBox(height: 12),
              Text(
                _cameraStatusMessage ?? 'Camera đang chờ khởi động...',
                textAlign: TextAlign.center,
                style: const TextStyle(
                  color: StudioColors.ivory,
                  fontSize: 13.5,
                  height: 1.4,
                ),
              ),
              if (_cameraPermDenied) ...[
                const SizedBox(height: 12),
                ElevatedButton(
                  onPressed: () => openAppSettings(),
                  style: ElevatedButton.styleFrom(
                    backgroundColor: StudioColors.coral,
                    foregroundColor: StudioColors.ink,
                  ),
                  child: const Text('Mở Cài đặt cấp quyền'),
                ),
              ],
            ],
          ),
        ),
      );
    }

    if (_staticImageBytes != null) {
      return Image.memory(
        _staticImageBytes!,
        fit: BoxFit.fill,
        gaplessPlayback: true,
      );
    }

    return Center(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          const Icon(
            Icons.add_photo_alternate_outlined,
            color: StudioColors.coral,
            size: 46,
          ),
          const SizedBox(height: 10),
          const Text(
            'Chọn ảnh từ thư viện để YOLO nhận diện',
            style: TextStyle(color: StudioColors.ivory, fontSize: 14),
          ),
          const SizedBox(height: 12),
          ElevatedButton.icon(
            onPressed: () => _pickFromSource(ImageSource.gallery),
            style: ElevatedButton.styleFrom(
              backgroundColor: StudioColors.coral,
              foregroundColor: StudioColors.ink,
            ),
            icon: const Icon(Icons.photo_library_outlined),
            label: const Text(
              'Mở thư viện ảnh',
              style: TextStyle(fontWeight: FontWeight.w800),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildCameraActions() {
    final lensLabel = (_cameras.isNotEmpty &&
            _cameraIdx < _cameras.length &&
            _cameras[_cameraIdx].lensDirection == CameraLensDirection.front)
        ? 'Trước'
        : 'Sau';
    return OutlinedButton.icon(
      style: OutlinedButton.styleFrom(
        minimumSize: const Size.fromHeight(48),
        backgroundColor: StudioColors.card,
        foregroundColor: StudioColors.ink,
        side: const BorderSide(color: StudioColors.border, width: 1.5),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
      ),
      onPressed: _cameras.length >= 2 && !_isSwitchingCamera
          ? _switchCamera
          : null,
      icon: const Icon(Icons.cameraswitch_outlined),
      label: Text(
        'Đổi camera (Đang dùng: $lensLabel)',
        style: const TextStyle(fontWeight: FontWeight.w800),
      ),
    );
  }

  Widget _buildGalleryActions() {
    return Row(
      children: [
        Expanded(
          child: ElevatedButton.icon(
            style: ElevatedButton.styleFrom(
              minimumSize: const Size.fromHeight(48),
              backgroundColor: StudioColors.cobalt,
              foregroundColor: StudioColors.ivory,
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(14),
              ),
            ),
            onPressed: () => _pickFromSource(ImageSource.gallery),
            icon: const Icon(Icons.photo_library_outlined, size: 18),
            label: const Text(
              'Chọn ảnh',
              style: TextStyle(fontWeight: FontWeight.w800),
            ),
          ),
        ),
        const SizedBox(width: 10),
        Expanded(
          child: OutlinedButton.icon(
            style: OutlinedButton.styleFrom(
              minimumSize: const Size.fromHeight(48),
              backgroundColor: StudioColors.card,
              foregroundColor: StudioColors.ink,
              side: const BorderSide(color: StudioColors.border, width: 1.5),
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(14),
              ),
            ),
            onPressed: () => _pickFromSource(ImageSource.camera),
            icon: const Icon(Icons.camera_alt_outlined, size: 18),
            label: const Text(
              'Chụp ảnh',
              style: TextStyle(fontWeight: FontWeight.w800),
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildThresholdCard() {
    final pct = _confPercent.round();
    return Container(
      padding: const EdgeInsets.fromLTRB(14, 12, 14, 10),
      decoration: BoxDecoration(
        color: StudioColors.card,
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: StudioColors.border, width: 1.5),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Text(
                'Ngưỡng tin cậy (Confidence)',
                style: TextStyle(
                  color: StudioColors.ink,
                  fontSize: 13.5,
                  fontWeight: FontWeight.w800,
                ),
              ),
              const Spacer(),
              Container(
                padding:
                    const EdgeInsets.symmetric(horizontal: 10, vertical: 3),
                decoration: BoxDecoration(
                  color: StudioColors.cobaltSoft,
                  borderRadius: BorderRadius.circular(999),
                ),
                child: Text(
                  '$pct%',
                  style: const TextStyle(
                    color: StudioColors.cobalt,
                    fontSize: 13,
                    fontWeight: FontWeight.w900,
                  ),
                ),
              ),
            ],
          ),
          Slider(
            value: _confPercent.clamp(25.0, 90.0),
            min: 25.0,
            max: 90.0,
            divisions: 13,
            activeColor: StudioColors.cobalt,
            onChanged: (v) {
              setState(() => _confPercent = v.roundToDouble().clamp(25.0, 90.0));
            },
            onChangeEnd: (_) {
              if (_mode != DetectMode.camera && _staticImageBytes != null) {
                unawaited(_runStaticInference(_staticImageBytes!));
              }
            },
          ),
          Row(
            children: [
              const Expanded(
                child: Text(
                  'Hiển thị nhãn song ngữ (Việt / Anh)',
                  style: TextStyle(
                    color: StudioColors.inkSoft,
                    fontSize: 12.5,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
              Switch(
                value: _showBilingual,
                activeThumbColor: StudioColors.cobalt,
                onChanged: (v) => setState(() => _showBilingual = v),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildDetectionsSummaryCard() {
    final counts = _frame.classCounts;
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: StudioColors.card,
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: StudioColors.border, width: 1.5),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Text(
                'VẬT THỂ PHÁT HIỆN ĐƯỢC',
                style: TextStyle(
                  color: StudioColors.ink,
                  fontSize: 12,
                  fontWeight: FontWeight.w900,
                  letterSpacing: 0.5,
                ),
              ),
              const Spacer(),
              Container(
                padding:
                    const EdgeInsets.symmetric(horizontal: 10, vertical: 3),
                decoration: BoxDecoration(
                  color: _frame.objects.isNotEmpty
                      ? StudioColors.successSoft
                      : StudioColors.sand,
                  borderRadius: BorderRadius.circular(999),
                ),
                child: Text(
                  'Tổng: ${_frame.objects.length}',
                  style: TextStyle(
                    color: _frame.objects.isNotEmpty
                        ? StudioColors.success
                        : StudioColors.inkSoft,
                    fontSize: 12,
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 10),
          if (_frame.objects.isEmpty)
            const Text(
              'Chưa phát hiện vật thể nào đạt ngưỡng tin cậy hiện tại. Hãy đưa vật thể (người, điện thoại, laptop, chai nước, ghế...) vào khung hoặc hạ thanh ngưỡng xuống.',
              style: TextStyle(
                color: StudioColors.inkSoft,
                fontSize: 13,
                height: 1.4,
              ),
            )
          else ...[
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: counts.entries
                  .map(
                    (e) => Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 10,
                        vertical: 6,
                      ),
                      decoration: BoxDecoration(
                        color: StudioColors.cobaltSoft,
                        borderRadius: BorderRadius.circular(10),
                      ),
                      child: Text(
                        '${e.key}: ${e.value}',
                        style: const TextStyle(
                          color: StudioColors.ink,
                          fontSize: 12.5,
                          fontWeight: FontWeight.w800,
                        ),
                      ),
                    ),
                  )
                  .toList(),
            ),
            const SizedBox(height: 10),
            ..._frame.objects.take(8).map((o) {
              final c = colorForCocoClass(o.classId);
              final pct = (o.confidence * 100).round();
              return Padding(
                padding: const EdgeInsets.only(bottom: 6),
                child: Row(
                  children: [
                    Container(
                      width: 10,
                      height: 10,
                      decoration: BoxDecoration(
                        color: c,
                        shape: BoxShape.circle,
                      ),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        '${o.labelVi} (${o.labelEn})',
                        style: const TextStyle(
                          color: StudioColors.ink,
                          fontSize: 13,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                    ),
                    Text(
                      '$pct%',
                      style: TextStyle(
                        color: c,
                        fontSize: 13,
                        fontWeight: FontWeight.w900,
                      ),
                    ),
                  ],
                ),
              );
            }),
          ],
        ],
      ),
    );
  }
}
