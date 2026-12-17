import 'dart:convert';
import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

/// Một nhãn vật thể trong bộ 80 lớp chuẩn COCO (`assets/models/coco_labels_vi.json`).
class CocoLabel {
  final int index;
  final String en;
  final String vi;

  const CocoLabel({
    required this.index,
    required this.en,
    required this.vi,
  });

  factory CocoLabel.fromJson(Map<String, dynamic> json) {
    return CocoLabel(
      index: (json['index'] as num).toInt(),
      en: (json['en'] ?? 'object').toString(),
      vi: (json['vi'] ?? 'Vật thể').toString(),
    );
  }
}

/// Cấu hình 80 lớp COCO tải từ `assets/models/coco_labels_vi.json`.
class CocoLabelsConfig {
  final String architecture;
  final String dataset;
  final double defaultConfidence;
  final double defaultIou;
  final List<CocoLabel> labels;

  const CocoLabelsConfig({
    required this.architecture,
    required this.dataset,
    required this.defaultConfidence,
    required this.defaultIou,
    required this.labels,
  });

  factory CocoLabelsConfig.fromJsonString(String raw) {
    final map = jsonDecode(raw) as Map<String, dynamic>;
    final list = (map['labels'] as List<dynamic>? ?? const [])
        .whereType<Map<String, dynamic>>()
        .map(CocoLabel.fromJson)
        .toList()
      ..sort((a, b) => a.index.compareTo(b.index));

    return CocoLabelsConfig(
      architecture: (map['architecture'] ?? 'YOLOv8n').toString(),
      dataset: (map['dataset'] ?? 'COCO 2017 (80 classes)').toString(),
      defaultConfidence:
          (map['defaultConfidence'] as num?)?.toDouble() ?? 0.45,
      defaultIou: (map['defaultIou'] as num?)?.toDouble() ?? 0.45,
      labels: list,
    );
  }

  CocoLabel byIndex(int idx) {
    if (idx >= 0 && idx < labels.length && labels[idx].index == idx) {
      return labels[idx];
    }
    for (final l in labels) {
      if (l.index == idx) return l;
    }
    return CocoLabel(index: idx, en: 'class_$idx', vi: 'Vật thể #$idx');
  }
}

/// Một vật thể phát hiện được (tọa độ chuẩn hóa [0.0 .. 1.0]).
class DetectedObject {
  final int classId;
  final String labelEn;
  final String labelVi;
  final double confidence;
  final double left;
  final double top;
  final double right;
  final double bottom;

  const DetectedObject({
    required this.classId,
    required this.labelEn,
    required this.labelVi,
    required this.confidence,
    required this.left,
    required this.top,
    required this.right,
    required this.bottom,
  });

  double get width => math.max(0.0, right - left);
  double get height => math.max(0.0, bottom - top);
  double get area => width * height;
}

/// Kết quả suy luận đa vật thể của 1 khung hình YOLO.
class YoloDetectionFrame {
  final List<DetectedObject> objects;
  final int inferenceMs;
  final double fps;
  final String tensorSummary;
  final String? errorMessage;

  const YoloDetectionFrame({
    required this.objects,
    required this.inferenceMs,
    required this.fps,
    required this.tensorSummary,
    this.errorMessage,
  });

  factory YoloDetectionFrame.empty({String tensorSummary = ''}) {
    return YoloDetectionFrame(
      objects: const [],
      inferenceMs: 0,
      fps: 0.0,
      tensorSummary: tensorSummary,
    );
  }

  /// Đếm số lượng theo từng lớp vật thể (sắp xếp giảm dần).
  Map<String, int> get classCounts {
    final map = <String, int>{};
    for (final o in objects) {
      final key = '${o.labelVi} (${o.labelEn})';
      map[key] = (map[key] ?? 0) + 1;
    }
    final entries = map.entries.toList()
      ..sort((a, b) => b.value.compareTo(a.value));
    return Map<String, int>.fromEntries(entries);
  }
}

/// Bảng màu trực quan cho 80 lớp vật thể (dễ phân biệt nhiều khung cùng lúc).
Color colorForCocoClass(int classId) {
  const palette = <Color>[
    Color(0xFF263DDF), // Cobalt (person)
    Color(0xFFFF5A3C), // Coral
    Color(0xFF0D9488), // Teal
    Color(0xFFD97706), // Amber
    Color(0xFF7C3AED), // Violet
    Color(0xFFDB2777), // Pink
    Color(0xFF16A34A), // Green
    Color(0xFF0284C7), // Sky
    Color(0xFFEA580C), // Orange
    Color(0xFF4F46E5), // Indigo
  ];
  return palette[classId.abs() % palette.length];
}

/// Vẽ nhiều Bounding Box màu sắc + nhãn song ngữ + % tin cậy lên ảnh / camera.
class YoloBoxesPainter extends CustomPainter {
  final List<DetectedObject> objects;
  final bool showBilingual;

  const YoloBoxesPainter({
    required this.objects,
    this.showBilingual = false,
  });

  @override
  void paint(Canvas canvas, Size size) {
    for (final obj in objects) {
      final color = colorForCocoClass(obj.classId);
      final rect = Rect.fromLTRB(
        (obj.left * size.width).clamp(2.0, size.width - 2.0),
        (obj.top * size.height).clamp(2.0, size.height - 2.0),
        (obj.right * size.width).clamp(2.0, size.width - 2.0),
        (obj.bottom * size.height).clamp(2.0, size.height - 2.0),
      );

      final fillPaint = Paint()
        ..color = color.withValues(alpha: 0.14)
        ..style = PaintingStyle.fill;
      final strokePaint = Paint()
        ..color = color
        ..strokeWidth = 2.6
        ..style = PaintingStyle.stroke;

      final rrect = RRect.fromRectAndRadius(rect, const Radius.circular(10));
      canvas.drawRRect(rrect, fillPaint);
      canvas.drawRRect(rrect, strokePaint);

      final pct = (obj.confidence * 100).round();
      final caption = showBilingual
          ? '${obj.labelVi} (${obj.labelEn}) · $pct%'
          : '${obj.labelVi} · $pct%';

      final tp = TextPainter(
        text: TextSpan(
          text: caption,
          style: const TextStyle(
            color: Colors.white,
            fontSize: 12,
            fontWeight: FontWeight.w800,
          ),
        ),
        textDirection: TextDirection.ltr,
        maxLines: 1,
      )..layout(maxWidth: math.max(60.0, size.width - 16));

      final pillW = tp.width + 14;
      final pillH = tp.height + 6;
      final pillLeft =
          rect.left.clamp(4.0, math.max(4.0, size.width - pillW - 4.0));
      final pillTop = rect.top >= pillH + 4
          ? rect.top - pillH - 2
          : (rect.top + 4).clamp(4.0, math.max(4.0, size.height - pillH - 4.0));

      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromLTWH(pillLeft.toDouble(), pillTop.toDouble(), pillW, pillH),
          const Radius.circular(8),
        ),
        Paint()..color = color,
      );
      tp.paint(
        canvas,
        Offset(pillLeft.toDouble() + 7, pillTop.toDouble() + 3),
      );
    }
  }

  @override
  bool shouldRepaint(covariant YoloBoxesPainter oldDelegate) {
    return oldDelegate.objects != objects ||
        oldDelegate.showBilingual != showBilingual;
  }
}
