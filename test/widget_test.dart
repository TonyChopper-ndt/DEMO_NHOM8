import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:nhom8/features/yolo_detect/yolo_models.dart';
import 'package:nhom8/main.dart';

void main() {
  test('coco_labels_vi.json contains all 80 COCO classes', () {
    final raw = File('assets/models/coco_labels_vi.json').readAsStringSync();
    final cfg = CocoLabelsConfig.fromJsonString(raw);
    expect(cfg.labels.length, 80);
    expect(cfg.byIndex(0).en, 'person');
    expect(cfg.byIndex(0).vi, 'Người');
    expect(cfg.byIndex(67).en, 'cell phone');
    expect(cfg.byIndex(63).en, 'laptop');
  });

  test('YoloDetectionFrame counts multiple objects per class accurately', () {
    const frame = YoloDetectionFrame(
      objects: [
        DetectedObject(
          classId: 0,
          labelEn: 'person',
          labelVi: 'Người',
          confidence: 0.91,
          left: 0.1,
          top: 0.1,
          right: 0.5,
          bottom: 0.9,
        ),
        DetectedObject(
          classId: 67,
          labelEn: 'cell phone',
          labelVi: 'Điện thoại',
          confidence: 0.82,
          left: 0.4,
          top: 0.4,
          right: 0.6,
          bottom: 0.7,
        ),
        DetectedObject(
          classId: 0,
          labelEn: 'person',
          labelVi: 'Người',
          confidence: 0.78,
          left: 0.5,
          top: 0.1,
          right: 0.9,
          bottom: 0.9,
        ),
      ],
      inferenceMs: 42,
      fps: 15.0,
      tensorSummary: '[1, 512, 512, 3] → [1, 84, 5376]',
    );

    final counts = frame.classCounts;
    expect(counts['Người (person)'], 2);
    expect(counts['Điện thoại (cell phone)'], 1);
  });

  testWidgets('Nhom8YoloApp renders Camera & Gallery modes, slider & summary',
      (WidgetTester tester) async {
    await tester.pumpWidget(const Nhom8YoloApp(autoStartCamera: false));
    await tester.pump();

    expect(find.text('NHOM8 · YOLO Detect'), findsOneWidget);
    expect(find.text('Camera'), findsOneWidget);
    expect(find.text('Thư viện'), findsOneWidget);
    expect(find.text('Ảnh mẫu'), findsNothing);

    await tester.scrollUntilVisible(
      find.text('Ngưỡng tin cậy (Confidence)'),
      200,
    );
    expect(find.text('Ngưỡng tin cậy (Confidence)'), findsOneWidget);

    await tester.scrollUntilVisible(
      find.text('VẬT THỂ PHÁT HIỆN ĐƯỢC'),
      200,
    );
    expect(find.text('VẬT THỂ PHÁT HIỆN ĐƯỢC'), findsOneWidget);
  });
}
