import 'package:material_ui/material_ui.dart';

import 'core/app_theme.dart';
import 'features/yolo_detect/yolo_detect_screen.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const Nhom8YoloApp());
}

class Nhom8YoloApp extends StatelessWidget {
  final bool autoStartCamera;

  const Nhom8YoloApp({super.key, this.autoStartCamera = true});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'NHOM8 YOLO Detect',
      debugShowCheckedModeBanner: false,
      theme: AppTheme.build(),
      home: YoloDetectScreen(autoStartCamera: autoStartCamera),
    );
  }
}
