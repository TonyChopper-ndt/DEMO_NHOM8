import 'package:material_ui/material_ui.dart';

abstract final class StudioColors {
  static const Color ivory = Color(0xFFFFF5E3);
  static const Color card = Color(0xFFFFFDF9);
  static const Color sand = Color(0xFFF3E7CF);
  static const Color ink = Color(0xFF17256F);
  static const Color inkSoft = Color(0xFF3A4994);
  static const Color cobalt = Color(0xFF263DDF);
  static const Color cobaltSoft = Color(0xFFE8ECFF);
  static const Color coral = Color(0xFFFF785B);
  static const Color coralSoft = Color(0xFFFFE8E2);
  static const Color border = Color(0xFFD5DCF5);
  static const Color darkViewport = Color(0xFF0E153A);
  static const Color success = Color(0xFF15803D);
  static const Color successSoft = Color(0xFFDCFCE7);
}

class AppTheme {
  static ThemeData build() {
    return ThemeData(
      useMaterial3: true,
      scaffoldBackgroundColor: StudioColors.ivory,
      colorScheme: ColorScheme.fromSeed(
        seedColor: StudioColors.cobalt,
        surface: StudioColors.ivory,
      ),
      appBarTheme: const AppBarTheme(
        backgroundColor: StudioColors.ivory,
        foregroundColor: StudioColors.ink,
        surfaceTintColor: Colors.transparent,
        elevation: 0,
      ),
    );
  }
}
