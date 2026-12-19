// `dart run pdf_oxide:install` — download the native library for this
// package's version, verify it against the release's checksum manifest and
// install it where the loader looks. Exits non-zero, saying why, when the
// library cannot be downloaded or verified.
import 'dart:io';

import 'package:pdf_oxide/src/native_install.dart';

Future<void> main(List<String> args) async {
  if (args.contains('-h') || args.contains('--help')) {
    stdout.writeln(
      'usage: dart run pdf_oxide:install\n\n'
      'Downloads libpdf_oxide v$packageVersion for this platform, checks its\n'
      'SHA-256 against the release\'s $manifestName and installs it to\n'
      '  ${installedLibraryPath() ?? '(no prebuilt library for this platform)'}\n\n'
      'Environment: PDF_OXIDE_NATIVE_BASE_URL (mirror laid out as\n'
      '<url>/<tag>/<asset>), PDF_OXIDE_CACHE_DIR (install root).',
    );
    return;
  }
  try {
    final path = await installNativeLibrary(
      log: (line) => stdout.writeln('[pdf_oxide] $line'),
    );
    stdout.writeln(path);
  } on NativeInstallException catch (e) {
    stderr.writeln('[pdf_oxide] error: ${e.message}');
    stderr.writeln(
      '[pdf_oxide] Manual install: download '
      'libpdf_oxide-v$packageVersion-<platform>.tar.gz and $manifestName from '
      'https://github.com/yfedoseev/pdf_oxide/releases/tag/v$packageVersion, '
      'check the SHA-256, extract the library and set PDF_OXIDE_LIB_PATH.',
    );
    exitCode = 1;
  }
}
