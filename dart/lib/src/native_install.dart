// Download, verify and install the native `libpdf_oxide` library for this
// package's version. Run as `dart run pdf_oxide:install`; the loader in
// `pdf_oxide.dart` looks in the same place (see [installedLibraryPath]).
//
// The archive `libpdf_oxide-v<version>-<platform>.tar.gz` and the checksum
// manifest `native-manifest.json` come from the GitHub Release of this
// version (the release workflow writes the manifest from the archives it
// uploads). The archive is installed only if its SHA-256 matches the
// manifest entry for this platform and the manifest is for this version;
// every other outcome is an error and leaves nothing installed. There is no
// way to skip the check.
import 'dart:convert';
import 'dart:io';
import 'dart:isolate';

import 'package:crypto/crypto.dart';

/// This package's version. Kept in sync with pubspec.yaml by
/// scripts/sync_version.py.
const String packageVersion = '0.3.82';

const String _defaultBaseUrl =
    'https://github.com/yfedoseev/pdf_oxide/releases/download';
const String manifestName = 'native-manifest.json';

/// The library's file name on this OS.
String nativeLibraryName() => Platform.isMacOS
    ? 'libpdf_oxide.dylib'
    : Platform.isWindows
    ? 'pdf_oxide.dll'
    : 'libpdf_oxide.so';

/// The release platform key for this host, or null when no prebuilt library
/// ships for it.
String? nativePlatformKey() {
  final v = Platform.version;
  final arm = v.contains('arm64') || v.contains('aarch64');
  final x64 = v.contains('x64');
  if (Platform.isLinux) {
    if (arm) return 'linux-aarch64';
    if (x64) return 'linux-x86_64';
  } else if (Platform.isMacOS) {
    if (arm) return 'darwin-arm64';
    if (x64) return 'darwin-x86_64';
  } else if (Platform.isWindows) {
    if (x64 && !arm) return 'windows-x64';
  }
  return null;
}

/// Root of the per-user cache: `PDF_OXIDE_CACHE_DIR`, else the platform's
/// user cache directory followed by `pdf_oxide`.
String nativeCacheRoot() {
  final env = Platform.environment;
  final override = env['PDF_OXIDE_CACHE_DIR'];
  if (override != null && override.isNotEmpty) return override;
  // A shared temporary directory is no cache for a library that is loaded
  // into the process: another user could plant one there.
  String required(String? value, String name) {
    if (value == null || value.isEmpty) {
      throw StateError(
        'pdf_oxide: no per-user cache directory ($name is not set); '
        'set PDF_OXIDE_CACHE_DIR to a directory only you can write',
      );
    }
    return value;
  }

  if (Platform.isWindows) {
    final base = required(
      env['LOCALAPPDATA'] ?? env['APPDATA'],
      'LOCALAPPDATA',
    );
    return '$base\\pdf_oxide';
  }
  final home = required(env['HOME'], 'HOME');
  if (Platform.isMacOS) return '$home/Library/Caches/pdf_oxide';
  final xdg = env['XDG_CACHE_HOME'];
  return '${xdg != null && xdg.isNotEmpty ? xdg : '$home/.cache'}/pdf_oxide';
}

/// Where the installer puts the library for this version and platform, or
/// null when no prebuilt library ships for this host.
String? installedLibraryPath() {
  final key = nativePlatformKey();
  if (key == null) return null;
  return '${nativeCacheRoot()}/$packageVersion/$key/${nativeLibraryName()}';
}

/// Where a build of the source checkout this package is in leaves the library,
/// from the package's own location, or null when that is not known (a compiled
/// program).
String? checkoutLibraryPath() {
  final Uri? library;
  try {
    library = Isolate.resolvePackageUriSync(
      Uri.parse('package:pdf_oxide/pdf_oxide.dart'),
    );
  } on UnsupportedError {
    return null;
  }
  if (library == null || !library.isScheme('file')) return null;
  return library
      .resolve('../../target/release/${nativeLibraryName()}')
      .toFilePath();
}

/// Remove the userinfo and the query/fragment of every URL in [text], so a
/// mirror URL carrying a password or token never reaches output or an error.
String scrubSecrets(String text) => text
    .replaceAllMapped(
      RegExp(r'\b([a-zA-Z][a-zA-Z0-9+.-]*://)[^/\s@]*@'),
      (m) => m.group(1)!,
    )
    .replaceAllMapped(
      RegExp(r'\b([a-zA-Z][a-zA-Z0-9+.-]*://[^\s?#]*)[?#]\S*'),
      (m) => m.group(1)!,
    );

/// A failure to obtain or verify the native library.
class NativeInstallException implements Exception {
  NativeInstallException(String message) : message = scrubSecrets(message);
  final String message;
  @override
  String toString() => 'pdf_oxide: $message';
}

/// Download, verify and install the library; returns its path.
///
/// [baseUrl] defaults to `PDF_OXIDE_NATIVE_BASE_URL`, else the project's
/// GitHub Releases; assets are fetched from `<baseUrl>/v<version>/<asset>`.
/// Only `https` and `file` URLs are used. [log] receives progress lines.
Future<String> installNativeLibrary({
  String? baseUrl,
  void Function(String line)? log,
}) async {
  final say = (String s) => (log ?? (_) {})(scrubSecrets(s));
  final key = nativePlatformKey();
  if (key == null) {
    throw NativeInstallException(
      'no prebuilt library ships for ${Platform.operatingSystem} '
      '(${Platform.version}); build libpdf_oxide from source and set '
      'PDF_OXIDE_LIB_PATH',
    );
  }
  final target = installedLibraryPath()!;
  if (File(target).existsSync()) {
    say('native library already installed at $target');
    return target;
  }
  final env = Platform.environment['PDF_OXIDE_NATIVE_BASE_URL'];
  var base = baseUrl ?? (env != null && env.isNotEmpty ? env : _defaultBaseUrl);
  while (base.endsWith('/')) {
    base = base.substring(0, base.length - 1);
  }
  final tag = 'v$packageVersion';
  final libName = nativeLibraryName();

  final work = Directory.systemTemp.createTempSync('pdf_oxide_install_');
  try {
    final manifestUrl = '$base/$tag/$manifestName';
    say('fetching checksums: $manifestUrl');
    final List<int> manifestBytes;
    try {
      manifestBytes = await _fetch(manifestUrl);
    } on Exception catch (e) {
      throw NativeInstallException(
        'could not download the checksum manifest $manifestName from '
        '$manifestUrl ($e); the native library cannot be verified, so it '
        'is not installed',
      );
    }
    final expected = _entryFor(manifestBytes, tag, key, manifestUrl);

    final archiveUrl = '$base/$tag/${expected.file}';
    say('downloading: $archiveUrl');
    final List<int> archive;
    try {
      archive = await _fetch(archiveUrl);
    } on Exception catch (e) {
      throw NativeInstallException('download failed: $archiveUrl ($e)');
    }
    final actual = sha256.convert(archive).toString();
    if (actual != expected.sha256) {
      throw NativeInstallException(
        'checksum mismatch for ${expected.file} — refusing to install.\n'
        '  expected ${expected.sha256}\n  got      $actual',
      );
    }
    say('sha256 ok ($actual)');

    final archiveFile = File('${work.path}/archive.tar.gz')
      ..writeAsBytesSync(archive);
    final stage = Directory('${work.path}/stage')..createSync();
    // Extract only the library; nothing else in the archive is written.
    final tar = await Process.run('tar', [
      '-xzf',
      archiveFile.path,
      '-C',
      stage.path,
      libName,
    ]);
    final extracted = File('${stage.path}/$libName');
    if (tar.exitCode != 0 ||
        !extracted.existsSync() ||
        FileSystemEntity.isLinkSync(extracted.path)) {
      throw NativeInstallException(
        'archive ${expected.file} does not contain $libName: ${tar.stderr}',
      );
    }
    final dest = File(target);
    dest.parent.createSync(recursive: true);
    try {
      extracted.renameSync(target);
    } on FileSystemException {
      // Different filesystem from the temp dir: copy beside the target, then
      // rename into place so a partial file is never at the final path.
      final partial = extracted.copySync('$target.partial');
      partial.renameSync(target);
    }
    say('installed native library to $target');
    return target;
  } finally {
    work.deleteSync(recursive: true);
  }
}

class _Entry {
  _Entry(this.file, this.sha256);
  final String file;
  final String sha256;
}

_Entry _entryFor(List<int> bytes, String tag, String key, String url) {
  final Object? decoded;
  try {
    decoded = jsonDecode(utf8.decode(bytes));
  } on FormatException catch (e) {
    throw NativeInstallException(
      '$manifestName from $url is not valid JSON: $e',
    );
  }
  if (decoded is! Map<String, dynamic> ||
      decoded['platforms'] is! Map<String, dynamic>) {
    throw NativeInstallException(
      '$manifestName from $url has no `platforms` table',
    );
  }
  final published = decoded['version'];
  if (published != tag) {
    throw NativeInstallException(
      '$manifestName from $url is for ${published ?? '(no version)'}, not $tag',
    );
  }
  final entry = (decoded['platforms'] as Map<String, dynamic>)[key];
  if (entry is! Map<String, dynamic>) {
    throw NativeInstallException(
      '$manifestName for $tag has no entry for $key',
    );
  }
  final file = entry['file'];
  final sha = entry['sha256'];
  final expectedFile = 'libpdf_oxide-$tag-$key.tar.gz';
  if (file != expectedFile) {
    throw NativeInstallException(
      '$manifestName entry for $key names ${file ?? '(nothing)'}, expected $expectedFile',
    );
  }
  if (sha is! String || !RegExp(r'^[0-9a-f]{64}$').hasMatch(sha)) {
    throw NativeInstallException(
      '$manifestName entry for $key has no valid sha256 (want 64 lowercase hex digits)',
    );
  }
  return _Entry(expectedFile, sha);
}

Future<List<int>> _fetch(String url) async {
  final uri = Uri.parse(url);
  if (uri.scheme == 'file') {
    return File.fromUri(uri.replace(query: null)).readAsBytes();
  }
  if (uri.scheme != 'https') {
    throw NativeInstallException(
      'refusing to download over ${uri.scheme}: $url',
    );
  }
  final client = HttpClient()..connectionTimeout = const Duration(seconds: 30);
  try {
    final request = await client.getUrl(uri);
    request.followRedirects = false;
    var response = await request.close();
    var current = uri;
    var redirects = 0;
    while (response.isRedirect) {
      if (++redirects > 5) throw const HttpException('too many redirects');
      final location = response.headers.value(HttpHeaders.locationHeader);
      await response.drain<void>();
      if (location == null)
        throw const HttpException('redirect without location');
      final next = current.resolve(location);
      if (next.scheme != 'https') {
        throw HttpException('refusing a redirect to ${next.scheme}');
      }
      current = next;
      final r = await client.getUrl(next);
      r.followRedirects = false;
      response = await r.close();
    }
    if (response.statusCode != HttpStatus.ok) {
      await response.drain<void>();
      throw HttpException('HTTP ${response.statusCode}');
    }
    final out = <int>[];
    await for (final chunk in response) {
      out.addAll(chunk);
    }
    if (out.isEmpty) throw const HttpException('empty response');
    return out;
  } finally {
    client.close(force: true);
  }
}

/// Why the library at [path] cannot be used with this package, or null. A
/// library of another version (an exported development build in
/// `PDF_OXIDE_LIB_PATH` or `PDF_OXIDE_LIB_DIR`, a stale system copy) does not
/// match the functions this package binds, so it is refused rather than
/// called.
String? nativeVersionMismatch(String loaded, String path) {
  if (loaded == packageVersion) return null;
  return 'The pdf_oxide native library at $path is version $loaded, but this '
      'package is version $packageVersion. Point PDF_OXIDE_LIB_PATH or '
      'PDF_OXIDE_LIB_DIR at a $packageVersion library, or unset them to use '
      'the one `dart run pdf_oxide:install` installed.';
}
