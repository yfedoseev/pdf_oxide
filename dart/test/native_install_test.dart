// The package carries no native library: `dart run pdf_oxide:install`
// downloads it for this package's version, checks it against the release's
// checksum manifest, and the loader then finds it with no environment set.
//
// These tests install the package into a throwaway consumer project (a path
// dependency, resolved offline from the pub cache) and run the installer
// against a local `file://` release laid out like a GitHub Release, built the
// way the release workflow builds it (a tarball holding just the library,
// and a manifest written by scripts/generate_native_manifest.py).
@TestOn('linux || mac-os')
@Timeout(Duration(minutes: 5))
library;

import 'dart:convert';
import 'dart:io';

import 'package:test/test.dart';

final _packageDir = Directory.current.path;
final _repoDir = Directory(_packageDir).parent.path;

String get _tag {
  final pubspec = File('$_packageDir/pubspec.yaml').readAsStringSync();
  final m = RegExp(r'^version:\s*(\S+)', multiLine: true).firstMatch(pubspec)!;
  return 'v${m.group(1)}';
}

String get _libName =>
    Platform.isMacOS ? 'libpdf_oxide.dylib' : 'libpdf_oxide.so';

String get _platformKey {
  final arm =
      Platform.version.contains('arm64') ||
      Platform.version.contains('aarch64');
  if (Platform.isMacOS) return arm ? 'darwin-arm64' : 'darwin-x86_64';
  return arm ? 'linux-aarch64' : 'linux-x86_64';
}

/// The library built for this checkout, from the same variables the loader
/// reads, or null when none is built.
String? _builtLibrary() {
  final path = Platform.environment['PDF_OXIDE_LIB_PATH'];
  if (path != null && File(path).existsSync()) return path;
  final dir = Platform.environment['PDF_OXIDE_LIB_DIR'];
  if (dir != null && File('$dir/$_libName').existsSync()) {
    return '$dir/$_libName';
  }
  for (final d in ['$_repoDir/target/release', '$_repoDir/target/debug']) {
    if (File('$d/$_libName').existsSync()) return '$d/$_libName';
  }
  return null;
}

/// The parent environment minus everything that points the loader at a
/// library, so only the installer's result can be found.
Map<String, String> _cleanEnv(Map<String, String> extra) {
  final env = Map<String, String>.of(Platform.environment)
    ..remove('PDF_OXIDE_LIB_PATH')
    ..remove('PDF_OXIDE_LIB_DIR')
    ..remove('LD_LIBRARY_PATH')
    ..remove('DYLD_LIBRARY_PATH');
  return env..addAll(extra);
}

Future<ProcessResult> _run(
  String exe,
  List<String> args, {
  required String cwd,
  Map<String, String> env = const {},
}) => Process.run(
  exe,
  args,
  workingDirectory: cwd,
  environment: _cleanEnv(env),
  includeParentEnvironment: false,
);

String _out(ProcessResult r) => '${r.stdout}\n${r.stderr}';

class _Release {
  _Release(this.root) {
    Directory(dir).createSync(recursive: true);
  }
  final String root;
  String get baseUrl => Uri.directory(root).toString();
  String get dir => '$root/$_tag';
  String get archive => '$dir/libpdf_oxide-$_tag-$_platformKey.tar.gz';
  String get manifest => '$dir/native-manifest.json';

  Future<void> addArchive(String library) async {
    final stage = Directory('$root/stage')..createSync();
    File(library).copySync('${stage.path}/$_libName');
    final r = await Process.run('tar', [
      '-czf',
      archive,
      '-C',
      stage.path,
      _libName,
    ]);
    expect(r.exitCode, 0, reason: _out(r));
    stage.deleteSync(recursive: true);
  }

  Future<void> addManifest() async {
    final r = await Process.run('python3', [
      '$_repoDir/scripts/generate_native_manifest.py',
      '--version',
      _tag,
      '--dir',
      dir,
      '--platforms',
      _platformKey,
    ]);
    expect(r.exitCode, 0, reason: _out(r));
  }

  Map<String, dynamic> readManifest() =>
      jsonDecode(File(manifest).readAsStringSync()) as Map<String, dynamic>;

  void writeManifest(Map<String, dynamic> m) =>
      File(manifest).writeAsStringSync(jsonEncode(m));
}

/// Copy what a consumer of this package gets of it to [to].
void _copyPackage(String to) {
  Directory(to).createSync(recursive: true);
  File('$_packageDir/pubspec.yaml').copySync('$to/pubspec.yaml');
  for (final part in ['lib', 'bin']) {
    final files = Directory('$_packageDir/$part').listSync(recursive: true);
    for (final file in files.whereType<File>()) {
      final copy = '$to${file.path.substring(_packageDir.length)}';
      File(copy).parent.createSync(recursive: true);
      file.copySync(copy);
    }
  }
}

void main() {
  late Directory tmp;
  late _Release release;
  late String consumer;
  late String cacheDir;
  late String checkout;

  final builtLibrary = _builtLibrary();
  final skip = builtLibrary == null
      ? 'no built cdylib: set PDF_OXIDE_LIB_DIR or build target/release'
      : null;

  setUp(() async {
    tmp = Directory.systemTemp.createTempSync('pdf_oxide_dart_install_');
    release = _Release('${tmp.path}/release');
    cacheDir = '${tmp.path}/cache';
    consumer = '${tmp.path}/consumer';
    // The package in a checkout with nothing built in it: the loader looks in
    // the checkout the package is in, and this one may hold a build.
    checkout = '${tmp.path}/checkout';
    _copyPackage('$checkout/dart');
    Directory('$consumer/bin').createSync(recursive: true);
    File('$consumer/pubspec.yaml').writeAsStringSync('''
name: consumer
publish_to: none
environment:
  sdk: ^3.8.0
dependencies:
  pdf_oxide:
    path: $checkout/dart
''');
    File('$consumer/bin/use.dart').writeAsStringSync('''
import 'package:pdf_oxide/pdf_oxide.dart';

void main() {
  final pdf = Pdf.fromText('consumer');
  print('loaded \${pdf.toBytes().length}');
  pdf.close();
}
''');
    final r = await _run(Platform.resolvedExecutable, [
      'pub',
      'get',
      '--offline',
    ], cwd: consumer);
    expect(r.exitCode, 0, reason: _out(r));
  });

  tearDown(() => tmp.deleteSync(recursive: true));

  Future<ProcessResult> install() => _run(
    Platform.resolvedExecutable,
    ['run', 'pdf_oxide:install'],
    cwd: consumer,
    env: {
      'PDF_OXIDE_NATIVE_BASE_URL': release.baseUrl,
      'PDF_OXIDE_CACHE_DIR': cacheDir,
    },
  );

  Future<ProcessResult> use() => _run(
    Platform.resolvedExecutable,
    ['run', 'bin/use.dart'],
    cwd: consumer,
    env: {'PDF_OXIDE_CACHE_DIR': cacheDir},
  );

  String installedLibrary() =>
      '$cacheDir/${_tag.substring(1)}/$_platformKey/$_libName';

  test(
    'test_installer_fetches_verifies_and_the_loader_finds_the_library',
    () async {
      await release.addArchive(builtLibrary!);
      await release.addManifest();

      final r = await install();
      expect(r.exitCode, 0, reason: _out(r));
      expect(File(installedLibrary()).existsSync(), isTrue, reason: _out(r));

      final u = await use();
      expect(u.exitCode, 0, reason: _out(u));
      expect(u.stdout, contains('loaded'));
    },
    skip: skip,
  );

  test(
    'test_installer_fails_when_the_release_has_no_checksum_manifest',
    () async {
      await release.addArchive(builtLibrary!);

      final r = await install();
      expect(r.exitCode, isNot(0), reason: _out(r));
      expect(_out(r), contains('native-manifest.json'));
      expect(File(installedLibrary()).existsSync(), isFalse);
    },
    skip: skip,
  );

  test(
    'test_installer_refuses_an_archive_whose_checksum_does_not_match',
    () async {
      await release.addArchive(builtLibrary!);
      await release.addManifest();
      final m = release.readManifest();
      (m['platforms'] as Map<String, dynamic>)[_platformKey]['sha256'] =
          '0' * 64;
      release.writeManifest(m);

      final r = await install();
      expect(r.exitCode, isNot(0), reason: _out(r));
      expect(_out(r).toLowerCase(), contains('checksum mismatch'));
      expect(File(installedLibrary()).existsSync(), isFalse);
    },
    skip: skip,
  );

  test(
    'test_installer_refuses_a_manifest_published_for_another_version',
    () async {
      await release.addArchive(builtLibrary!);
      await release.addManifest();
      release.writeManifest(release.readManifest()..['version'] = 'v0.0.1');

      final r = await install();
      expect(r.exitCode, isNot(0), reason: _out(r));
      expect(_out(r), contains('v0.0.1'));
      expect(File(installedLibrary()).existsSync(), isFalse);
    },
    skip: skip,
  );

  test('test_a_library_in_the_current_directory_is_not_loaded', () async {
    // `use` runs in the consumer's directory.
    for (final dir in [consumer, tmp.path]) {
      File('$dir/target/release/$_libName')
        ..parent.createSync(recursive: true)
        ..writeAsStringSync('planted');
    }
    final u = await use();
    expect(u.exitCode, isNot(0), reason: _out(u));
    expect(_out(u), contains('dart run pdf_oxide:install'));
  });

  test(
    'test_the_library_built_in_the_checkout_of_the_package_is_loaded',
    () async {
      final built = File('$checkout/target/release/$_libName')
        ..parent.createSync(recursive: true);
      File(builtLibrary!).copySync(built.path);
      final u = await use();
      expect(u.exitCode, 0, reason: _out(u));
      expect(u.stdout, contains('loaded'));
    },
    skip: skip,
  );

  test('test_missing_library_error_names_the_install_command', () async {
    final u = await use();
    expect(u.exitCode, isNot(0), reason: _out(u));
    expect(_out(u), contains('dart run pdf_oxide:install'));
  });
}
