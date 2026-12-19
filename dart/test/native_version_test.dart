// The loader refuses a native library whose version is not this package's:
// a development build exported in PDF_OXIDE_LIB_PATH or PDF_OXIDE_LIB_DIR, or
// a stale system copy, does not match the functions the package binds.
import 'package:pdf_oxide/src/native_install.dart';
import 'package:test/test.dart';

void main() {
  test('a library of another version is refused, naming both and the path', () {
    final msg = nativeVersionMismatch('0.3.70', '/opt/dev/libpdf_oxide.so');
    expect(msg, isNotNull);
    expect(msg, contains('0.3.70'));
    expect(msg, contains(packageVersion));
    expect(msg, contains('/opt/dev/libpdf_oxide.so'));
  });

  test('a library of this version is accepted', () {
    expect(nativeVersionMismatch(packageVersion, '/x.so'), isNull);
  });
}
