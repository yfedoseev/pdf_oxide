// openWithPassword refuses a password that opens the document with neither
// its user nor its owner password: PdfOxideError with code 1, never a
// document that is still locked.
import 'package:pdf_oxide/pdf_oxide.dart';
import 'package:test/test.dart';

void main() {
  const locked = '../tests/fixtures/password_locked.pdf';

  test('a wrong password throws PdfOxideError with code 1', () {
    expect(
      () => PdfDocument.openWithPassword(locked, 'wrong'),
      throwsA(isA<PdfOxideError>().having((e) => e.code, 'code', 1)),
    );
  });

  test('the user password opens the document', () {
    final doc = PdfDocument.openWithPassword(locked, 'user-secret');
    addTearDown(doc.close);
    expect(doc.extractText(0), contains('Behind a password'));
  });
}
