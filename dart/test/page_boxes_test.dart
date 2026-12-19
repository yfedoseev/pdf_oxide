// An open document reads each page's boundary boxes without an editor.
import 'package:pdf_oxide/pdf_oxide.dart';
import 'package:test/test.dart';

void main() {
  late PdfDocument doc;
  setUp(
    () => doc = PdfDocument.openFromBytes(
      Pdf.fromMarkdown('# Boxes\n\nBody.\n').toBytes(),
    ),
  );
  tearDown(() => doc.close());

  test('every box is a rectangle, and the defaults are the media box', () {
    final media = doc.mediaBox(0);
    expect(media.width, greaterThan(0));
    expect(media.height, greaterThan(0));
    for (final box in [
      doc.cropBox(0),
      doc.artBox(0),
      doc.bleedBox(0),
      doc.trimBox(0),
    ]) {
      expect(
        [box.x, box.y, box.width, box.height],
        [media.x, media.y, media.width, media.height],
      );
    }
  });

  test('a page the document lacks throws PdfOxideError', () {
    expect(() => doc.mediaBox(99), throwsA(isA<PdfOxideError>()));
    expect(() => doc.trimBox(-1), throwsA(isA<PdfOxideError>()));
  });
}
