// A value the document does not have is read as null, not as an error: the
// C ABI returns null with code 0 for an absent string, and a link annotation
// has no /Contents and no /T.
import 'package:pdf_oxide/pdf_oxide.dart';
import 'package:test/test.dart';

void main() {
  test('a link without contents or author reads as null', () {
    final b = DocumentBuilder.create();
    final pg = b.a4Page();
    pg
        .font('Helvetica', 12)
        .at(72, 720)
        .text('A link')
        .linkUrl('https://example.com/');
    pg.done();
    final doc = PdfDocument.openFromBytes(b.build());

    final annotations = doc.pageAnnotations(0);
    expect(annotations, hasLength(1));
    expect(annotations.first.content, isNull);
    expect(annotations.first.author, isNull);

    final details = doc.pageAnnotationDetails(0);
    expect(details, hasLength(1));
    expect(details.first.content, isNull);
    expect(details.first.iconName, isNull);
  });
}
