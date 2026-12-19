// A search match carries the box of each text run it touches and whether
// those boxes were measured; a PDF/X result lists its warnings and the rules
// it did not check. Surface only: the measuring is tested in Rust.
import 'package:pdf_oxide/pdf_oxide.dart';
import 'package:test/test.dart';

void main() {
  late PdfDocument doc;
  setUp(
    () => doc = PdfDocument.openFromBytes(
      Pdf.fromText('One Two\nThree Four').toBytes(),
    ),
  );
  tearDown(() => doc.close());

  test('a match across two lines has a box on each line', () {
    final hits = doc.searchAll('Two Three', true);
    expect(hits, hasLength(1));
    final m = hits.single;
    expect(m.spanBoxes, hasLength(2));
    for (final b in m.spanBoxes) {
      expect(b.width, greaterThan(0));
      expect(b.x, greaterThanOrEqualTo(m.bbox.x - 0.01));
      expect(b.x + b.width, lessThanOrEqualTo(m.bbox.x + m.bbox.width + 0.01));
    }
    expect(m.bboxFromGlyphs, isTrue);
  });

  test('a PDF/X result lists its warnings and unchecked rules', () {
    final x = doc.validatePdfX(2);
    try {
      expect(x.warnings(), isA<List<String>>());
      final rules = x.uncheckedRules();
      expect(rules, isNotEmpty);
      expect(rules.every((r) => r.isNotEmpty), isTrue);
    } finally {
      x.close();
    }
  });
}
