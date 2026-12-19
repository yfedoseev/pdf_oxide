// The images a page paints are listed with their size and placement without
// decoding them. Surface only: the reading is tested in Rust.
import 'package:pdf_oxide/pdf_oxide.dart';
import 'package:test/test.dart';

void main() {
  test('page image handles list the painted images', () {
    final doc = PdfDocument.open('../tests/fixtures/image_placements.pdf');
    try {
      final got = doc.pageImageHandles(0);
      expect(got, hasLength(3));
      final first = got.first;
      expect(first.width, 16);
      expect(first.height, 16);
      expect(first.colorspace, 'DeviceGray');
      expect(first.bitsPerComponent, 8);
      expect(first.matrix, [200, 0, 0, 100, 50, 60]);
      expect(
        [first.bbox.x, first.bbox.y, first.bbox.width, first.bbox.height],
        [50, 60, 200, 100],
      );
      expect(got[1].rotation, 90);
      expect(first.isInline, isFalse);
      expect(got[2].isInline, isTrue);
      expect(() => doc.pageImageHandles(9), throwsA(isA<PdfOxideError>()));
    } finally {
      doc.close();
    }
  });
}
