// The list reads (words, characters, lines, tables) read a whole native list
// in one call. Every field each item carried before is there, with the values
// the page draws. Surface only: that each field is the value the per-field
// getter gives is tested on the C ABI, in Rust.
import 'dart:io';

import 'package:pdf_oxide/pdf_oxide.dart';
import 'package:test/test.dart';

/// One page: two lines of Helvetica text, the second rotated a quarter turn.
String _twoLinePdf() {
  const content =
      'BT /F1 12 Tf 20 150 Td (Alpha Beta) Tj ET '
      'BT /F1 9 Tf 0 1 -1 0 200 40 Tm (Gamma) Tj ET';
  final objects = [
    '<</Type/Catalog/Pages 2 0 R>>',
    '<</Type/Pages/Kids[3 0 R]/Count 1>>',
    '<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]'
        '/Resources<</Font<</F1 4 0 R>>>>/Contents 5 0 R>>',
    '<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>',
    '<</Length ${content.length}>>\nstream\n$content\nendstream',
  ];
  final out = StringBuffer('%PDF-1.7\n');
  final offsets = <int>[];
  for (var i = 0; i < objects.length; i++) {
    offsets.add(out.length);
    out.write('${i + 1} 0 obj\n${objects[i]}\nendobj\n');
  }
  final xref = out.length;
  out.write('xref\n0 ${objects.length + 1}\n0000000000 65535 f \n');
  for (final o in offsets) {
    out.write('${o.toString().padLeft(10, '0')} 00000 n \n');
  }
  out.write(
    'trailer<</Size ${objects.length + 1}/Root 1 0 R>>\n'
    'startxref\n$xref\n%%EOF',
  );
  final dir = Directory.systemTemp.createTempSync('pdfoxide-lists-');
  final file = File('${dir.path}/two-lines.pdf')
    ..writeAsStringSync(out.toString());
  return file.path;
}

late Directory _tempDir;

void main() {
  late PdfDocument doc;
  setUpAll(() {
    final path = _twoLinePdf();
    _tempDir = File(path).parent;
    doc = PdfDocument.open(path);
  });
  tearDownAll(() {
    doc.close();
    _tempDir.deleteSync(recursive: true);
  });

  test('words carry every field, in order', () {
    final words = doc.extractWords(0);
    expect(words.map((w) => w.text), ['Alpha', 'Beta', 'Gamma']);
    for (final w in words) {
      expect(w.fontName, 'Helvetica');
      expect(w.bbox.width, greaterThan(0));
      expect(w.bbox.height, greaterThan(0));
    }
    expect(words[0].fontSize, 12);
    expect(words[0].sequence, lessThan(words[2].sequence));
    expect(words[2].rotationDegrees, isNot(0));
    final inRect = doc.extractWordsInRect(0, 0, 0, 300, 200);
    expect(inRect.map((w) => w.text), words.map((w) => w.text));
  });

  test('characters carry every field and spell the words', () {
    final chars = doc.extractChars(0);
    final letters =
        chars
            .where((c) => !c.synthetic)
            .map((c) => String.fromCharCode(c.character))
            .where((l) => l.trim().isNotEmpty)
            .toList()
          ..sort();
    expect(letters, 'AlphaBetaGamma'.split('')..sort());
    for (final c in chars) {
      expect(c.fontName, 'Helvetica');
      expect(c.matrix, hasLength(6));
      expect(c.color, hasLength(3));
      expect(c.strokeColor == null || c.strokeColor!.length == 3, isTrue);
      expect(c.renderMode, inInclusiveRange(0, 7));
    }
    final a = chars.firstWhere((c) => c.character == 0x41);
    expect(a.fontSize, 12);
    expect(a.ascent, greaterThan(0));
    expect(a.renderedAdvance, greaterThan(0));
  });

  test('lines carry their text, box and word count', () {
    final lines = doc.extractTextLines(0);
    final first = lines.firstWhere((l) => l.text == 'Alpha Beta');
    expect(first.wordCount, 2);
    expect(first.bbox.width, greaterThan(0));
    expect(
      doc.extractLinesInRect(0, 0, 0, 300, 200).map((l) => l.text),
      lines.map((l) => l.text),
    );
  });

  test('a page without a table reads no tables', () {
    expect(doc.extractTables(0), isEmpty);
    expect(doc.extractTablesInRect(0, 0, 0, 300, 200), isEmpty);
  });
}
