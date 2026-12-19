import 'dart:isolate';
import 'dart:typed_data';

import 'package:pdf_oxide/pdf_oxide.dart';
import 'package:test/test.dart';

Uint8List _samplePdf() =>
    Pdf.fromMarkdown('# Isolate\n\nText read in a worker isolate.\n').toBytes();

void main() {
  test(
    'a worker isolate opens its own document and returns plain data',
    () async {
      final bytes = _samplePdf();
      final text = await Isolate.run(() {
        final doc = PdfDocument.openFromBytes(bytes);
        try {
          return doc.extractText(0);
        } finally {
          doc.close();
        }
      });
      expect(text, contains('Text read in a worker isolate'));
    },
  );

  test(
    'several isolates read the same bytes at once, one document each',
    () async {
      final bytes = _samplePdf();
      final texts = await Future.wait(
        List.generate(4, (_) {
          return Isolate.run(() {
            final doc = PdfDocument.openFromBytes(bytes);
            try {
              return doc.extractText(0);
            } finally {
              doc.close();
            }
          });
        }),
      );
      expect(texts.toSet().length, 1);
      expect(texts.first, contains('worker isolate'));
    },
  );
}
