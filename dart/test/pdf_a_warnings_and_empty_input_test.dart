// PDF/A warnings are read through their own accessor, and empty input reaches
// the library as empty input on every byte-taking entry point.
import 'dart:typed_data';

import 'package:pdf_oxide/pdf_oxide.dart';
import 'package:test/test.dart';

Uint8List _pdf() => Pdf.fromMarkdown('# Heading\n\nBody text.\n').toBytes();

void main() {
  test('test_pdf_a_warnings_are_read_one_message_per_counted_warning', () {
    final doc = PdfDocument.openFromBytes(_pdf());
    addTearDown(doc.close);
    final r = doc.validatePdfA(0);
    addTearDown(r.close);
    final warnings = r.warnings();
    expect(warnings, hasLength(r.warningCount()));
    for (final w in warnings) {
      expect(w, isNotEmpty);
      expect(r.errors(), isNot(contains(w)));
    }
  });

  test('test_empty_bytes_are_an_error_not_a_crash', () {
    expect(
      () => DocumentEditor.openFromBytes(Uint8List(0)),
      throwsA(isA<PdfOxideError>()),
    );
    expect(
      () => EmbeddedFont.fromBytes(Uint8List(0)),
      throwsA(isA<PdfOxideError>()),
    );
  });
}
