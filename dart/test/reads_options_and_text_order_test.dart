// The document and page reads, the conversion options, the content-stream
// text order and the declared font metrics are reachable from Dart. Surface
// only: each method exists, answers in its shape on the shared synthetic
// fixture, and one value round-trips; semantics are tested in Rust.
import 'package:pdf_oxide/pdf_oxide.dart';
import 'package:test/test.dart';

const _fixture = '../tests/fixtures/read_surface.pdf';

String _shape(dynamic v) => v == null
    ? 'null'
    : v is Map
    ? 'object'
    : v is List
    ? 'array'
    : v is num
    ? 'number'
    : v is String
    ? 'string'
    : 'other';

void main() {
  test('every document and page read answers in its shape', () {
    final doc = PdfDocument.open(_fixture);
    addTearDown(doc.close);
    final documentReads = <String, dynamic Function()>{
      'object:getEffectiveMetadata': doc.getEffectiveMetadata,
      'array:getFileIdentifier': doc.getFileIdentifier,
      'null:getOptionalContent': doc.getOptionalContent,
      'array:getDocumentAdditionalActions': doc.getDocumentAdditionalActions,
      'array:getSignatureFieldConstraints': doc.getSignatureFieldConstraints,
      'array:getPdfExtensions': doc.getPdfExtensions,
      'array:getCollectionItems': doc.getCollectionItems,
      'array:getAlternatePresentations': doc.getAlternatePresentations,
      'array:getRelatedFiles': doc.getRelatedFiles,
      'array:getDocumentJavascript': doc.getDocumentJavascript,
      'null:getWebCapture': doc.getWebCapture,
      'array:getAssociatedFiles': () => doc.getAssociatedFiles(),
      'array:getPieceInfo': () => doc.getPieceInfo(),
    };
    documentReads.forEach(
      (key, read) => expect(_shape(read()), key.split(':').first, reason: key),
    );
    final pageReads = <String, dynamic Function(int)>{
      'null:getPageXmpMetadata': doc.getPageXmpMetadata,
      'null:getPageThumbnail': doc.getPageThumbnail,
      'object:getPageTransition': doc.getPageTransition,
      'number:getPageUserUnit': doc.getPageUserUnit,
      'string:getPageTabOrder': doc.getPageTabOrder,
      'number:getPageDisplayDuration': doc.getPageDisplayDuration,
      'object:getPageLastModified': doc.getPageLastModified,
      'array:getPageFontDescriptors': doc.getPageFontDescriptors,
      'array:getPageViewports': doc.getPageViewports,
      'null:getSeparationInfo': doc.getSeparationInfo,
      'null:getPageBoxColorInfo': doc.getPageBoxColorInfo,
      'array:getPageAdditionalActions': doc.getPageAdditionalActions,
      'array:getThreeD': doc.getThreeD,
      'array:getRichMedia': doc.getRichMedia,
      'array:getAssociatedFiles': doc.getAssociatedFiles,
      'array:getPieceInfo': doc.getPieceInfo,
    };
    pageReads.forEach(
      (key, read) => expect(_shape(read(0)), key.split(':').first, reason: key),
    );
    expect(doc.getNameTree('Dests')[0]['name'], 'Intro');
    expect(doc.getStructureElementById('no-such-id'), isNull);
    expect(doc.getPieceInfo()[0]['application'], 'SyntheticApp');
    expect(() => doc.getNameTree('NoSuchTree'), throwsA(isA<PdfOxideError>()));
  });

  test('the reads round-trip the fixture values', () {
    final doc = PdfDocument.open(_fixture);
    addTearDown(doc.close);
    expect(doc.getEffectiveMetadata()['title'], 'Read surface');
    expect(doc.getPageUserUnit(0), 2.0);
    expect(doc.getPageTabOrder(0), 'Structure');
  });

  test('the conversions take options and refuse an unknown one', () {
    final doc = PdfDocument.open(_fixture);
    addTearDown(doc.close);
    const off = {'include_artifacts': false};
    expect(doc.toPlainTextWithOptions(0, {}), contains('Running header'));
    for (final out in [
      doc.toMarkdownWithOptions(0, off),
      doc.toHtmlWithOptions(0, off),
      doc.toPlainTextWithOptions(0, off),
      doc.toMarkdownAllWithOptions(off),
      doc.toHtmlAllWithOptions(off),
      doc.toPlainTextAllWithOptions(off),
    ]) {
      expect(out, isNot(contains('Running header')));
      expect(out, contains('Ledger'));
    }
    expect(
      () => doc.toHtmlWithOptions(0, {'include_artefacts': false}),
      throwsA(isA<PdfOxideError>()),
    );
  });

  test('spans and chars come in content-stream order with their metrics', () {
    final doc = PdfDocument.open(_fixture);
    addTearDown(doc.close);
    final list = doc.pageElements(0, readingOrder: ReadingOrder.contentStream);
    addTearDown(list.close);
    final texts = [for (var i = 0; i < list.count; i++) list[i].text];
    expect(texts.where((t) => ['tail', 'Title', 'Bo', 'dy'].contains(t)), [
      'tail',
      'Title',
      'Bo',
      'dy',
    ]);
    final seq = [for (var i = 0; i < list.count; i++) list.sequenceAt(i)];
    expect(seq, [...seq]..sort());
    final chars = doc
        .extractChars(0, readingOrder: ReadingOrder.contentStream)
        .map((c) => c.sequence)
        .toList();
    expect(chars, [...chars]..sort());
    expect(
      () => doc.extractChars(0, readingOrder: ReadingOrder.columnAware),
      throwsArgumentError,
    );
    final l = doc.extractChars(0).firstWhere((c) => c.character == 0x4c);
    expect(l.fontAscent, closeTo(0.8, 1e-4));
    expect(l.fontDescent, closeTo(-0.2, 1e-4));
    expect(l.renderedAdvance, greaterThan(0));
    expect(l.matrix, hasLength(6));
    expect(l.color, hasLength(3));
    expect(l.color.every((v) => v >= 0 && v <= 1), isTrue);
    expect(l.strokeColor == null || l.strokeColor!.length == 3, isTrue);
    expect(l.renderMode, inInclusiveRange(0, 7));
    expect(l.isVisible, l.renderMode != 3 && l.renderMode != 7);
  });

  test('the characters are read without /ToUnicode when asked', () {
    final doc = PdfDocument.open(
      '../tests/fixtures/to_unicode_one_letter_off.pdf',
    );
    addTearDown(doc.close);
    String read({required bool useToUnicode}) => String.fromCharCodes(
      doc.extractChars(0, useToUnicode: useToUnicode).map((c) => c.character),
    );
    expect(read(useToUnicode: true), 'tbu');
    expect(read(useToUnicode: false), 'sat');
  });
}
