// The document and page reads, the conversion options, the content-stream
// text order and the declared font metrics are reachable from Node.js.
// Surface only: each method exists, answers in its shape on the shared
// synthetic fixture, and one value round-trips; semantics are tested in Rust.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { PdfDocument } from '../lib/index.js';

const fixture = fileURLToPath(new URL('../../tests/fixtures/read_surface.pdf', import.meta.url));
const shape = (v) => (v === null ? 'null' : Array.isArray(v) ? 'array' : typeof v);

function withDoc(body) {
  const doc = PdfDocument.open(fixture);
  try {
    body(doc);
  } finally {
    doc.close();
  }
}

test('test_every_document_and_page_read_answers_in_its_shape', () => {
  withDoc((doc) => {
    const documentReads = {
      getEffectiveMetadata: 'object',
      getFileIdentifier: 'array',
      getOptionalContent: 'null',
      getDocumentAdditionalActions: 'array',
      getSignatureFieldConstraints: 'array',
      getPdfExtensions: 'array',
      getCollectionItems: 'array',
      getAlternatePresentations: 'array',
      getRelatedFiles: 'array',
      getDocumentJavascript: 'array',
      getWebCapture: 'null',
    };
    for (const [name, want] of Object.entries(documentReads)) {
      assert.equal(shape(doc[name]()), want, name);
    }
    const pageReads = {
      getPageXmpMetadata: 'null',
      getPageThumbnail: 'null',
      getPageTransition: 'object',
      getPageUserUnit: 'number',
      getPageTabOrder: 'string',
      getPageDisplayDuration: 'number',
      getPageLastModified: 'object',
      getPageFontDescriptors: 'array',
      getPageViewports: 'array',
      getSeparationInfo: 'null',
      getPageBoxColorInfo: 'null',
      getPageAdditionalActions: 'array',
      getThreeD: 'array',
      getRichMedia: 'array',
    };
    for (const [name, want] of Object.entries(pageReads)) {
      assert.equal(shape(doc[name](0)), want, name);
    }
    assert.equal(doc.getNameTree('Dests')[0].name, 'Intro');
    assert.equal(doc.getStructureElementById('no-such-id'), null);
    assert.deepEqual(doc.getAssociatedFiles(), []);
    assert.equal(doc.getPieceInfo()[0].application, 'SyntheticApp');
    assert.deepEqual(doc.getPieceInfo(0), []);
    assert.throws(() => doc.getNameTree('NoSuchTree'));
  });
});

test('test_the_reads_round_trip_the_fixture_values', () => {
  withDoc((doc) => {
    assert.equal(doc.getEffectiveMetadata().title, 'Read surface');
    assert.equal(doc.getPageUserUnit(0), 2);
    assert.equal(doc.getPageTabOrder(0), 'Structure');
  });
});

test('test_the_conversions_take_options_and_refuse_an_unknown_one', () => {
  withDoc((doc) => {
    const off = { include_artifacts: false };
    assert.ok(doc.toPlainText(0).includes('Running header'));
    for (const out of [
      doc.toMarkdown(0, off),
      doc.toHtml(0, off),
      doc.toPlainText(0, off),
      doc.toMarkdownAll(off),
      doc.toHtmlAll(off),
      doc.toPlainTextAll(off),
    ]) {
      assert.ok(!out.includes('Running header') && out.includes('Ledger'), out);
    }
    assert.throws(() => doc.toHtml(0, { include_artefacts: false }));
    // A negative page is refused, not read as every page.
    assert.throws(() => doc.toMarkdown(-1, {}));
    assert.throws(() => doc.toHtml(-1, {}));
    assert.throws(() => doc.toPlainText(-1, {}));
  });
});

test('test_spans_and_chars_come_in_content_stream_order', () => {
  withDoc((doc) => {
    const spans = doc.getPageElements(0, 'content_stream');
    assert.deepEqual(
      spans.map((s) => s.text).filter((x) => ['tail', 'Title', 'Bo', 'dy'].includes(x)),
      ['tail', 'Title', 'Bo', 'dy']
    );
    const seq = spans.map((s) => s.sequence);
    assert.deepEqual(
      seq,
      [...seq].sort((a, b) => a - b)
    );
    const chars = doc.extractChars(0, 'content_stream').map((c) => c.sequence);
    assert.deepEqual(
      chars,
      [...chars].sort((a, b) => a - b)
    );
    assert.throws(() => doc.extractChars(0, 'column_aware'), RangeError);
    assert.throws(() => doc.getPageElements(0, 'sideways'), RangeError);
  });
});

test('test_chars_carry_their_metrics_and_the_declared_font_metrics', () => {
  withDoc((doc) => {
    const l = doc.extractChars(0).find((c) => c.character === 'L'.codePointAt(0));
    assert.ok(Math.abs(l.fontAscent - 0.8) < 1e-4, `${l.fontAscent}`);
    assert.ok(Math.abs(l.fontDescent + 0.2) < 1e-4, `${l.fontDescent}`);
    assert.ok(l.ascent > 0 && l.descent < 0 && l.renderedAdvance > 0);
    assert.equal(l.matrix.length, 6);
    assert.equal(l.color.length, 3);
    assert.ok(l.color.every((v) => v >= 0 && v <= 1));
    assert.ok(l.strokeColor === null || l.strokeColor.length === 3);
    assert.ok(Number.isInteger(l.renderMode) && l.renderMode >= 0 && l.renderMode <= 7);
  });
});

test('test_chars_are_read_without_to_unicode_when_asked', () => {
  const url = new URL('../../tests/fixtures/to_unicode_one_letter_off.pdf', import.meta.url);
  const doc = PdfDocument.open(fileURLToPath(url));
  try {
    const read = (...options) =>
      String.fromCodePoint(...doc.extractChars(0, ...options).map((c) => c.character));
    assert.equal(read(), 'tbu');
    assert.equal(read(undefined, false), 'sat');
    assert.equal(read('content_stream', false), 'sat');
    assert.equal(read('content_stream', true), 'tbu');
  } finally {
    doc.close();
  }
});
