// The C ABI reads the Node addon used to lack: the one-crossing JSON lists
// of a page's annotations, fonts, spans and search matches; a span's Unicode
// provenance; rendering with optional-content layers left out; PAdES signing
// through the options struct; the two process-wide parsing knobs; and a
// builder's named destinations. Surface only: the semantics are the core's.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  DocumentBuilder,
  PadesLevel,
  Pdf,
  PdfDocument,
  setMaxOpsPerStream,
  setPreserveUnmappedGlyphs,
  signPdfBytesPades,
} from '../lib/index.js';

const fixtures = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'tests', 'fixtures');
const PROVENANCES = [
  'to_unicode',
  'encoding',
  'predefined_cmap',
  'embedded_cmap',
  'actual_text',
  'fallback',
];

function sampleDoc() {
  const pdf = Pdf.fromMarkdown('# Alpha\n\nBravo charlie bravo.\n');
  try {
    return PdfDocument.openFromBuffer(pdf.saveToBytes());
  } finally {
    pdf.close?.();
  }
}

test('test_page_lists_read_as_one_json_document', () => {
  const doc = sampleDoc();
  try {
    const elements = JSON.parse(doc.getPageElementsJson(0));
    assert.ok(Array.isArray(elements) && elements.length > 0);
    assert.equal(typeof elements[0].pageX, 'number');
    assert.ok(PROVENANCES.includes(elements[0].provenance));
    const fonts = JSON.parse(doc.getEmbeddedFontsJson(0));
    assert.ok(Array.isArray(fonts) && fonts.length > 0);
    assert.equal(typeof fonts[0].name, 'string');
    assert.ok(Array.isArray(JSON.parse(doc.getPageAnnotationsJson(0))));
    const matches = doc.searchMatches('bravo', false);
    assert.equal(matches.length, 2);
    assert.equal(matches[0].pageIndex, 0);
    assert.equal(typeof matches[0].boundingBox.width, 'number');
  } finally {
    doc.close();
  }
});

test('test_a_page_element_carries_its_unicode_provenance', () => {
  const doc = sampleDoc();
  try {
    const [first] = doc.getPageElements(0);
    assert.ok(PROVENANCES.includes(first.provenance));
  } finally {
    doc.close();
  }
});

test('test_rendering_takes_the_layers_to_leave_out', () => {
  const doc = sampleDoc();
  try {
    const png = doc.renderPageWithOptions(0, { dpi: 36, excludeLayers: ['Hidden layer'] });
    assert.deepEqual([...png.subarray(0, 4)], [0x89, 0x50, 0x4e, 0x47]);
    assert.throws(() => doc.renderPageWithOptions(0, { excludeLayers: [1] }), TypeError);
  } finally {
    doc.close();
  }
});

test('test_pades_signing_returns_a_signed_document', () => {
  const bytes = Pdf.fromMarkdown('# Signed\n\nBody.\n').saveToBytes();
  const cert = { pkcs12: readFileSync(join(fixtures, 'test_signing.p12')), password: 'testpass' };
  const signed = signPdfBytesPades(bytes, cert, PadesLevel.B_B, { reason: 'Approval' });
  assert.ok(signed.subarray(0, bytes.length).equals(bytes));
  assert.ok(signed.includes('/ByteRange'));
  assert.ok(signed.includes('/ETSI.CAdES.detached'));
});

test('test_the_parsing_knobs_return_their_previous_value', () => {
  const before = setMaxOpsPerStream(5000);
  try {
    assert.equal(setMaxOpsPerStream(-1), 5000);
  } finally {
    setMaxOpsPerStream(before);
  }
  const was = setPreserveUnmappedGlyphs(true);
  try {
    assert.equal(setPreserveUnmappedGlyphs(was), true);
  } finally {
    setPreserveUnmappedGlyphs(was);
  }
});

test('test_a_named_link_needs_its_registered_destination', () => {
  const build = (register) => {
    const b = DocumentBuilder.create();
    b.a4Page().at(72, 720).text('Go to the start').linkNamed('start').done();
    if (register) b.namedDestination('start', 0);
    return b.build();
  };
  assert.ok(Buffer.from(build(true)).includes('/Dests'));
  assert.throws(() => build(false));
  assert.throws(() => DocumentBuilder.create().namedDestination('start', -1), RangeError);
});
