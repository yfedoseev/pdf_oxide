// The Node document surface has the capabilities the Rust and Python surfaces
// have: text-extraction options, layers, inks, spans, page labels and XMP.
// Surface only: the semantics are tested in Rust.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { PdfDocument } from '../lib/index.js';

/** One page: a run inside the layer `Draft`, a run in the ink `Varnish`. */
function layeredPdf() {
  const content =
    '/OC /Oc1 BDC BT /F1 12 Tf 72 700 Td (Hidden) Tj ET EMC ' +
    '/Cs1 cs 1 scn BT /F1 12 Tf 72 650 Td (Inked) Tj ET';
  const objects = [
    '<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R] /D << /Order [6 0 R] >> >> >>',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R ' +
      '/Resources << /Font << /F1 5 0 R >> /Properties << /Oc1 6 0 R >> ' +
      '/ColorSpace << /Cs1 [/Separation /Varnish /DeviceGray 7 0 R] >> >> >>',
    `<< /Length ${content.length} >>\nstream\n${content}\nendstream`,
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
    '<< /Type /OCG /Name (Draft) >>',
    '<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>',
  ];
  let out = '%PDF-1.7\n';
  const offsets = [];
  objects.forEach((o, i) => {
    offsets.push(out.length);
    out += `${i + 1} 0 obj\n${o}\nendobj\n`;
  });
  const xref = out.length;
  out += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (const off of offsets) out += `${String(off).padStart(10, '0')} 00000 n \n`;
  out += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
  return Buffer.from(out, 'latin1');
}

test('test_extract_text_takes_the_text_options', () => {
  const doc = PdfDocument.openFromBytes(layeredPdf());
  try {
    assert.equal(typeof doc.extractText(0, {}), 'string');
    assert.ok(!doc.extractText(0, { excludeLayers: ['Draft'] }).includes('Hidden'));
    assert.equal(
      typeof doc.extractText(0, { region: { x: 0, y: 0, width: 612, height: 792 } }),
      'string'
    );
    assert.equal(
      typeof doc.extractText(0, { extractTables: false, includeArtifacts: false }),
      'string'
    );
    assert.throws(() => doc.extractText(0, { excludeLayer: ['Draft'] }), TypeError);
  } finally {
    doc.close();
  }
});

test('test_layers_inks_spans_labels_and_xmp_answer_in_their_shapes', () => {
  const doc = PdfDocument.openFromBytes(layeredPdf());
  try {
    assert.deepEqual(doc.getLayers(), ['Draft']);
    assert.ok(Array.isArray(doc.getPageInks(0)));
    assert.ok(Array.isArray(doc.extractSpans(0)));
    assert.ok(Array.isArray(doc.getPageLabels()));
    assert.equal(typeof doc.getXmpMetadata(), 'object');
    assert.ok(doc.extractWords(0).every((w) => typeof w.text === 'string'));
  } finally {
    doc.close();
  }
});
