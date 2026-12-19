// Rendering names the layers to leave out `excludeLayers`, as the text options
// do; an option it does not know (a misspelt key) throws instead of rendering
// every layer, and so does a layer list that is not an array of strings. The
// process-wide knobs refuse a value of the wrong type.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Pdf, PdfDocument, setMaxOpsPerStream, setPreserveUnmappedGlyphs } from '../lib/index.js';

function sampleDoc() {
  return PdfDocument.openFromBuffer(Pdf.fromMarkdown('# Alpha\n\nBravo.\n').saveToBytes());
}

test('test_rendering_takes_exclude_layers_and_refuses_unknown_options', () => {
  const doc = sampleDoc();
  try {
    const png = doc.renderPageWithOptions(0, { dpi: 36, excludeLayers: ['Hidden layer'] });
    assert.deepEqual([...png.subarray(0, 4)], [0x89, 0x50, 0x4e, 0x47]);
    assert.throws(
      () => doc.renderPageWithOptions(0, { excludedLayers: ['Hidden layer'] }),
      TypeError
    );
    assert.throws(() => doc.renderPageWithOptions(0, { dpis: 72 }), TypeError);
    assert.throws(() => doc.renderPageWithOptions(0, { excludeLayers: 'Hidden layer' }), TypeError);
    assert.throws(() => doc.renderPageWithOptions(0, { excludeLayers: [1] }), TypeError);
  } finally {
    doc.close();
  }
});

test('test_the_parsing_knobs_refuse_values_of_the_wrong_type', () => {
  assert.throws(() => setMaxOpsPerStream(1.5), TypeError);
  assert.throws(() => setMaxOpsPerStream('100'), TypeError);
  assert.throws(() => setMaxOpsPerStream(2 ** 64), TypeError);
  assert.throws(() => setPreserveUnmappedGlyphs(1), TypeError);
});
