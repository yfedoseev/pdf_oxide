// A byte result is an ordinary Buffer: its memory can be transferred to a
// worker (a transfer list), which a buffer over native memory refuses.
//
// Run with:  node --test tests/byte-results-can-be-transferred.test.mjs
// Requires:  npm run build:native

import assert from 'node:assert';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';

const require = createRequire(import.meta.url);
const native = require('../build/Release/pdf_oxide.node');

function onePagePdf() {
  const objects = [
    '<</Type/Catalog/Pages 2 0 R>>',
    '<</Type/Pages/Kids[3 0 R]/Count 1>>',
    '<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]>>',
  ];
  let out = '%PDF-1.7\n';
  const offsets = [];
  objects.forEach((body, i) => {
    offsets.push(out.length);
    out += `${i + 1} 0 obj\n${body}\nendobj\n`;
  });
  const xref = out.length;
  out += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (const o of offsets) out += `${String(o).padStart(10, '0')} 00000 n \n`;
  out += `trailer<</Size ${objects.length + 1}/Root 1 0 R>>\nstartxref\n${xref}\n%%EOF`;
  const path = join(mkdtempSync(join(tmpdir(), 'pdfoxide-bytes-')), 'one.pdf');
  writeFileSync(path, out, 'latin1');
  return { path, length: out.length };
}

describe('byte results', () => {
  it("a document's bytes can be transferred", () => {
    const { path, length } = onePagePdf();
    const doc = native.openDocument(path);
    const bytes = native.documentGetSourceBytes(doc);
    assert.strictEqual(bytes.length, length);
    const moved = structuredClone(bytes.buffer, { transfer: [bytes.buffer] });
    assert.strictEqual(moved.byteLength >= length, true);
    assert.strictEqual(bytes.byteLength, 0);
    native.closeDocument(doc);
  });
});
