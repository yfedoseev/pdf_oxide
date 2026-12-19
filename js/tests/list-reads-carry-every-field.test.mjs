// The list reads (words, characters, lines, tables) read a whole native list
// in one call. Every field each item carried before is there, in the same
// order, with the values the page draws. (That each field is the value the
// per-field getter gives is tested on the C ABI, in Rust.)
//
// Run with:  node --test tests/list-reads-carry-every-field.test.mjs
// Requires:  npm run build:native

import assert from 'node:assert';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';

const require = createRequire(import.meta.url);
const native = require('../build/Release/pdf_oxide.node');

// One page: two lines of Helvetica text, the second rotated a quarter turn.
function twoLinePdf() {
  const content =
    'BT /F1 12 Tf 20 150 Td (Alpha Beta) Tj ET BT /F1 9 Tf 0 1 -1 0 200 40 Tm (Gamma) Tj ET';
  const objects = [
    '<</Type/Catalog/Pages 2 0 R>>',
    '<</Type/Pages/Kids[3 0 R]/Count 1>>',
    '<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]/Resources<</Font<</F1 4 0 R>>>>/Contents 5 0 R>>',
    '<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>',
    `<</Length ${content.length}>>\nstream\n${content}\nendstream`,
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
  const path = join(mkdtempSync(join(tmpdir(), 'pdfoxide-lists-')), 'two-lines.pdf');
  writeFileSync(path, out, 'latin1');
  return path;
}

describe('list reads', () => {
  const doc = native.openDocument(twoLinePdf());

  it('words carry every field, in order', () => {
    const words = native.extractWords(doc, 0);
    assert.deepStrictEqual(
      words.map((w) => w.text),
      ['Alpha', 'Beta', 'Gamma']
    );
    for (const w of words) {
      assert.deepStrictEqual(Object.keys(w), [
        'text',
        'x',
        'y',
        'width',
        'height',
        'fontName',
        'fontSize',
        'isBold',
        'sequence',
        'rotationDegrees',
      ]);
      assert.strictEqual(w.fontName, 'Helvetica');
      assert.strictEqual(typeof w.isBold, 'boolean');
      assert.ok(w.width > 0 && w.height > 0);
    }
    assert.strictEqual(words[0].fontSize, 12);
    assert.notStrictEqual(words[2].rotationDegrees, 0);
  });

  it('characters carry every field and spell the words', () => {
    const chars = native.extractChars(doc, 0);
    const letters = chars.filter((c) => !c.synthetic).map((c) => String.fromCodePoint(c.character));
    // Top to bottom, so the rotated word's letters come in their own order:
    // compare the letters, not their sequence.
    assert.deepStrictEqual(letters.filter((l) => l.trim()).sort(), [...'AlphaBetaGamma'].sort());
    for (const c of chars) {
      assert.deepStrictEqual(Object.keys(c), [
        'character',
        'x',
        'y',
        'width',
        'height',
        'fontName',
        'fontSize',
        'synthetic',
        'ascent',
        'descent',
        'renderedAdvance',
        'sequence',
        'matrix',
        'fontAscent',
        'fontDescent',
        'color',
        'strokeColor',
        'renderMode',
      ]);
      assert.strictEqual(c.matrix.length, 6);
      assert.strictEqual(c.color.length, 3);
      assert.ok(c.strokeColor === null || c.strokeColor.length === 3);
      assert.ok(Number.isInteger(c.renderMode) && c.renderMode >= 0 && c.renderMode <= 7);
    }
  });

  it('lines carry their text, box and word count', () => {
    const lines = native.extractTextLines(doc, 0);
    const first = lines.find((l) => l.text === 'Alpha Beta');
    assert.ok(first, JSON.stringify(lines));
    assert.deepStrictEqual(Object.keys(first), ['text', 'x', 'y', 'width', 'height', 'wordCount']);
    assert.strictEqual(first.wordCount, 2);
  });

  it('region reads keep their own fields', () => {
    const words = native.extractWordsInRect(doc, 0, 0, 0, 300, 200);
    assert.ok(words.length >= 2);
    assert.deepStrictEqual(Object.keys(words[0]), [
      'text',
      'x',
      'y',
      'width',
      'height',
      'sequence',
      'rotationDegrees',
    ]);
    const lines = native.extractLinesInRect(doc, 0, 0, 0, 300, 200);
    assert.deepStrictEqual(Object.keys(lines[0]), ['text', 'x', 'y', 'width', 'height']);
  });

  it('a page with no table reads as no tables', () => {
    assert.deepStrictEqual(native.extractTables(doc, 0), []);
  });

  it('spans carry every field, in order', () => {
    const spans = native.getPageElements(doc, 0);
    assert.deepStrictEqual(
      spans.map((s) => s.text),
      ['Alpha Beta', 'Gamma']
    );
    for (const s of spans) {
      assert.deepStrictEqual(Object.keys(s), [
        'type',
        'text',
        'x',
        'y',
        'width',
        'height',
        'pageX',
        'pageY',
        'pageWidth',
        'pageHeight',
        'sequence',
        'provenance',
      ]);
      assert.strictEqual(s.type, 'text');
      assert.ok(s.width > 0 && s.height > 0);
      assert.ok(s.provenance === null || typeof s.provenance === 'string');
    }
    assert.ok(spans[0].sequence < spans[1].sequence);
  });
});

// One page with one filled text field and one read-only, required field.
function formPdf() {
  const objects = [
    '<</Type/Catalog/Pages 2 0 R/AcroForm<</Fields[5 0 R 6 0 R]>>>>',
    '<</Type/Pages/Kids[3 0 R]/Count 1>>',
    '<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Annots[5 0 R 6 0 R]>>',
    '<</Length 0>>stream\nendstream',
    '<</Type/Annot/Subtype/Widget/FT/Tx/T(city)/V(Paris)/Rect[10 10 100 30]/P 3 0 R>>',
    '<</Type/Annot/Subtype/Widget/FT/Tx/T(code)/V(75)/Ff 3/Rect[10 40 100 60]/P 3 0 R>>',
  ];
  let out = '%PDF-1.4\n';
  const offsets = [];
  objects.forEach((body, i) => {
    offsets.push(out.length);
    out += `${i + 1} 0 obj\n${body}\nendobj\n`;
  });
  const xref = out.length;
  out += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (const o of offsets) out += `${String(o).padStart(10, '0')} 00000 n \n`;
  out += `trailer<</Size ${objects.length + 1}/Root 1 0 R>>\nstartxref\n${xref}\n%%EOF`;
  const path = join(mkdtempSync(join(tmpdir(), 'pdfoxide-forms-')), 'form.pdf');
  writeFileSync(path, out, 'latin1');
  return path;
}

describe('form fields', () => {
  it('carry their name, type, value and flags', () => {
    const doc = native.openDocument(formPdf());
    const fields = native.getFormFields(doc);
    assert.deepStrictEqual(
      fields.map((f) => [f.name, f.value, f.readonly, f.required]),
      [
        ['city', 'Paris', false, false],
        ['code', '75', true, true],
      ]
    );
    for (const f of fields) {
      assert.deepStrictEqual(Object.keys(f), ['name', 'type', 'value', 'readonly', 'required']);
      assert.strictEqual(typeof f.type, 'string');
    }
  });
});
