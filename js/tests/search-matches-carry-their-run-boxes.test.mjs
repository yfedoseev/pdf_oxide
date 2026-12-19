// A search match carries the box of each text run it touches and whether
// those boxes were measured, and the typed InvalidPassword error is exported
// from the package. Surface only: the measuring is tested in Rust.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { InvalidPassword as FromErrors } from '../lib/errors.js';
import { InvalidPassword, Pdf, PdfDocument, PdfException } from '../lib/index.js';

test('test_a_match_across_two_lines_has_a_box_on_each_line', () => {
  const bytes = Pdf.fromText('One Two\nThree Four').saveToBytes();
  const doc = PdfDocument.openFromBuffer(bytes);
  try {
    const hits = doc.searchMatches('Two Three', true);
    assert.equal(hits.length, 1);
    const [m] = hits;
    assert.equal(m.spanBoxes.length, 2);
    for (const b of m.spanBoxes) {
      assert.ok(b.width > 0);
      assert.ok(b.x >= m.boundingBox.x - 0.01);
      assert.ok(b.x + b.width <= m.boundingBox.x + m.boundingBox.width + 0.01);
    }
    assert.equal(m.bboxFromGlyphs, true);
  } finally {
    doc.close();
  }
});

test('test_invalid_password_is_exported_from_the_package', () => {
  assert.equal(typeof InvalidPassword, 'function');
  assert.equal(InvalidPassword, FromErrors);
  assert.ok(new InvalidPassword('x') instanceof PdfException);
});
