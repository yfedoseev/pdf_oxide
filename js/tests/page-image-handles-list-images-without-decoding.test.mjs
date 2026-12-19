// The images a page paints are listed with their size and placement without
// decoding them. Surface only: the reading is tested in Rust.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { PdfDocument } from '../lib/index.js';

const FIXTURE = fileURLToPath(
  new URL('../../tests/fixtures/image_placements.pdf', import.meta.url)
);

test('test_page_image_handles_list_the_painted_images', () => {
  const doc = PdfDocument.open(FIXTURE);
  try {
    const got = doc.pageImageHandles(0);
    assert.equal(got.length, 3);
    const [first, turned, inline] = got;
    assert.equal(first.width, 16);
    assert.equal(first.height, 16);
    assert.equal(first.colorspace, 'DeviceGray');
    assert.equal(first.bitsPerComponent, 8);
    assert.deepEqual(first.matrix, [200, 0, 0, 100, 50, 60]);
    assert.deepEqual(first.bbox, { x: 50, y: 60, width: 200, height: 100 });
    assert.equal(turned.rotation, 90);
    assert.equal(first.isInline, false);
    assert.equal(inline.isInline, true);
    assert.throws(() => doc.pageImageHandles(9));
  } finally {
    doc.close();
  }
});
