// Page indexes are 0-based and must be in range; negative indexes are not a
// shortcut for counting from the end. isEncrypted reports the document's state.
import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Pdf, PdfDocument } from '../lib/index.js';

const file = join(mkdtempSync(join(tmpdir(), 'page-index-')), 'doc.pdf');
Pdf.fromText('one page').save(file);

test('test_page_rejects_negative_and_out_of_range_indexes', () => {
  const doc = PdfDocument.open(file);
  try {
    assert.equal(doc.page(0).index, 0);
    assert.throws(() => doc.page(-1), RangeError);
    assert.throws(() => doc.page(1), RangeError);
    assert.throws(() => doc.page(0.5), RangeError);
  } finally {
    doc.close();
  }
});

test('test_plain_document_is_not_encrypted', () => {
  const doc = PdfDocument.open(file);
  try {
    assert.equal(doc.isEncrypted(), false);
  } finally {
    doc.close();
  }
});

test('test_page_boxes_and_authenticate_reach_the_native_module', () => {
  const doc = PdfDocument.open(file);
  try {
    const media = doc.getMediaBox(0);
    assert.ok(media.width > 0 && media.height > 0, JSON.stringify(media));
    for (const name of ['getCropBox', 'getArtBox', 'getBleedBox', 'getTrimBox']) {
      const box = doc[name](0);
      assert.ok(box.width > 0 && box.height > 0, `${name}: ${JSON.stringify(box)}`);
    }
    assert.equal(typeof doc.authenticate('anything'), 'boolean');
  } finally {
    doc.close();
  }
});
