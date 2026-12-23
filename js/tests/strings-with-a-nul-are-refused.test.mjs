// The core reads a string argument up to its first NUL. One with a NUL inside
// is refused with a TypeError: passed on, a password would be cut short (to
// nothing, when it starts with the NUL) and a path would name another file.
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { DocumentBuilder } from '../lib/builders/document-builder.js';
import { DocumentEditor } from '../lib/document-editor.js';
import { PdfDocument } from '../lib/index.js';

const NUL = '\u0000';
const refused = { name: 'TypeError', message: /NUL/ };

function builder(text = 'private text') {
  const b = DocumentBuilder.create();
  b.letterPage().at(72, 700).text(text).done();
  return b;
}

test('test_an_encryption_password_with_a_nul_is_refused', () => {
  assert.throws(() => builder().toBytesEncrypted(`${NUL}secret`, 'owner'), refused);
  assert.throws(() => builder().toBytesEncrypted('user', `ow${NUL}ner`), refused);
});

test('test_a_path_with_a_nul_is_refused_and_writes_nothing', () => {
  const dir = mkdtempSync(join(tmpdir(), 'nul-'));
  try {
    const path = `${join(dir, 'report.pdf')}${NUL}.txt`;
    assert.throws(() => builder().save(path), refused);
    const editor = DocumentEditor.openFromBytes(builder().build());
    try {
      assert.throws(() => editor.save(path), refused);
      assert.throws(() => editor.saveEncrypted(path, 'user', 'owner'), refused);
    } finally {
      editor.close();
    }
    assert.throws(() => PdfDocument.open(path), refused);
    assert.equal(existsSync(join(dir, 'report.pdf')), false);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('test_text_without_a_nul_and_bytes_with_one_still_work', () => {
  const bytes = Buffer.concat([builder('caf\u00e9').build(), Buffer.from(`\n%${NUL}\n`)]);
  const doc = PdfDocument.openFromBuffer(bytes);
  try {
    assert.ok(doc.extractText(0).includes('caf\u00e9'));
  } finally {
    doc.close();
  }
});
