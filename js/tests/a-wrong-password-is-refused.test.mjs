// openWithPassword refuses a password that opens the document with neither
// its user nor its owner password, with the typed InvalidPassword error,
// instead of returning a document that is still locked.
import assert from 'node:assert/strict';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { InvalidPassword } from '../lib/errors.js';
import { PdfDocument } from '../lib/index.js';

const locked = join(
  dirname(fileURLToPath(import.meta.url)),
  '..',
  '..',
  'tests',
  'fixtures',
  'password_locked.pdf'
);

test('test_a_wrong_password_raises_invalid_password', () => {
  assert.throws(
    () => PdfDocument.openWithPassword(locked, 'wrong'),
    (e) => e instanceof InvalidPassword && e.ffiCode === 1
  );
});

test('test_the_user_password_opens_the_document', () => {
  const doc = PdfDocument.openWithPassword(locked, 'user-secret');
  try {
    assert.ok(doc.extractText(0).includes('Behind a password'));
  } finally {
    doc.close();
  }
});
