// A document prepared for signing is signed into its own empty signature
// field by name; a field the document does not have throws.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { PdfDocument, signPdfBytesIntoField } from '../lib/index.js';

const fixtures = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'tests', 'fixtures');
const pdf = readFileSync(join(fixtures, 'empty_signature_field.pdf'));
const cert = { pkcs12: readFileSync(join(fixtures, 'test_signing.p12')), password: 'testpass' };

test('test_signing_into_the_named_field_round_trips', () => {
  assert.equal(typeof signPdfBytesIntoField, 'function');
  const signed = signPdfBytesIntoField(pdf, cert, 'Approval', { reason: 'Approved' });
  assert.ok(Buffer.isBuffer(signed));
  // An incremental update: the prepared file, then the signature.
  assert.ok(signed.subarray(0, pdf.length).equals(pdf));
  assert.ok(signed.includes('/ByteRange'));
  const doc = PdfDocument.openFromBuffer(signed);
  try {
    assert.equal(doc.pageCount(), 1);
  } finally {
    doc.close();
  }
});

test('test_a_field_the_document_does_not_have_throws', () => {
  assert.throws(() => signPdfBytesIntoField(pdf, cert, 'Missing'));
});
