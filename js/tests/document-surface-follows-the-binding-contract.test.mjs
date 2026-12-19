// The Node document surface answers the binding contract's stems in the
// contract's shapes: openFromBytes, version as {major, minor}, the
// structured-JSON stem, and a native failure that names its C ABI code and
// the operation. Surface only: the semantics are tested in Rust.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Pdf, PdfDocument, PdfException } from '../lib/index.js';

test('test_open_from_bytes_is_the_bytes_entry_point', () => {
  const doc = PdfDocument.openFromBytes(Pdf.fromText('contract').saveToBytes());
  try {
    assert.equal(doc.pageCount(), 1);
    assert.deepEqual(doc.version(), doc.getVersion());
    assert.equal(typeof doc.version().major, 'number');
  } finally {
    doc.close();
  }
});

test('test_a_native_failure_carries_the_c_abi_code_and_the_operation', () => {
  assert.throws(
    () => PdfDocument.openFromBytes(Buffer.from('not a pdf')),
    (e) => e instanceof PdfException && e.ffiCode === 3 && e.op === 'openFromBuffer'
  );
});

test('test_extract_structured_json_is_the_structured_stem', () => {
  const doc = PdfDocument.openFromBytes(Pdf.fromText('contract').saveToBytes());
  try {
    assert.equal(typeof JSON.parse(doc.extractStructuredJson(0)), 'object');
  } finally {
    doc.close();
  }
});
