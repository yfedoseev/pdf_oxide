// A signed PDF comes back as an ordinary Buffer V8 owns: its memory can be
// transferred to a worker (a transfer list), which a buffer over native
// memory refuses (and which a V8 memory cage does not allow at all). The
// input may be any typed array, read in place; a value of another kind is
// refused with a TypeError.
//
// Run with:  node --test tests/signed-bytes-can-be-transferred.test.mjs
// Requires:  npm run build:native (with signatures)

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { PadesLevel, Pdf, signPdfBytesIntoField, signPdfBytesPades } from '../lib/index.js';

const fixtures = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'tests', 'fixtures');
const cert = { pkcs12: readFileSync(join(fixtures, 'test_signing.p12')), password: 'testpass' };
const native = createRequire(import.meta.url)('../build/Release/pdf_oxide.node');

function transfers(bytes) {
  const length = bytes.byteLength;
  assert.ok(length > 0);
  const moved = structuredClone(bytes.buffer, { transfer: [bytes.buffer] });
  assert.ok(moved.byteLength >= length);
  assert.equal(bytes.byteLength, 0, 'the signed bytes stayed behind: an external buffer');
}

test('the native signing calls answer bytes that can be transferred', () => {
  // Called directly: the TypeScript wrapper used to copy the result, which
  // hid that the native call answered an external buffer.
  const pdf = Pdf.fromText('Signed').saveToBytes();
  const handle = native.certificateLoadFromBytes(cert.pkcs12, cert.password);
  try {
    transfers(native.signPdfBytes(pdf, handle, null, null));
    transfers(native.signPdfBytesPades(pdf, handle, PadesLevel.B_B, null, null, null, undefined));
  } finally {
    native.certificateFree?.(handle);
  }
});

test('a PAdES signature can be transferred', () => {
  const pdf = Pdf.fromText('Signed').saveToBytes();
  transfers(signPdfBytesPades(pdf, cert, PadesLevel.B_B, { reason: 'Approval' }));
});

test('a signature into an existing field can be transferred', () => {
  const pdf = readFileSync(join(fixtures, 'empty_signature_field.pdf'));
  transfers(signPdfBytesIntoField(pdf, cert, 'Approval', { reason: 'Approved' }));
});

test('the input may be a typed array other than a Buffer', () => {
  const pdf = new Uint8Array(Pdf.fromText('Signed').saveToBytes());
  transfers(signPdfBytesPades(pdf, cert, PadesLevel.B_B));
});

test('an input that is not a typed array is refused', () => {
  const handle = native.certificateLoadFromBytes(cert.pkcs12, cert.password);
  try {
    assert.throws(() => native.signPdfBytes(new ArrayBuffer(8), handle, null, null), TypeError);
  } finally {
    native.certificateFree?.(handle);
  }
});
