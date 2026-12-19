// The signature manager loads PKCS#12 credentials from a path or from bytes
// and signs with them; PEM credentials load from their files the same way.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { DocumentBuilder, PdfDocument, SignatureManager } from '../lib/index.js';

const fixtures = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'tests', 'fixtures');
const p12Path = join(fixtures, 'test_signing.p12');
const certPath = join(fixtures, 'test_signing_cert.pem');
const keyPath = join(fixtures, 'test_signing_key.pem');

function unsignedPdf() {
  const builder = DocumentBuilder.create().title('To sign');
  builder.letterPage().font('Helvetica', 12).at(72, 720).text('A page to sign.').done();
  return builder.build();
}

function assertSigned(signed, unsigned) {
  assert.ok(Buffer.isBuffer(signed));
  // An incremental update: the unsigned file, then the signature.
  assert.ok(signed.subarray(0, unsigned.length).equals(unsigned));
  assert.ok(signed.includes('/ByteRange'));
  const doc = PdfDocument.openFromBuffer(signed);
  try {
    assert.equal(doc.pageCount(), 1);
  } finally {
    doc.close();
  }
}

test('test_the_pkcs12_methods_exist', () => {
  const manager = new SignatureManager({});
  assert.equal(typeof manager.loadCredentialsPkcs12, 'function');
  assert.equal(typeof manager.signWithPkcs12, 'function');
  assert.equal(typeof manager.signWithCredentials, 'function');
  assert.equal(typeof manager.freeCredentials, 'function');
});

test('test_pkcs12_credentials_load_from_a_path_and_from_bytes', async () => {
  const manager = new SignatureManager({});
  for (const source of [p12Path, readFileSync(p12Path)]) {
    const credentials = await manager.loadCredentialsPkcs12(source, 'testpass');
    try {
      assert.equal(credentials.sourceType, 'pkcs12');
      assert.ok(credentials._handle);
    } finally {
      manager.freeCredentials(credentials);
    }
  }
});

test('test_signing_with_a_pkcs12_file_round_trips', async () => {
  const manager = new SignatureManager({});
  const pdf = unsignedPdf();
  const signed = await manager.signWithPkcs12(pdf, p12Path, 'testpass', {
    reason: 'Approved',
    location: 'Office',
  });
  assertSigned(signed, pdf);
  // The signature dictionary carries the reason and location, as hex strings.
  const hex = (text) => Buffer.from(text).toString('hex').toUpperCase();
  assert.ok(signed.includes(`/Reason <${hex('Approved')}>`));
  assert.ok(signed.includes(`/Location <${hex('Office')}>`));
});

test('test_signing_with_loaded_credentials_round_trips', async () => {
  const manager = new SignatureManager({});
  const pdf = unsignedPdf();
  const credentials = await manager.loadCredentialsPkcs12(readFileSync(p12Path), 'testpass');
  try {
    assertSigned(await manager.signWithCredentials(pdf, credentials), pdf);
  } finally {
    manager.freeCredentials(credentials);
  }
});

test('test_signing_with_pem_files_round_trips', async () => {
  const manager = new SignatureManager({});
  const pdf = unsignedPdf();
  assertSigned(await manager.signWithPem(pdf, certPath, keyPath), pdf);
});

test('test_a_wrong_pkcs12_password_is_refused', async () => {
  const manager = new SignatureManager({});
  await assert.rejects(manager.loadCredentialsPkcs12(p12Path, 'not the password'));
});

test('test_a_signing_option_the_signer_cannot_honour_is_refused', async () => {
  const manager = new SignatureManager({});
  const pdf = unsignedPdf();
  await assert.rejects(manager.signWithPkcs12(pdf, p12Path, 'testpass', { contact: 'someone' }));
  await assert.rejects(manager.signWithPkcs12(pdf, p12Path, 'testpass', { algorithm: 3 }));
  await assert.rejects(manager.signWithPkcs12(pdf, p12Path, 'testpass', { subfilter: 2 }));
});
