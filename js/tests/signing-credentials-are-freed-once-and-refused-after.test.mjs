// Signing credentials are a native handle: freeing it twice, or through a
// copy of the credentials object, frees it once; signing with freed
// credentials is refused; a wrong password and an unknown option are typed
// errors.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { InvalidPassword } from '../lib/errors.js';
import {
  DocumentBuilder,
  SignatureException,
  SignatureManager,
  ValidationException,
} from '../lib/index.js';

const fixtures = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'tests', 'fixtures');
const p12 = readFileSync(join(fixtures, 'test_signing.p12'));
const certPath = join(fixtures, 'test_signing_cert.pem');
const keyPath = join(fixtures, 'test_signing_key.pem');

function unsignedPdf() {
  const builder = DocumentBuilder.create().title('To sign');
  builder.letterPage().font('Helvetica', 12).at(72, 720).text('A page to sign.').done();
  return builder.build();
}

test('test_freeing_credentials_twice_frees_them_once', async () => {
  const manager = new SignatureManager({});
  const credentials = await manager.loadCredentialsPkcs12(p12, 'testpass');
  manager.freeCredentials(credentials);
  manager.freeCredentials(credentials);
});

test('test_freeing_a_copy_of_the_credentials_frees_the_same_handle_once', async () => {
  const manager = new SignatureManager({});
  const credentials = await manager.loadCredentialsPkcs12(p12, 'testpass');
  const copy = { ...credentials };
  manager.freeCredentials(copy);
  manager.freeCredentials(credentials);
  await assert.rejects(manager.signWithCredentials(unsignedPdf(), credentials), SignatureException);
});

test('test_signing_with_freed_credentials_is_refused', async () => {
  const manager = new SignatureManager({});
  const credentials = await manager.loadCredentialsPkcs12(p12, 'testpass');
  manager.freeCredentials(credentials);
  await assert.rejects(manager.signWithCredentials(unsignedPdf(), credentials), SignatureException);
});

test('test_a_wrong_pkcs12_password_is_an_invalid_password', async () => {
  const manager = new SignatureManager({});
  await assert.rejects(manager.loadCredentialsPkcs12(p12, 'not the password'), InvalidPassword);
});

test('test_a_pkcs12_container_that_is_not_one_is_a_signature_error', async () => {
  const manager = new SignatureManager({});
  const err = await manager
    .loadCredentialsPkcs12(Buffer.from('not a container'), 'x')
    .catch((e) => e);
  assert.ok(err instanceof SignatureException, String(err));
  assert.ok(!(err instanceof InvalidPassword));
});

test('test_an_empty_key_password_loads_an_unencrypted_pem_key', async () => {
  const manager = new SignatureManager({});
  const credentials = await manager.loadCredentialsPem(certPath, keyPath, '');
  manager.freeCredentials(credentials);
});

test('test_an_unknown_signing_option_is_refused', async () => {
  const manager = new SignatureManager({});
  await assert.rejects(
    manager.signWithPkcs12(unsignedPdf(), p12, 'testpass', { reasn: 'typo' }),
    ValidationException
  );
});
