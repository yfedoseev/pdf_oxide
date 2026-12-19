// A native failure throws the same typed exception whichever entry point made
// the call: the top-level classes, the shared native loader the managers and
// workers use, or a manager.
import assert from 'node:assert/strict';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { IoException, PdfDocument, PdfException } from '../lib/index.js';
import { BarcodeManager } from '../lib/managers/barcode-manager.js';
import { getNative } from '../lib/native-loader.js';

const missing = join(tmpdir(), 'no-such-dir', 'missing.pdf');

test('the shared native loader throws the typed exception the core path throws', () => {
  assert.throws(() => PdfDocument.open(missing), IoException);
  assert.throws(() => getNative().openDocument(missing), IoException);
});

test('a manager failure is a typed exception that keeps the core reason', async () => {
  const manager = new BarcodeManager(null);
  // Format 2 is EAN-13, which refuses letters.
  await assert.rejects(manager.generateSvg('letters', { format: 2 }), (e) => {
    assert.ok(e instanceof PdfException, `${e?.constructor?.name}: ${e?.message}`);
    assert.match(e.message, /\(error code \d+\): \S/);
    return true;
  });
});

test('the deprecated wrap helpers say so', async () => {
  const { readFileSync } = await import('node:fs');
  const dts = readFileSync(new URL('../lib/errors.d.ts', import.meta.url), 'utf8');
  for (const name of ['wrapMethod', 'wrapAsyncMethod']) {
    const at = dts.indexOf(`export declare function ${name}`);
    assert.ok(at > 0, `${name} is not declared`);
    const doc = dts.slice(dts.lastIndexOf('/**', at), at);
    assert.match(doc, /@deprecated[\s\S]*Removed in 0\.4\.0/, `${name} is not deprecated`);
  }
});
