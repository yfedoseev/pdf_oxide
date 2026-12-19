// extractChars builds its objects with a function the addon compiles once per
// N-API environment (the main thread's and each worker's) and keeps in that
// environment's own data. Reads on the main thread, in workers started and
// ended one after another, and on the main thread again answer the same
// characters: no environment uses, or frees, another's function.
//
// Run with:  node --test tests/characters-read-the-same-on-every-thread.test.mjs
// Requires:  npm run build:native

import assert from 'node:assert';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';

const require = createRequire(import.meta.url);
const addon = join(dirname(fileURLToPath(import.meta.url)), '../build/Release/pdf_oxide.node');
const native = require(addon);
const fixture = join(
  dirname(fileURLToPath(import.meta.url)),
  '../../tests/fixtures/read_surface.pdf'
);

function readHere() {
  const doc = native.openDocument(fixture);
  try {
    return JSON.stringify(native.extractChars(doc, 0));
  } finally {
    native.closeDocument(doc);
  }
}

function readInWorker() {
  const source = `
    const { parentPort, workerData } = require('node:worker_threads');
    const native = require(workerData.addon);
    const doc = native.openDocument(workerData.fixture);
    const out = JSON.stringify(native.extractChars(doc, 0));
    native.closeDocument(doc);
    parentPort.postMessage(out);
  `;
  return new Promise((resolve, reject) => {
    const w = new Worker(source, { eval: true, workerData: { addon, fixture } });
    w.once('message', resolve);
    w.once('error', reject);
  });
}

describe('characters on every thread', () => {
  it('read the same on the main thread, in workers one after another, and after', async () => {
    const first = readHere();
    assert.ok(JSON.parse(first).length > 0);
    assert.strictEqual(await readInWorker(), first);
    assert.strictEqual(await readInWorker(), first);
    assert.strictEqual(readHere(), first);
    const [a, b] = await Promise.all([readInWorker(), readInWorker()]);
    assert.strictEqual(a, first);
    assert.strictEqual(b, first);
    assert.strictEqual(readHere(), first);
  });
});
