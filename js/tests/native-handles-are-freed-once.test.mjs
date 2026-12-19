// A native handle handed to JavaScript is freed once: freeing it twice is a
// no-op, and a call on a freed handle throws instead of reading freed
// memory.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const native = createRequire(import.meta.url)(
  join(here, '..', 'prebuilds', `${process.platform}-${process.arch}`, 'pdf_oxide.node')
);

test('a barcode freed twice is freed once, and a call after the free throws', () => {
  const barcode = native.generateQRCode('freed once', 1);
  assert.equal(native.barcodeGetData(barcode), 'freed once');
  native.freeBarcode(barcode);
  native.freeBarcode(barcode);
  assert.throws(() => native.barcodeGetData(barcode), /freed/);
});
