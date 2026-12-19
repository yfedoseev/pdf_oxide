// Worker threads reading the same bytes read what the main thread reads.
//
// A native handle cannot cross worker_threads and the binding has no async
// methods, so one handle is never used concurrently from Node. Documents on
// different threads still share process-wide state in the native library —
// caches keyed by font identity among them — so each worker opens its own
// document over the same fixture, reads every page, and each page must equal
// the main thread's serial read. The fixture carries the hazards of the
// concurrency defects that returned another page's text with no error.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads';

const __filename = fileURLToPath(import.meta.url);
const FIXTURE = fileURLToPath(
  new URL('../../tests/fixtures/concurrency_hazards.pdf', import.meta.url)
);

function readAll(mod, bytes, order) {
  const doc = mod.PdfDocument.openFromBuffer(Buffer.from(bytes));
  const n = doc.getPageCount();
  const pages = [...Array(n).keys()];
  if (order === 'reverse') pages.reverse();
  const out = new Array(n);
  // A page the file does not hold (the fixture has a dangling page-tree kid)
  // reports an error; the error must be the same on every thread.
  const read = (call) => {
    try {
      return call();
    } catch (error) {
      return `error: ${error.message}`;
    }
  };
  for (const i of pages) {
    out[i] = [
      read(() => doc.extractText(i)),
      read(() => doc.toMarkdown(i)),
      read(() => doc.toHtml(i)),
    ];
  }
  doc.close();
  return out;
}

if (!isMainThread) {
  const mod = await import('../lib/index.js');
  parentPort.postMessage(readAll(mod, workerData.bytes, workerData.order));
  process.exit(0);
}

let mod;
const libAvailable = await (async () => {
  try {
    mod = await import('../lib/index.js');
    return true;
  } catch {
    return false;
  }
})();

test('workers reading their own documents over the same bytes read what one thread reads', {
  skip: !libAvailable,
}, async () => {
  const bytes = readFileSync(FIXTURE);
  const want = readAll(mod, bytes, 'forward');
  const runs = await Promise.all(
    ['forward', 'reverse', 'forward', 'reverse'].map(
      (order) =>
        new Promise((resolve, reject) => {
          const w = new Worker(__filename, { workerData: { bytes, order } });
          w.once('message', resolve);
          w.once('error', reject);
        })
    )
  );
  runs.forEach((got, r) => {
    const differ = want
      .map((_, i) => i)
      .filter((i) => JSON.stringify(got[i]) !== JSON.stringify(want[i]));
    assert.deepEqual(
      differ,
      [],
      `worker ${r}: ${differ.length} of ${want.length} pages differ from the serial read`
    );
  });
});
