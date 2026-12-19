// WorkerExtractionStream extracts each page on the worker pool: pages arrive in
// order, equal to extraction on the calling thread, one page in flight at a time.
import assert from 'node:assert/strict';
import { after, test } from 'node:test';
import { DocumentBuilder, PdfDocument, WorkerExtractionStream } from '../lib/index.js';
import { WorkerPool } from '../lib/workers/pool.js';

let builder = DocumentBuilder.create();
for (const word of ['one', 'two', 'three'])
  builder = builder.letterPage().paragraph(`page ${word}`).done();
const bytes = builder.build();
const doc = PdfDocument.openFromBuffer(bytes);
const pool = new WorkerPool(2);
after(() => pool.terminate());

test('a worker stream yields every page in order, equal to extraction here', async () => {
  const pages = [];
  for await (const page of new WorkerExtractionStream(bytes, 0, 3, 'text', { pool }))
    pages.push(page);
  assert.deepEqual(
    pages.map((p) => p.pageIndex),
    [0, 1, 2]
  );
  for (const [i, p] of pages.entries()) assert.equal(p.extractedText, doc.extractText(i));
  assert.equal(pages[2].progress, 1);
});

test('a worker stream keeps one page in flight and waits for the reader', async () => {
  let running = 0;
  let most = 0;
  let calls = 0;
  const fakePool = {
    async runTask(task) {
      calls++;
      running++;
      most = Math.max(most, running);
      await new Promise((r) => setTimeout(r, 5));
      running--;
      return { success: true, data: `page ${task.params.pageIndex}`, duration: 5 };
    },
  };
  const stream = new WorkerExtractionStream(bytes, 0, 3, 'text', { pool: fakePool });
  const seen = [];
  for await (const page of stream) seen.push(page.extractedText);
  assert.deepEqual(seen, ['page 0', 'page 1', 'page 2']);
  assert.equal(most, 1);
  assert.equal(calls, 3);
});

test('a page that fails ends the stream with its reason', async () => {
  const failing = {
    async runTask() {
      return {
        success: false,
        error: { name: 'ParseException', message: 'broken page' },
        duration: 0,
      };
    },
  };
  const stream = new WorkerExtractionStream(bytes, 0, 2, 'text', { pool: failing });
  await assert.rejects(
    (async () => {
      for await (const _ of stream) {
        /* drain */
      }
    })(),
    /page 0 failed: broken page/
  );
});

test('a worker stream needs a document', () => {
  assert.throws(() => new WorkerExtractionStream('', 0, 1), /path or non-empty/);
  assert.throws(() => new WorkerExtractionStream(new Uint8Array(0), 0, 1), /path or non-empty/);
});

test('a worker stream over bytes shares them once and names them by one key', async () => {
  const tasks = [];
  const recording = {
    async runTask(task) {
      tasks.push(task);
      return { success: true, data: '', duration: 0 };
    },
  };
  for await (const _ of new WorkerExtractionStream(bytes, 0, 3, 'text', { pool: recording })) {
    /* drain */
  }
  assert.equal(tasks.length, 3);
  const [first] = tasks;
  assert.ok(first.documentBytes.buffer instanceof SharedArrayBuffer);
  assert.deepEqual(Buffer.from(first.documentBytes), Buffer.from(bytes));
  assert.match(first.documentKey, /^bytes:[0-9a-f]{64}$/);
  for (const t of tasks) {
    assert.equal(t.documentBytes, first.documentBytes);
    assert.equal(t.documentKey, first.documentKey);
  }
});
