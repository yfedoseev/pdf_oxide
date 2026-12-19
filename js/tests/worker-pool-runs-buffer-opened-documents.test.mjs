// A document opened from a buffer runs on the worker pool, by handing the pool
// its bytes; the pool's result equals the result on the calling thread.
import assert from 'node:assert/strict';
import { after, test } from 'node:test';
import { DocumentBuilder, ExtractionManager, PdfDocument } from '../lib/index.js';
import { WorkerPool } from '../lib/workers/pool.js';

const bytes = DocumentBuilder.create()
  .letterPage()
  .paragraph('first page alpha')
  .done()
  .letterPage()
  .paragraph('second page beta')
  .done()
  .build();
const doc = PdfDocument.openFromBuffer(bytes);
const pool = new WorkerPool(2);
after(() => pool.terminate());

test('extracting a buffer-opened document on the pool equals extracting it here', async () => {
  assert.equal(doc.pageCount(), 2);
  for (const pageIndex of [0, 1]) {
    const pooled = await pool.runTask({
      operation: 'extract',
      documentBytes: bytes,
      params: { type: 'text', pageIndex },
    });
    assert.equal(pooled.success, true, JSON.stringify(pooled.error));
    assert.equal(pooled.data, doc.extractText(pageIndex));
  }
  const markdown = await pool.runTask({
    operation: 'extract',
    documentBytes: bytes,
    params: { type: 'markdown' },
  });
  assert.equal(markdown.data, doc.toMarkdownAll());
  const info = await pool.runTask({ operation: 'analyze', documentBytes: bytes, params: {} });
  assert.deepEqual(info.data, { pageCount: 2 });
});

test('the extraction manager runs a buffer on the pool', async () => {
  const manager = new ExtractionManager(doc);
  assert.equal(await manager.extractTextInWorker(bytes, 1), doc.extractText(1));
});

test('a task names exactly one document', async () => {
  await assert.rejects(pool.runTask({ operation: 'analyze', params: {} }), TypeError);
  await assert.rejects(
    pool.runTask({
      operation: 'analyze',
      documentPath: '/x.pdf',
      documentBytes: bytes,
      params: {},
    }),
    TypeError
  );
  await assert.rejects(
    pool.runTask({ operation: 'analyze', documentBytes: new Uint8Array(0), params: {} }),
    TypeError
  );
});

test('bytes that are not a PDF fail with the reason, not an object placeholder', async () => {
  const manager = new ExtractionManager(doc);
  await assert.rejects(
    manager.extractTextInWorker(new TextEncoder().encode('not a pdf'), 0),
    (e) => {
      assert.doesNotMatch(e.message, /\[object Object\]/);
      assert.match(e.message, /error code 3/);
      return true;
    }
  );
});

test('a key a caller sets does not name another document', async () => {
  const other = DocumentBuilder.create()
    .letterPage()
    .paragraph('another document gamma')
    .done()
    .build();
  const first = await pool.runTask({
    operation: 'extract',
    documentBytes: bytes,
    documentKey: 'one key for both',
    params: { type: 'text', pageIndex: 0 },
  });
  const second = await pool.runTask({
    operation: 'extract',
    documentBytes: other,
    documentKey: 'one key for both',
    params: { type: 'text', pageIndex: 0 },
  });
  assert.equal(first.data, doc.extractText(0));
  assert.match(second.data, /another document gamma/);
});
