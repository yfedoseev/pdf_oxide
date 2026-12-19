// The library's own worker runs extract, search and analyze against a PDF
// built here, reuses the document it opened, and recovers from a bad path.
import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Pdf } from '../lib/index.js';
import { WorkerPool } from '../lib/workers/pool.js';

const dir = mkdtempSync(join(tmpdir(), 'pool-ops-'));
const file = join(dir, 'doc.pdf');
Pdf.fromText('alpha beta gamma').save(file);
const task = (operation, params = {}, documentPath = file) => ({ operation, documentPath, params });

test('test_worker_extracts_searches_and_analyzes_one_document', async () => {
  const pool = new WorkerPool(1);
  try {
    const text = await pool.runTask(task('extract', { type: 'text', pageIndex: 0 }));
    assert.equal(text.success, true, JSON.stringify(text.error));
    assert.match(text.data, /alpha beta gamma/);
    const md = await pool.runTask(task('extract', { type: 'markdown' }));
    assert.match(md.data, /alpha/);
    const found = await pool.runTask(task('search', { query: 'beta' }));
    assert.equal(found.success, true, JSON.stringify(found.error));
    assert.equal(found.data.count, 1);
    const info = await pool.runTask(task('analyze'));
    assert.equal(info.data.pageCount, 1);
  } finally {
    await pool.terminate();
  }
});

test('test_worker_reports_a_bad_path_and_keeps_serving', async () => {
  const pool = new WorkerPool(1);
  try {
    const bad = await pool.runTask(task('extract', { type: 'text' }, join(dir, 'missing.pdf')));
    assert.equal(bad.success, false);
    const good = await pool.runTask(task('extract', { type: 'text', pageIndex: 0 }));
    assert.equal(good.success, true);
  } finally {
    await pool.terminate();
  }
});

test('test_worker_reads_a_file_that_was_rewritten_between_tasks', async () => {
  const changing = join(dir, 'changing.pdf');
  Pdf.fromText('first version').save(changing);
  const pool = new WorkerPool(1);
  try {
    const before = await pool.runTask(task('extract', { type: 'text', pageIndex: 0 }, changing));
    assert.match(before.data, /first version/);
    Pdf.fromText('second version, longer').save(changing);
    const after = await pool.runTask(task('extract', { type: 'text', pageIndex: 0 }, changing));
    assert.match(after.data, /second version/);
  } finally {
    await pool.terminate();
  }
});
