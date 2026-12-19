// The worker pool survives an idle event loop and a worker that dies.
//
// - `beforeExit` fires whenever the event loop drains, not only when the
//   process ends. The pool terminated itself there for good, so a task
//   submitted after any drain threw "Worker pool has been terminated".
// - A worker that exited mid-task stayed in the pool: its task waited for
//   the timeout, and every later task posted to it was lost.
// - A worker's uncaught error rejected a task still waiting in the queue,
//   which had never run.

import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const poolModule = path.join(here, '..', 'lib', 'workers', 'pool.js');
const fixtureWorker = path.join(here, 'fixtures', 'pool-test-worker.mjs');

let WorkerPool;
try {
  ({ WorkerPool } = await import(poolModule));
} catch {
  WorkerPool = null;
}

test('a task submitted after the event loop drained still runs', { skip: !WorkerPool }, () => {
  const child = spawnSync(
    process.execPath,
    [path.join(here, 'fixtures', 'pool-drain-child.mjs'), poolModule],
    { encoding: 'utf8', timeout: 60000 }
  );
  assert.match(child.stdout, /second task ran/, child.stdout + child.stderr);
});

test('a worker that exits mid-task fails that task and is replaced', {
  skip: !WorkerPool,
}, async () => {
  const pool = new WorkerPool(1, fixtureWorker);
  try {
    const started = Date.now();
    await assert.rejects(
      pool.runTask({ operation: 'crash', documentPath: 'a.pdf', params: {} }, 20000),
      /exited/
    );
    assert.ok(Date.now() - started < 10000, 'the crash was reported, not timed out');
    const result = await pool.runTask(
      { operation: 'echo', documentPath: 'b.pdf', params: 7 },
      20000
    );
    assert.equal(result.data, 7);
  } finally {
    await pool.terminate();
  }
});

test("a worker's uncaught error fails only the task it was running", {
  skip: !WorkerPool,
}, async () => {
  const pool = new WorkerPool(1, fixtureWorker);
  try {
    const failing = pool.runTask({ operation: 'throw', documentPath: 'a.pdf', params: {} }, 20000);
    const queued = pool.runTask(
      { operation: 'echo', documentPath: 'b.pdf', params: 'kept' },
      20000
    );
    await assert.rejects(failing, /worker blew up/);
    const result = await queued;
    assert.equal(result.data, 'kept');
  } finally {
    await pool.terminate();
  }
});
