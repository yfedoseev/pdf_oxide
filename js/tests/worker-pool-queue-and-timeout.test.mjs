// A task's timeout counts the time it runs, not the time it waits for a
// worker, and the waiting line is bounded.
import assert from 'node:assert/strict';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { WorkerPool } from '../lib/workers/pool.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const fixtureWorker = path.join(here, 'fixtures', 'pool-test-worker.mjs');
const sleep = (ms) => ({ operation: 'sleep', documentPath: 'a.pdf', params: { ms } });

test('test_time_spent_waiting_for_a_worker_does_not_count_against_the_timeout', async () => {
  const pool = new WorkerPool(1, fixtureWorker);
  try {
    const first = pool.runTask(sleep(1500), 20000);
    const waiting = pool.runTask(sleep(10), 1000);
    assert.equal((await first).data, 'slept');
    assert.equal((await waiting).data, 'slept');
  } finally {
    await pool.terminate();
  }
});

test('test_a_task_that_runs_past_its_timeout_still_fails', async () => {
  const pool = new WorkerPool(1, fixtureWorker);
  try {
    await assert.rejects(pool.runTask(sleep(5000), 1000), /timeout/);
  } finally {
    await pool.terminate();
  }
});

test('test_tasks_past_the_queue_limit_are_refused_not_held', async () => {
  const pool = new WorkerPool(1, fixtureWorker);
  try {
    const running = pool.runTask(sleep(1500), 20000);
    const waiting = [];
    for (let i = 0; i < 1000; i++) waiting.push(pool.runTask(sleep(0), 20000));
    await assert.rejects(pool.runTask(sleep(0), 20000), /queue is full/);
    assert.equal(pool.getStats().queuedTasks, 1000);
    await running;
    await Promise.all(waiting);
  } finally {
    await pool.terminate();
  }
});
