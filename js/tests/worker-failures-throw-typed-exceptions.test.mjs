// A failure inside a worker reaches the caller as the same typed exception
// the calling thread throws for it, not as a plain Error.
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, test } from 'node:test';
import {
  ExtractionManager,
  IoException,
  ParseException,
  PdfDocument,
  PdfException,
} from '../lib/index.js';
import { workerPool } from '../lib/workers/index.js';
import { workerFailure } from '../lib/workers/pool.js';

after(() => workerPool.terminate());

const notAPdf = () => {
  const file = join(mkdtempSync(join(tmpdir(), 'worker-typed-')), 'not-a-pdf.pdf');
  writeFileSync(file, 'this is not a pdf');
  return file;
};

test('test_a_worker_parse_failure_throws_a_parse_exception', async () => {
  const good = PdfDocument.openFromBuffer(
    (await import('../lib/index.js')).DocumentBuilder.create()
      .letterPage()
      .paragraph('x')
      .done()
      .build()
  );
  const manager = new ExtractionManager(good);
  await assert.rejects(
    manager.extractTextInWorker(notAPdf(), 0),
    (e) =>
      e instanceof ParseException && e instanceof PdfException && /\(error code 3\)/.test(e.message)
  );
});

test('test_a_worker_failure_is_typed_by_its_native_code', () => {
  const e = workerFailure(
    { name: 'IoException', message: 'open failed (error code 2): gone' },
    'ctx'
  );
  assert.ok(e instanceof IoException);
  assert.match(e.message, /^ctx: open failed/);
});

test('test_a_worker_failure_without_a_code_is_a_plain_error', () => {
  const e = workerFailure({ name: 'Error', message: 'bad input' }, 'ctx');
  assert.ok(e instanceof Error && !(e instanceof PdfException));
  assert.equal(e.message, 'ctx: bad input');
});

test('test_a_worker_type_or_range_error_keeps_its_class', () => {
  assert.ok(
    workerFailure({ name: 'TypeError', message: 'not a page' }, 'ctx') instanceof TypeError
  );
  assert.ok(
    workerFailure({ name: 'RangeError', message: 'page 9 of 2' }, 'ctx') instanceof RangeError
  );
});
