import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { DocumentCache } from '../lib/workers/document-cache.js';

const dir = mkdtempSync(join(tmpdir(), 'doc-cache-'));
function file(name, body = 'x') {
  const path = join(dir, name);
  writeFileSync(path, body);
  return path;
}
function tracker() {
  const opened = [];
  const closed = [];
  return {
    opened,
    closed,
    open: (path) => {
      const doc = { path, close: () => closed.push(path) };
      opened.push(path);
      return doc;
    },
  };
}

test('test_a_file_is_parsed_once_and_reused', () => {
  const t = tracker();
  const cache = new DocumentCache(t.open, 4);
  const a = file('a.pdf');
  assert.equal(cache.get(a), cache.get(a));
  assert.deepEqual(t.opened, [a]);
});

test('test_the_least_recently_used_document_is_closed_past_the_limit', () => {
  const t = tracker();
  const cache = new DocumentCache(t.open, 2);
  const [a, b, c] = ['a2.pdf', 'b2.pdf', 'c2.pdf'].map((n) => file(n));
  cache.get(a);
  cache.get(b);
  cache.get(a); // a is now the most recent
  cache.get(c); // evicts b
  assert.deepEqual(t.closed, [b]);
  assert.equal(cache.size, 2);
});

test('test_a_dropped_document_is_closed_and_parsed_again', () => {
  const t = tracker();
  const cache = new DocumentCache(t.open, 4);
  const a = file('a3.pdf');
  cache.get(a);
  cache.drop(a);
  assert.deepEqual(t.closed, [a]);
  cache.get(a);
  assert.equal(t.opened.length, 2);
});

test('test_a_rewritten_file_closes_the_old_document_and_reopens', () => {
  const t = tracker();
  const cache = new DocumentCache(t.open, 4);
  const a = file('a4.pdf', 'short');
  cache.get(a);
  writeFileSync(a, 'a longer body than before');
  cache.get(a);
  assert.equal(t.opened.length, 2);
  assert.deepEqual(t.closed, [a]);
});

test('test_a_missing_file_throws_and_caches_nothing', () => {
  const cache = new DocumentCache(tracker().open, 4);
  assert.throws(() => cache.get(join(dir, 'missing.pdf')));
  assert.equal(cache.size, 0);
});

test('test_closing_a_document_that_throws_does_not_break_eviction', () => {
  const cache = new DocumentCache(
    (path) => ({
      close: () => {
        throw new Error('already closed');
      },
    }),
    1
  );
  cache.get(file('a5.pdf'));
  cache.get(file('b5.pdf'));
  assert.equal(cache.size, 1);
});

test('test_bytes_with_a_known_key_are_found_by_that_key', () => {
  const opened = [];
  const cache = new DocumentCache(
    () => assert.fail('no path open'),
    4,
    (bytes) => {
      opened.push(bytes);
      return {};
    }
  );
  const shared = new Uint8Array(new SharedArrayBuffer(3));
  shared.set([1, 2, 3]);
  const a = cache.getBytes(shared, 'bytes:known');
  const b = cache.getBytes(shared, 'bytes:known');
  assert.equal(a.key, 'bytes:known');
  assert.equal(a.doc, b.doc);
  assert.equal(opened.length, 1);
  assert.ok(!(opened[0].buffer instanceof SharedArrayBuffer), 'parsed from a copy of its own');
  assert.deepEqual([...opened[0]], [1, 2, 3]);
});
