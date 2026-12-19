// SearchStream searches a page at a time as it is read, and the manager works
// over a real document.
import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Pdf, PdfDocument } from '../lib/index.js';
import { SearchManager } from '../lib/managers/search-manager.js';
import { SearchStream } from '../lib/managers/streams.js';

test('test_first_match_arrives_before_later_pages_are_searched', async () => {
  const searched = [];
  const manager = {
    pageCount: () => 100,
    search: (_term, page) => {
      searched.push(page);
      return page === 1 ? [{ text: 'hit', position: 0 }] : [];
    },
  };
  const stream = new SearchStream(manager, 'hit');
  const iterator = stream[Symbol.asyncIterator]();
  const first = await iterator.next();
  assert.equal(first.value.text, 'hit');
  assert.equal(first.value.pageIndex, 1);
  assert.deepEqual(searched, [0, 1]);
});

test('test_max_results_stops_the_search_early', async () => {
  const searched = [];
  const manager = {
    pageCount: () => 50,
    search: (_term, page) => {
      searched.push(page);
      return [{ text: 'hit' }];
    },
  };
  const seen = [];
  for await (const match of new SearchStream(manager, 'hit', { maxResults: 2 })) seen.push(match);
  assert.equal(seen.length, 2);
  assert.equal(searched.length, 2);
});

test('test_search_manager_finds_matches_in_a_real_document', async () => {
  const file = join(mkdtempSync(join(tmpdir(), 'search-')), 'doc.pdf');
  Pdf.fromText('alpha beta alpha').save(file);
  const doc = PdfDocument.open(file);
  try {
    const manager = new SearchManager(doc);
    const all = manager.searchAll('alpha');
    assert.equal(all.length, 2);
    assert.equal(all[0].pageIndex, 0);
    assert.match(all[0].text, /alpha/i);
    assert.ok(all[0].boundingBox.width > 0);
    const streamed = [];
    for await (const match of new SearchStream(manager, 'alpha')) streamed.push(match);
    assert.equal(streamed.length, 2);
  } finally {
    doc.close();
  }
});

test('test_search_manager_rejects_whole_words_and_bad_pages_loudly', () => {
  const doc = { pageCount: () => 2, searchMatches: () => [] };
  const manager = new SearchManager(doc);
  assert.throws(() => manager.search('x', 0, { wholeWords: true }), /wholeWords/);
  assert.throws(() => manager.search('x', 2), /out of range/);
  assert.throws(() => manager.search('x', -1), /non-negative/);
  assert.deepEqual(manager.searchAll('x'), []);
});

test('test_search_manager_passes_case_sensitivity_and_page_to_the_document', () => {
  const calls = [];
  const doc = {
    pageCount: () => 1,
    searchMatches: (...args) => {
      calls.push(args);
      return [];
    },
  };
  new SearchManager(doc).search('Word', 0, { caseSensitive: true });
  assert.deepEqual(calls, [['Word', true, 0]]);
});

test('test_a_failing_search_destroys_the_stream_with_the_error', async () => {
  const manager = {
    pageCount: () => 3,
    search: () => {
      throw new Error('boom');
    },
  };
  await assert.rejects(async () => {
    for await (const _ of new SearchStream(manager, 'x')) void _;
  }, /boom/);
});

test('test_max_results_limits_matches_within_a_single_page_too', async () => {
  const five = () => Array.from({ length: 5 }, () => ({ text: 'hit' }));
  for (const [manager, options] of [
    [{ pageCount: () => 3, search: five }, { maxResults: 2 }],
    [{ search: five }, { maxResults: 2, pageIndex: 0 }],
    [{ searchAll: () => [...five(), ...five()] }, { maxResults: 3 }],
  ]) {
    const seen = [];
    for await (const match of new SearchStream(manager, 'hit', options)) seen.push(match);
    assert.equal(seen.length, options.maxResults);
  }
});
