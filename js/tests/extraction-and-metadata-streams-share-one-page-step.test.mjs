// ExtractionStream and MetadataStream give the same pages whether they are read
// as stream events or iterated, and let the event loop run between pages.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ExtractionStream, MetadataStream } from '../lib/managers/streams.js';

const extractionManager = () => ({
  extractText: (page) => `text ${page}`,
  extractMarkdown: (page) => `# md ${page}`,
  extractHtml: (page) => `<p>${page}</p>`,
});

const renderingManager = () => ({
  getPageDimensions: (page) => ({ width: 100 + page, height: 200, rotation: 90 }),
  getEmbeddedFonts: () => ['f'],
  getEmbeddedImages: () => [],
});

const viaEvents = (stream) =>
  new Promise((resolve, reject) => {
    const seen = [];
    stream.on('data', (item) => seen.push(item));
    stream.on('end', () => resolve(seen));
    stream.on('error', reject);
  });

const viaIteration = async (stream) => {
  const seen = [];
  for await (const item of stream) seen.push(item);
  return seen;
};

test('test_extraction_stream_events_and_iteration_agree_for_every_type', async () => {
  for (const type of ['text', 'markdown', 'html']) {
    const events = await viaEvents(new ExtractionStream(extractionManager(), 1, 4, type));
    const iterated = await viaIteration(new ExtractionStream(extractionManager(), 1, 4, type));
    assert.deepEqual(iterated, events);
    assert.equal(events.length, 3);
    assert.equal(events[0].pageIndex, 1);
    assert.equal(events[2].progress, 1);
  }
});

test('test_metadata_stream_events_and_iteration_agree', async () => {
  const events = await viaEvents(new MetadataStream(renderingManager(), 0, 3));
  const iterated = await viaIteration(new MetadataStream(renderingManager(), 0, 3));
  assert.deepEqual(iterated, events);
  assert.deepEqual(events[1], {
    pageIndex: 1,
    width: 101,
    height: 200,
    fontCount: 1,
    imageCount: 0,
    rotation: 90,
  });
});

test('test_iterating_extraction_lets_the_event_loop_run_between_pages', async () => {
  let ticks = 0;
  const timer = setInterval(() => ticks++, 0);
  const manager = {
    extractText: () => {
      const end = Date.now() + 3;
      while (Date.now() < end) {
        /* a page that takes a few milliseconds of blocking work */
      }
      return 'x';
    },
  };
  await viaIteration(new ExtractionStream(manager, 0, 6, 'text'));
  clearInterval(timer);
  assert.ok(ticks >= 3, `the event loop ran ${ticks} times across six blocking pages`);
});

test('test_iterating_metadata_lets_the_event_loop_run_between_pages', async () => {
  let ticks = 0;
  const timer = setInterval(() => ticks++, 0);
  const manager = {
    getPageDimensions: () => {
      const end = Date.now() + 3;
      while (Date.now() < end) {
        /* blocking work */
      }
      return { width: 1, height: 1 };
    },
  };
  await viaIteration(new MetadataStream(manager, 0, 6));
  clearInterval(timer);
  assert.ok(ticks >= 3, `the event loop ran ${ticks} times across six blocking pages`);
});

test('test_a_failing_page_destroys_the_stream_with_that_error', async () => {
  const manager = {
    extractText: (page) => {
      if (page === 1) throw new Error('page 1 is broken');
      return 't';
    },
  };
  await assert.rejects(
    () => viaEvents(new ExtractionStream(manager, 0, 3, 'text')),
    /page 1 is broken/
  );
});
