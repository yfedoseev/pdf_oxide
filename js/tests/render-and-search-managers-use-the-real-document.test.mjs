// The rendering and extraction managers work on a real document: a render
// gives the page's image (or writes the file it names), a range renders
// every page or fails, and a content search returns instead of looping on a
// search text that matches nothing. They used to answer with an empty
// image, an empty list or a path to no file, and a search for `a*` hung.
//
// Run with:  node --test tests/render-and-search-managers-use-the-real-document.test.mjs
// Requires:  npm run build:native (with rendering)

import assert from 'node:assert';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { UnsupportedFeatureException } from '../lib/errors.js';
import { ExtractionManager, Pdf, PdfDocument, RenderingManager } from '../lib/index.js';

const PNG = Buffer.from([0x89, 0x50, 0x4e, 0x47]);

function document() {
  return PdfDocument.openFromBytes(Pdf.fromText('Findable words (net) here').saveToBytes());
}

describe('rendering manager', () => {
  it('renders a page to PNG bytes', async () => {
    const bytes = await new RenderingManager(document()).renderPageToBytes(0);
    assert.ok(bytes.length > PNG.length, 'an empty image came back');
    assert.deepStrictEqual(bytes.subarray(0, 4), PNG);
  });

  it('writes the file a page is rendered to, and answers its path', async () => {
    const out = join(mkdtempSync(join(tmpdir(), 'pdfoxide-render-')), 'page.png');
    const path = await new RenderingManager(document()).renderPageToFile(0, out);
    assert.ok(existsSync(path), 'no file was written');
    assert.deepStrictEqual(readFileSync(path).subarray(0, 4), PNG);
  });

  it('renders every page of a range', async () => {
    const dir = join(mkdtempSync(join(tmpdir(), 'pdfoxide-range-')), 'out');
    const files = await new RenderingManager(document()).renderPagesRange(0, 0, dir);
    assert.strictEqual(files.length, 1);
    assert.ok(existsSync(files[0]));
  });

  it('refuses a page past the end', async () => {
    await assert.rejects(new RenderingManager(document()).renderPageToBytes(5));
  });

  it('a document with no renderer is refused, not answered with an empty image', async () => {
    const noRenderer = { pageCount: () => 1 };
    await assert.rejects(
      new RenderingManager(noRenderer).renderPageToBytes(0),
      UnsupportedFeatureException
    );
  });
});

describe('extraction manager search', () => {
  it('finds a word in the real document, searching the text as written', () => {
    const manager = new ExtractionManager(document());
    assert.ok(manager.searchContent('Findable').length > 0);
    const literal = manager.searchContent('(net)');
    assert.ok(literal.length > 0);
    assert.strictEqual(literal[0].matchText, '(net)', 'the parentheses were read as a pattern');
  });

  it('a search text that could match nothing returns instead of looping', () => {
    // Run in a child with a time limit: a loop would block this process.
    const here = dirname(fileURLToPath(import.meta.url));
    const script = `
      const { ExtractionManager } = await import(${JSON.stringify(pathToFileURL(join(here, '..', 'lib', 'index.js')).href)});
      // A page count given as a number and as a method: either way the
      // search reaches the page.
      const numeric = { pageCount: 1, extractText: () => 'aaa bbb' };
      const method = { pageCount: () => 1, extractText: () => 'aaa bbb' };
      const found = [numeric, method].map((doc) => new ExtractionManager(doc).searchContent('a*').length);
      console.log(found.join(','));
    `;
    const child = spawnSync(process.execPath, ['--input-type=module', '-e', script], {
      timeout: 15000,
      encoding: 'utf8',
    });
    assert.strictEqual(child.signal, null, 'the search did not return');
    assert.strictEqual(child.status, 0, child.stderr);
    assert.strictEqual(child.stdout.trim(), '0,0');
  });
});
