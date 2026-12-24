/**
 * An encrypted document keeps its embedded fonts.
 *
 * A subsetted font program is several KB in an encrypted file. An output
 * that drops one is barely larger than the same page without it.
 */

import assert from 'node:assert';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { DocumentBuilder, EmbeddedFont } from '../lib/index.js';

const fonts = fileURLToPath(new URL('../../tests/fixtures/fonts/', import.meta.url));
const FONT_PROGRAM = 5_000;

/** A page with one line in each of `names`, not yet written. */
function page(names) {
  const files = { Regular: 'DejaVuSans.ttf', Bold: 'DejaVuSans-Bold.ttf' };
  const builder = DocumentBuilder.create();
  for (const name of names) {
    if (files[name]) {
      builder.registerEmbeddedFont(name, EmbeddedFont.fromFile(path.join(fonts, files[name])));
    }
  }
  const sheet = builder.a4Page();
  names.forEach((name, i) => {
    sheet
      .font(name, 12)
      .at(72, 720 - 20 * i)
      .text('High performance and reliability');
  });
  sheet.done();
  return builder;
}

const inMemory = (names) => page(names).toBytesEncrypted('user', 'owner');

function onDisk(names) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pdfoxide-encrypted-fonts-'));
  try {
    const file = path.join(dir, 'out.pdf');
    page(names).saveEncrypted(file, 'user', 'owner');
    return fs.readFileSync(file);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

describe('An encrypted document keeps its embedded fonts', () => {
  for (const [how, write] of Object.entries({
    saveEncrypted: onDisk,
    toBytesEncrypted: inMemory,
  })) {
    it(`${how} writes each font program`, () => {
      const [none, one, two] = [['Helvetica'], ['Regular'], ['Regular', 'Bold']].map(write);
      for (const out of [none, one, two]) assert.ok(out.includes('/Encrypt'));
      assert.ok(
        one.length >= none.length + FONT_PROGRAM,
        `one embedded font: ${one.length} B, none: ${none.length} B`
      );
      assert.ok(
        two.length >= one.length + FONT_PROGRAM,
        `two embedded fonts: ${two.length} B, one: ${one.length} B`
      );
    });
  }
});
