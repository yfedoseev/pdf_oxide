/** `npm test` names its files, so a new one that is not added never runs. */

import assert from 'node:assert';
import fs from 'node:fs';
import { it } from 'node:test';

it('npm test runs every test module in this directory', () => {
  const { scripts } = JSON.parse(fs.readFileSync(new URL('../package.json', import.meta.url)));
  const named = new Set(scripts.test.split(/\s+/));
  const left = fs
    .readdirSync(new URL('.', import.meta.url))
    .filter((name) => name.endsWith('.test.mjs') && !named.has(`tests/${name}`));
  assert.deepStrictEqual(left, []);
});
