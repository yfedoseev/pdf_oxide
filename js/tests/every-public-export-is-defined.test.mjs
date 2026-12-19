import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as mod from '../lib/index.js';

test('test_every_named_export_is_defined', () => {
  const missing = Object.entries(mod)
    .filter(([, v]) => v === undefined)
    .map(([k]) => k);
  assert.deepEqual(missing, []);
});

test('test_library_version_helpers_are_not_exported_as_broken_functions', () => {
  assert.equal('getPdfOxideVersion' in mod, false);
  assert.equal('getVersion' in mod, false);
});

test('test_declared_node_engine_can_load_an_esm_only_package_with_internal_require', async () => {
  const { readFile } = await import('node:fs/promises');
  const pkg = JSON.parse(await readFile(new URL('../package.json', import.meta.url), 'utf8'));
  const [maj, min] = pkg.engines.node
    .replace(/[^\d.]/g, '')
    .split('.')
    .map(Number);
  // require() of an ES module is unflagged from 20.19 / 22.12.
  assert.ok(maj > 22 || (maj === 22 && min >= 12) || (maj === 20 && min >= 19), pkg.engines.node);
});
