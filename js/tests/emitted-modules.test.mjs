// Every emitted module under lib/ loads, and every class its declaration file
// declares exists at runtime with the methods and accessors declared for it.
// Surface only: whether a method works is tested elsewhere.

import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

const lib = join(dirname(fileURLToPath(import.meta.url)), '..', 'lib');
// A worker entry point refuses to load on the main thread by design.
const WORKER_ENTRIES = new Set(['workers/worker.js']);

function emitted(dir, out = []) {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) emitted(path, out);
    else if (name.endsWith('.js')) out.push(path);
  }
  return out;
}

/** Declared classes and their public members, read from a .d.ts file. */
function declaredClasses(dts) {
  const classes = [];
  const lines = readFileSync(dts, 'utf8').split('\n');
  for (let i = 0; i < lines.length; i++) {
    const head = lines[i].match(/^export declare (?:abstract )?class (\w+)/);
    if (!head) continue;
    const members = [];
    for (i++; i < lines.length && !lines[i].startsWith('}'); i++) {
      const m = lines[i].match(
        /^ {4}(?!private |protected |#)(static )?(?:readonly )?(?:(?:get|set) )?(\w+)(?:<[^(]*>)?\s*\(/
      );
      if (m && m[2] !== 'constructor') members.push({ name: m[2], isStatic: Boolean(m[1]) });
    }
    classes.push({ name: head[1], members });
  }
  return classes;
}

for (const file of emitted(lib)) {
  const rel = relative(lib, file).split('\\').join('/');
  if (WORKER_ENTRIES.has(rel)) continue;
  test(`lib/${rel} loads and provides what it declares`, async () => {
    const mod = await import(pathToFileURL(file));
    const dts = file.replace(/\.js$/, '.d.ts');
    if (!existsSync(dts)) return;
    for (const cls of declaredClasses(dts)) {
      const value = mod[cls.name];
      assert.equal(typeof value, 'function', `class ${cls.name} is exported`);
      for (const { name, isStatic } of cls.members) {
        const owner = isStatic ? value : value.prototype;
        assert.ok(name in owner, `${cls.name}${isStatic ? '.' : '#'}${name} exists`);
      }
    }
  });
}
