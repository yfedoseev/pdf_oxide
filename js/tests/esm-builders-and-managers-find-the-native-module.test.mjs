// The package is an ES module: a bare require() does not exist there. The
// builders and the managers must reach the library and the native module anyway.
import assert from 'node:assert/strict';
import test from 'node:test';

import { PdfBuilder } from '../lib/builders/pdf-builder.js';

test('PdfBuilder factories build a document instead of throwing ReferenceError', () => {
  const builder = new PdfBuilder();
  const fromMarkdown = builder.fromMarkdown('# Title\n\nBody text.');
  assert.ok(fromMarkdown, 'fromMarkdown returns a document');
  const fromText = new PdfBuilder().fromText('Plain text body.');
  assert.ok(fromText, 'fromText returns a document');
});

test('the managers that call the native module find it', async () => {
  const managers = [
    ['accessibility-manager.js', 'AccessibilityManager'],
    ['barcode-manager.js', 'BarcodeManager'],
    ['compliance-manager.js', 'ComplianceManager'],
    ['optimization-manager.js', 'OptimizationManager'],
    ['ocr-manager.js', 'OcrManager'],
  ];
  for (const [file, name] of managers) {
    const module = await import(`../lib/managers/${file}`);
    assert.ok(module[name], `${name} is exported from ${file}`);
    const manager = new module[name]({});
    assert.notEqual(manager.native, null, `${name} found the native module`);
    assert.equal(typeof manager.native, 'object', `${name}: the native module is an object`);
  }
});
