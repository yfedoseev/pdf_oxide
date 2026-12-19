// The OCR manager creates the engine through the native module. It used to
// call a document method that does not exist, so OCR was unreachable.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { OcrManager } from '../lib/managers/ocr-manager.js';

test('test_engine_creation_reaches_the_native_module', async () => {
  const manager = new OcrManager({});
  await assert.rejects(
    () =>
      manager.initializeEngine({
        detModelPath: '/nonexistent/det.onnx',
        recModelPath: '/nonexistent/rec.onnx',
        dictPath: '/nonexistent/dict.txt',
      }),
    /Failed to create OCR engine/
  );
});

test('test_recognizing_before_the_engine_exists_says_so', async () => {
  const manager = new OcrManager({});
  await assert.rejects(() => manager.recognizePage(0), /not initialized/);
});
