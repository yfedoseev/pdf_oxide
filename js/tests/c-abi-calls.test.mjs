// The addon calls each C ABI function with the parameters the C header
// declares. binding.cc declared six accessors without their trailing
// `int32_t* error_code`, so the library wrote each call's error code through
// whatever that argument register held: an embedded image, font or
// annotation read could crash the process. These drive every call site of
// the six on documents that reach them.
import assert from 'node:assert';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { PdfDocument } from '../lib/index.js';

const here = dirname(fileURLToPath(import.meta.url));
const fixtures = join(here, '..', '..', 'tests', 'fixtures');
const withImage = join(fixtures, 'ocr', 'auto_image_text_en.pdf');
const withText = join(fixtures, 'simple.pdf');
// The PDF/X and PDF/UA validators are not wrapped by PdfDocument; their
// call sites are reached through the addon.
const native = createRequire(import.meta.url)(
  join(here, '..', 'prebuilds', `${process.platform}-${process.arch}`, 'pdf_oxide.node')
);

describe('C ABI calls', () => {
  it('reads an embedded image through the width, height and format accessors', () => {
    const doc = PdfDocument.open(withImage);
    try {
      const images = doc.getEmbeddedImages(0);
      assert.ok(images.length > 0);
      for (const img of images) {
        assert.ok(Number.isInteger(img.width) && img.width > 0);
        assert.ok(Number.isInteger(img.height) && img.height > 0);
        assert.strictEqual(typeof img.format, 'string');
      }
    } finally {
      doc.close();
    }
  });

  it('reads whether each font is embedded', () => {
    const doc = PdfDocument.open(withText);
    try {
      for (const font of doc.getEmbeddedFonts(0)) {
        assert.strictEqual(typeof font.isEmbedded, 'boolean');
      }
    } finally {
      doc.close();
    }
  });

  it('reads compliance from each validator', () => {
    const doc = PdfDocument.open(withText);
    try {
      for (let i = 0; i < 50; i++) {
        assert.strictEqual(typeof doc.validatePdfA('2b').compliant, 'boolean');
        assert.strictEqual(typeof native.validatePdfXLevel(doc._handle, 2).compliant, 'boolean');
        assert.strictEqual(typeof native.validatePdfUA(doc._handle, 1).accessible, 'boolean');
      }
    } finally {
      doc.close();
    }
  });

  it('reads whether the document carries XFA', () => {
    const doc = PdfDocument.open(withText);
    try {
      assert.strictEqual(doc.hasXFA(), false);
    } finally {
      doc.close();
    }
  });
});
