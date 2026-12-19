// PdfBuilder end to end: each factory, sync and async, produces a document
// that opens and carries its text. A builder setting the factory cannot apply
// is refused, not dropped.
import assert from 'node:assert/strict';
import test from 'node:test';

import { PdfBuilder } from '../lib/builders/pdf-builder.js';
import { UnsupportedFeatureException } from '../lib/errors.js';
import { PdfDocument } from '../lib/index.js';

function textOf(pdf) {
  const doc = PdfDocument.openFromBuffer(pdf.saveToBytes());
  try {
    return doc.extractText(0);
  } finally {
    doc.close();
  }
}

test('test_pdf_builder_sync_factories_produce_documents_that_carry_their_text', () => {
  assert.match(
    textOf(new PdfBuilder().fromMarkdown('# Heading\n\nmarkdown body words')),
    /markdown body words/
  );
  assert.match(textOf(new PdfBuilder().fromHtml('<p>html body words</p>')), /html body words/);
  assert.match(textOf(new PdfBuilder().fromText('text body words')), /text body words/);
});

test('test_pdf_builder_async_factories_resolve_to_documents_that_carry_their_text', async () => {
  assert.match(
    textOf(await new PdfBuilder().fromMarkdownAsync('# H\n\nasync markdown words')),
    /async markdown words/
  );
  assert.match(
    textOf(await new PdfBuilder().fromHtmlAsync('<p>async html words</p>')),
    /async html words/
  );
  assert.match(
    textOf(await new PdfBuilder().fromTextAsync('async text words')),
    /async text words/
  );
});

test('test_pdf_builder_refuses_settings_its_factories_cannot_apply', async () => {
  const unsupported = (err) => err instanceof UnsupportedFeatureException;
  assert.throws(() => PdfBuilder.create().pageSize('A4').fromHtml('<p>x</p>'), unsupported);
  await assert.rejects(
    () => PdfBuilder.create().margins(1, 2, 3, 4).fromMarkdownAsync('# x'),
    unsupported
  );
});
