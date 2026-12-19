// PdfBuilder applies the metadata it is given and refuses the page settings it
// cannot apply; the remaining manager answers come from a real call or throw.
import assert from 'node:assert/strict';
import test from 'node:test';

import { PdfBuilder } from '../lib/builders/pdf-builder.js';
import { UnsupportedFeatureException } from '../lib/errors.js';
import { PdfDocument } from '../lib/index.js';
import { getNative } from '../lib/native-loader.js';

const unsupported = (err) => err instanceof UnsupportedFeatureException;

function infoOf(pdf) {
  const doc = PdfDocument.openFromBuffer(pdf.saveToBytes());
  try {
    return { info: doc.getDocumentInfo(), text: doc.extractText(0) };
  } finally {
    doc.close();
  }
}

test('test_pdf_builder_writes_title_author_subject_and_keywords', async () => {
  const pdf = PdfBuilder.create()
    .title('Builder title')
    .author('Builder author')
    .subject('Builder subject')
    .keywords(['alpha', 'beta'])
    .fromMarkdown('# H\n\nbody words');
  const { info, text } = infoOf(pdf);
  assert.equal(info.title, 'Builder title');
  assert.equal(info.author, 'Builder author');
  assert.equal(info.subject, 'Builder subject');
  assert.match(info.keywords ?? '', /alpha/);
  assert.match(text, /body words/);
  const fromAsync = await PdfBuilder.create().title('Async title').fromTextAsync('async words');
  assert.equal(infoOf(fromAsync).info.title, 'Async title');
});

test('test_pdf_builder_refuses_page_size_and_margins', async () => {
  assert.throws(() => PdfBuilder.create().pageSize('A4').fromMarkdown('# x'), unsupported);
  assert.throws(() => PdfBuilder.create().margins(10, 10, 10, 10).fromText('x'), unsupported);
  await assert.rejects(
    () => PdfBuilder.create().pageSize('Letter').fromHtmlAsync('<p>x</p>'),
    unsupported
  );
});

test('test_ocr_availability_is_the_native_answer', async () => {
  const { OcrManager } = await import('../lib/managers/ocr-manager.js');
  assert.equal(await new OcrManager({}).isAvailable(), Boolean(getNative().prefetchAvailable()));
});

test('test_annotations_come_from_the_page_or_throw', async () => {
  const { AnnotationManager } = await import('../lib/managers/annotation-manager.js');
  assert.throws(() => new AnnotationManager({}).getAnnotations(), unsupported);
  const listed = [{ type: 'text', content: 'a note' }];
  assert.deepEqual(new AnnotationManager({ annotations: () => listed }).getAnnotations(), listed);
});

test('test_signature_checks_with_no_answer_throw', async () => {
  const { SignatureManager } = await import('../lib/managers/signature-manager.js');
  const silent = new SignatureManager({ validateTimestamp: async () => undefined });
  await assert.rejects(() => silent.validateTimestamp('field'), unsupported);
  const m = new SignatureManager({ validateCertificate: async () => undefined });
  m.loadedCertificates.set('c1', {
    certificateId: 'c1',
    info: { isValid: true },
    hasPrivateKey: false,
  });
  await assert.rejects(() => m.validateCertificate('c1'), unsupported);
});
