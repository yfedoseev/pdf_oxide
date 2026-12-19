// A manager method that reaches no implementation (no native function and no
// document method behind it) must reject with UnsupportedFeatureException. It
// must never answer with a zero, an empty list, `false`, a made-up confidence
// or a "valid" verdict: such a value cannot be told apart from a real result.
import assert from 'node:assert/strict';
import test from 'node:test';

import { UnsupportedFeatureException } from '../lib/errors.js';

const unsupported = (err) => {
  assert.ok(
    err instanceof UnsupportedFeatureException,
    `expected UnsupportedFeatureException, got ${err?.constructor?.name}: ${err?.message}`
  );
  return true;
};

async function manager(file, name) {
  const module = await import(file);
  return new module[name]({});
}

async function rejectsEach(file, name, calls) {
  for (const [label, call] of calls) {
    const m = await manager(file, name);
    await assert.rejects(async () => call(m), unsupported, `${name}.${label}`);
  }
}

test('test_barcode_manager_without_a_backend_throws_unsupported', async () => {
  await rejectsEach('../lib/managers/barcode-manager.js', 'BarcodeManager', [
    ['getBarcodeCount', (m) => m.getBarcodeCount()],
    ['getCountByFormat', (m) => m.getCountByFormat('QR')],
    ['detectBarcodes', (m) => m.detectBarcodes(0)],
    ['detectAllBarcodes', (m) => m.detectAllBarcodes()],
    ['getBarcodesOfFormat', (m) => m.getBarcodesOfFormat('QR')],
    ['generateBarcode', (m) => m.generateBarcode('data')],
    ['generateQrCode', (m) => m.generateQrCode('data')],
    ['addBarcodeToPage', (m) => m.addBarcodeToPage(0, Buffer.alloc(1), 0, 0, 1, 1)],
    ['barcodeToPng', (m) => m.barcodeToPng(Buffer.alloc(1))],
    ['detectBarcodeFormat', (m) => m.detectBarcodeFormat(Buffer.alloc(1))],
    ['decodeBarcodeData', (m) => m.decodeBarcodeData(Buffer.alloc(1))],
    ['getDetectionConfidence', (m) => m.getDetectionConfidence(Buffer.alloc(1))],
  ]);
});

test('test_thumbnail_manager_without_a_backend_throws_unsupported', async () => {
  await rejectsEach('../lib/thumbnail-manager.js', 'ThumbnailManager', [
    ['generateThumbnail', (m) => m.generateThumbnail(0)],
    ['generateAllThumbnails', (m) => m.generateAllThumbnails()],
    ['saveThumbnail', (m) => m.saveThumbnail(0, 'unused.png')],
    ['getThumbnailInfo', (m) => m.getThumbnailInfo(0)],
  ]);
});

test('test_result_accessors_without_a_backend_throw_unsupported', async () => {
  await rejectsEach('../lib/result-accessors-manager.js', 'ResultAccessorsManager', [
    ['getSearchResultContext', (m) => m.getSearchResultContext(null, 0)],
    ['getSearchResultConfidence', (m) => m.getSearchResultConfidence(null, 0)],
    ['getSearchResultColor', (m) => m.getSearchResultColor(null, 0)],
    ['getSearchResultAllProperties', (m) => m.getSearchResultAllProperties(null, 0)],
    ['getFontAscender', (m) => m.getFontAscender(null, 0)],
    ['getImageWidth', (m) => m.getImageWidth(null, 0)],
    ['getImageColorSpace', (m) => m.getImageColorSpace(null, 0)],
    ['getAnnotationReplyToIndex', (m) => m.getAnnotationReplyToIndex(null, 0)],
  ]);
});

test('test_compliance_checks_without_a_backend_throw_unsupported', async () => {
  await rejectsEach('../lib/managers/compliance-manager.js', 'ComplianceManager', [
    ['checkFontEmbedding', (m) => m.checkFontEmbedding()],
    ['checkColorSpace', (m) => m.checkColorSpace()],
    ['getAllIssues', (m) => m.getAllIssues()],
    ['convertToPdfA', (m) => m.convertToPdfA()],
    ['checkTaggedContent', (m) => m.checkTaggedContent()],
    ['fixFontIssues', (m) => m.fixFontIssues()],
    ['getComplianceReport', (m) => m.getComplianceReport()],
  ]);
});

test('test_signature_manager_without_a_backend_throws_unsupported', async () => {
  await rejectsEach('../lib/managers/signature-manager.js', 'SignatureManager', [
    ['getSignatures', (m) => m.getSignatures()],
    ['getSignatureFields', (m) => m.getSignatureFields()],
    ['verifySignatures', (m) => m.verifySignatures()],
    ['verifySignature', (m) => m.verifySignature('name')],
    ['isCertified', (m) => m.isCertified()],
    ['getSignatureCount', (m) => m.getSignatureCount()],
    ['getSignerName', (m) => m.getSignerName(0)],
    ['getCertificateValidity', (m) => m.getCertificateValidity(0)],
    ['isCertificateValidByIndex', (m) => m.isCertificateValidByIndex(0)],
    ['hasLtvEnabled', (m) => m.hasLtvEnabled('field')],
    ['validateTimestamp', (m) => m.validateTimestamp('field')],
    [
      'addSignatureField',
      (m) => m.addSignatureField({ fieldName: 'f', pageIndex: 0, x: 0, y: 0, width: 1, height: 1 }),
    ],
  ]);
});

test('test_ocr_manager_without_a_backend_throws_unsupported', async () => {
  await rejectsEach('../lib/managers/ocr-manager.js', 'OcrManager', [
    ['getVersion', (m) => m.getVersion()],
    ['extractSpans', (m) => m.extractSpans(0)],
    ['getAvailableLanguages', (m) => m.getAvailableLanguages()],
    ['pageNeedsOcr', (m) => m.pageNeedsOcr(0)],
  ]);
});

test('test_editing_manager_flatten_without_a_backend_throws_unsupported', async () => {
  await rejectsEach('../lib/managers/editing-manager.js', 'EditingManager', [
    ['flattenForms', (m) => m.flattenForms()],
    ['flattenFormsPage', (m) => m.flattenFormsPage(0)],
    ['flattenAnnotations', (m) => m.flattenAnnotations()],
    ['flattenAnnotationsPage', (m) => m.flattenAnnotationsPage(0)],
  ]);
});

test('test_ocr_reads_before_the_engine_exists_reject_instead_of_answering_empty', async () => {
  const { OcrManager } = await import('../lib/managers/ocr-manager.js');
  const m = new OcrManager({});
  await assert.rejects(() => m.getOcrConfidence(0), /engine not initialized/);
  await assert.rejects(() => m.detectTextRegions(0), /engine not initialized/);
});

test('test_security_permissions_without_a_backend_throw_instead_of_allowing', async () => {
  const { SecurityManager } = await import('../lib/managers/security-manager.js');
  const m = new SecurityManager({});
  for (const name of [
    'isEncrypted',
    'canPrint',
    'canCopy',
    'canModify',
    'canAnnotate',
    'canFillForms',
  ]) {
    assert.throws(() => m[name](), unsupported, `SecurityManager.${name}`);
  }
});
