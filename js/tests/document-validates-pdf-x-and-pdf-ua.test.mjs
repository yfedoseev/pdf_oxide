// The document validates PDF/X and PDF/UA as well as PDF/A, and the
// compliance manager reaches all three through it.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  ComplianceManager,
  DocumentBuilder,
  PdfDocument,
  PdfUALevel,
  PdfXLevel,
} from '../lib/index.js';

function openDocument() {
  const builder = DocumentBuilder.create().title('Validation');
  builder.letterPage().font('Helvetica', 12).at(72, 720).text('A page to validate.').done();
  return PdfDocument.openFromBuffer(builder.build());
}

function assertReport(report) {
  assert.equal(typeof report.compliant, 'boolean');
  assert.ok(Array.isArray(report.errors));
  assert.ok(Array.isArray(report.warnings));
  for (const message of [...report.errors, ...report.warnings]) {
    assert.equal(typeof message, 'string');
  }
  // A report that is not compliant says why.
  if (!report.compliant) assert.ok(report.errors.length > 0);
}

test('test_the_document_has_the_pdf_x_and_pdf_ua_validators', () => {
  const doc = openDocument();
  try {
    assert.equal(typeof doc.validatePdfX, 'function');
    assert.equal(typeof doc.validatePdfUA, 'function');
  } finally {
    doc.close();
  }
});

test('test_pdf_x_validation_returns_a_report_at_each_level', () => {
  const doc = openDocument();
  try {
    for (const level of ['1a_2001', '3_2002', '4']) assertReport(doc.validatePdfX(level));
    assertReport(doc.validatePdfX());
    assert.throws(() => doc.validatePdfX('5'), RangeError);
  } finally {
    doc.close();
  }
});

test('test_pdf_ua_validation_returns_a_report_at_each_level', () => {
  const doc = openDocument();
  try {
    for (const level of ['ua1', 'ua2']) {
      const report = doc.validatePdfUA(level);
      assertReport(report);
      assert.equal(report.accessible, report.compliant);
      assert.equal(typeof report.stats.pages, 'number');
    }
    // An untagged page is not accessible.
    assert.equal(doc.validatePdfUA().compliant, false);
    assert.throws(() => doc.validatePdfUA('ua3'), RangeError);
  } finally {
    doc.close();
  }
});

test('test_the_compliance_manager_validates_pdf_x_and_pdf_ua_through_the_document', async () => {
  const doc = openDocument();
  try {
    const manager = new ComplianceManager(doc);
    const x = await manager.validatePdfX(PdfXLevel.X4);
    assert.equal(typeof x.isCompliant, 'boolean');
    assert.ok(Array.isArray(x.issues));
    const ua = await manager.validatePdfUA(PdfUALevel.UA1);
    assert.equal(ua.isCompliant, false);
    assert.ok(ua.issues.length > 0);
    // A PDF/X level the validator does not check is refused, not passed.
    await assert.rejects(manager.validatePdfX(PdfXLevel.X1a2003));
  } finally {
    doc.close();
  }
});

test('test_the_compliance_manager_takes_yearless_pdf_x_levels', async () => {
  const doc = openDocument();
  try {
    for (const level of ['1a', '3', PdfXLevel.X1a, PdfXLevel.X3]) {
      const result = await new ComplianceManager(doc).validatePdfX(level);
      assert.equal(typeof result.isCompliant, 'boolean', String(level));
    }
  } finally {
    doc.close();
  }
});

test('test_a_pdf_x_report_lists_its_warnings_and_the_rules_it_did_not_check', () => {
  const doc = openDocument();
  try {
    const report = doc.validatePdfX('4');
    assert.ok(Array.isArray(report.uncheckedRules));
    for (const rule of report.uncheckedRules) assert.equal(typeof rule, 'string');
    assert.ok(report.uncheckedRules.length > 0, 'a PDF/X check leaves some rules unchecked');
  } finally {
    doc.close();
  }
});
