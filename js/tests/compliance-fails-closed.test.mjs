// A validation that cannot run, or fails, is an error — never "compliant".
//
// ComplianceManager defaulted isCompliant to true, set it to true when the
// validator threw, and kept it true when no validator was reachable at all.
// A conformance check that reports success without checking converts an open
// question into a false assurance, so each of those now rejects.

import assert from 'node:assert/strict';
import { test } from 'node:test';

let ComplianceManager;
try {
  ({ ComplianceManager } = await import('../lib/managers/compliance-manager.js'));
} catch {
  console.log('skip: ../lib/managers/compliance-manager.js not built');
}

const maybe = (name, fn) => test(name, { skip: !ComplianceManager }, fn);

/// A manager whose native module is absent, over the given document.
function manager(document) {
  const m = new ComplianceManager(document);
  m.native = null;
  return m;
}

maybe('no reachable validator rejects instead of passing', async () => {
  const m = manager({});
  await assert.rejects(() => m.validatePdfA('1b'), /not available/);
  await assert.rejects(() => m.validatePdfX('1a'), /not available/);
  await assert.rejects(() => m.validatePdfUA(), /not available/);
});

maybe('a validator that throws rejects instead of passing', async () => {
  const boom = async () => {
    throw new Error('boom');
  };
  const m = manager({ validatePdfA: boom, validatePdfX: boom, validatePdfUA: boom });
  await assert.rejects(() => m.validatePdfA('1b'), /boom/);
  await assert.rejects(() => m.validatePdfX('1a'), /boom/);
  await assert.rejects(() => m.validatePdfUA(), /boom/);
});

maybe('a validator that answers is reported as it answered', async () => {
  const m = manager({ validatePdfA: async () => false, validatePdfUA: async () => true });
  assert.equal((await m.validatePdfA('1b')).isCompliant, false);
  assert.equal((await m.validatePdfUA()).isCompliant, true);
});

maybe('a compliance report is read by its verdict, not by being an object', async () => {
  const failing = { compliant: false, errors: ['font not embedded'], warnings: ['w'] };
  const m = manager({ validatePdfA: async () => failing });
  const result = await m.validatePdfA('1b');
  assert.equal(result.isCompliant, false);
  assert.deepEqual(
    result.issues.map((i) => [i.severity, i.message]),
    [
      ['error', 'font not embedded'],
      ['warning', 'w'],
    ]
  );
  const passing = manager({
    validatePdfA: async () => ({ compliant: true, errors: [], warnings: [] }),
  });
  assert.equal((await passing.validatePdfA('1b')).isCompliant, true);
});

maybe('an answer that is neither a verdict nor a report rejects', async () => {
  const m = manager({ validatePdfA: async () => ({}) });
  await assert.rejects(() => m.validatePdfA('1b'), /neither a verdict nor/);
});

maybe('a real document that is not PDF/A is reported non-compliant', async () => {
  const { Pdf, PdfDocument } = await import('../lib/index.js');
  const { mkdtempSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const file = join(mkdtempSync(join(tmpdir(), 'compliance-')), 'plain.pdf');
  Pdf.fromText('plain text, no PDF/A metadata').save(file);
  const doc = PdfDocument.open(file);
  try {
    const result = await manager(doc).validatePdfA('1b');
    assert.equal(result.isCompliant, false);
    assert.ok(result.issues.length > 0);
  } finally {
    doc.close();
  }
});

maybe(
  'the default level and every PdfALevel value reach the document as its short level',
  async () => {
    const { PdfALevel } = await import('../lib/managers/compliance-manager.js');
    const levels = [];
    const m = manager({
      validatePdfA: async (level) => {
        levels.push(level);
        return { compliant: true, errors: [], warnings: [] };
      },
    });
    await m.validatePdfA();
    for (const level of Object.values(PdfALevel)) await m.validatePdfA(level);
    // PDF/A-1b is the default, so its second request is answered from the cache.
    assert.deepEqual(levels, ['1b', '1a', '2a', '2b', '3a', '3b']);
  }
);

maybe('a real document accepts the manager default level', async () => {
  const { Pdf, PdfDocument } = await import('../lib/index.js');
  const { mkdtempSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const file = join(mkdtempSync(join(tmpdir(), 'compliance-')), 'plain.pdf');
  Pdf.fromText('plain').save(file);
  const doc = PdfDocument.open(file);
  try {
    assert.equal((await manager(doc).validatePdfA()).isCompliant, false);
  } finally {
    doc.close();
  }
});
