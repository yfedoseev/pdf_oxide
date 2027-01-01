// Core functional test-parity suite (WASM / Node) — mirrors the shared
// cross-language spec (docs/releases/plans/v0.3.61/core-test-parity-spec.md)
// with the idiomatic wasm-bindgen API. Every binding asserts the same
// behaviors.
//
// The WASM package (pdf_oxide.js + .wasm) is produced by wasm-pack in CI and
// is gitignored. If it has not been built, the whole suite self-skips rather
// than failing — matching the graceful-degradation contract used elsewhere.
import assert from 'node:assert';
import { describe, it, before } from 'node:test';
import { readFileSync } from 'node:fs';

let WasmPdfDocument;
let WasmPdf;
let splitByBookmarks;
let available = false;

before(async () => {
  try {
    const mod = await import('./pdf_oxide.js');
    WasmPdfDocument = mod.WasmPdfDocument;
    WasmPdf = mod.WasmPdf;
    splitByBookmarks = mod.splitByBookmarks;
    available = typeof WasmPdfDocument === 'function' && typeof WasmPdf === 'function';
  } catch {
    available = false;
  }
});

function makeBytes() {
  const pdf = WasmPdf.fromText(
    'Core parity across all bindings.\nSecond line of text.',
    'Core Parity',
    'pdf_oxide',
  );
  return pdf.toBytes();
}

function open() {
  return new WasmPdfDocument(makeBytes());
}

const FIXTURES = new URL('../../tests/fixtures/', import.meta.url);

function fixture(name) {
  return new Uint8Array(readFileSync(new URL(name, FIXTURES)));
}

function der(name) {
  const body = readFileSync(new URL(name, FIXTURES), 'ascii')
    .split('\n')
    .filter((line) => !line.startsWith('-----'))
    .join('');
  return new Uint8Array(Buffer.from(body, 'base64'));
}

function firstPageText(doc) {
  try {
    return doc.extractText(0);
  } catch {
    return '';
  }
}

describe('viewer settings, open action and certificate authentication (WASM)', () => {
  it('viewerSettings reads the catalog entries', (t) => {
    if (!available) return t.skip('wasm package not built');
    const s = new WasmPdfDocument(fixture('viewer_settings_open_action.pdf')).viewerSettings();
    assert.strictEqual(s.page_mode, 'UseOutlines');
    assert.strictEqual(s.page_layout, 'TwoColumnLeft');
    assert.strictEqual(s.preferences.hide_toolbar, true);
    assert.strictEqual(s.preferences.right_to_left, true);
  });

  it('openAction is the destination the document opens at, or null', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = new WasmPdfDocument(fixture('viewer_settings_open_action.pdf'));
    assert.deepStrictEqual(doc.openAction(), {
      kind: 'destination',
      destination: { type: 'explicit', page: 0, fit: 'Fit', params: [] },
    });
    assert.strictEqual(open().openAction(), null);
  });

  it('authenticateWithCertificate opens the document with the recipient key', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = new WasmPdfDocument(fixture('certificate_encrypted.pdf'));
    assert.ok(!firstPageText(doc).includes('Recipient only'));
    assert.strictEqual(
      doc.authenticateWithCertificate(der('test_signing_cert.pem'), der('test_signing_key.pem')),
      true,
    );
    assert.ok(doc.extractText(0).includes('Recipient only'));
  });

  it('authenticateWithCertificate throws for a certificate it is not encrypted for', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = new WasmPdfDocument(fixture('certificate_encrypted.pdf'));
    assert.throws(
      () => doc.authenticateWithCertificate(
        der('other_recipient_cert.pem'), der('other_recipient_key.pem')),
      (e) => e.name === 'PdfAuthenticationError' && /certificate/.test(e.message),
    );
    assert.throws(
      () => doc.authenticateWithCertificate(
        der('test_signing_cert.pem'), der('other_recipient_key.pem')),
      (e) => e.name === 'PdfAuthenticationError',
    );
    assert.ok(!firstPageText(doc).includes('Recipient only'));
  });
});

describe('core parity (WASM)', () => {
  it('documentInfo exposes the information dictionary', (t) => {
    if (!available) return t.skip('wasm package not built');
    const info = open().documentInfo();
    assert.deepStrictEqual(Object.keys(info).sort(), [
      'author', 'creationDate', 'creator', 'keywords',
      'modificationDate', 'producer', 'subject', 'title',
    ]);
    assert.strictEqual(info.title, 'Core Parity');
  });

  it('create pdf from text → %PDF', (t) => {
    if (!available) return t.skip('wasm package not built');
    const bytes = makeBytes();
    assert.ok(bytes.length > 4);
    assert.strictEqual(Buffer.from(bytes.subarray(0, 5)).toString('latin1'), '%PDF-');
  });

  it('open + page count == 1', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = open();
    try {
      assert.strictEqual(doc.pageCount(), 1);
    } finally {
      doc.free();
    }
  });

  it('extract text returns a string', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = open();
    try {
      assert.strictEqual(typeof doc.extractText(0), 'string');
    } finally {
      doc.free();
    }
  });

  it('convert markdown / html / plain return strings', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = open();
    try {
      assert.strictEqual(typeof doc.toMarkdown(0), 'string');
      assert.strictEqual(typeof doc.toHtml(0), 'string');
      assert.strictEqual(typeof doc.toPlainText(0), 'string');
    } finally {
      doc.free();
    }
  });

  it('search returns results without throwing', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = open();
    try {
      const res = doc.search('parity', true);
      assert.ok(res !== undefined && res !== null);
    } finally {
      doc.free();
    }
  });

  it('structured extraction works', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = open();
    try {
      assert.strictEqual(typeof doc.extractStructured(0), 'string');
    } finally {
      doc.free();
    }
  });

  it('exposes the PDF version', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = open();
    try {
      const v = doc.version();
      assert.deepStrictEqual(Object.keys(v).sort(), ['major', 'minor']);
      assert.ok(v.major >= 1);
      assert.strictEqual(typeof v.minor, 'number');
    } finally {
      doc.free();
    }
  });

  // The shared contract: encryption is discoverable, a password has a dedicated
  // entry, and a password that is not accepted is an error, never a silent open.
  it('reports encryption and opens a protected file with a dedicated entry', (t) => {
    if (!available) return t.skip('wasm package not built');
    const plain = open();
    const source = open();
    try {
      assert.strictEqual(plain.isEncrypted(), false);
      const protectedBytes = source.saveEncryptedToBytes('user-pw');
      const unlocked = WasmPdfDocument.openWithPassword(protectedBytes, 'user-pw');
      try {
        assert.ok(unlocked.pageCount() >= 1);
        assert.strictEqual(unlocked.isEncrypted(), true);
      } finally {
        unlocked.free();
      }
      assert.throws(
        () => WasmPdfDocument.openWithPassword(protectedBytes, 'wrong'),
        /Authentication failed/,
      );
      assert.throws(() => new WasmPdfDocument(protectedBytes, 'wrong'), /Authentication failed/);
      const viaConstructor = new WasmPdfDocument(protectedBytes, 'user-pw');
      try {
        assert.ok(viaConstructor.pageCount() >= 1);
      } finally {
        viaConstructor.free();
      }
    } finally {
      plain.free();
      source.free();
    }
  });

  it('extractStructuredJson is extractStructured under the contract name', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = open();
    try {
      assert.deepStrictEqual(
        JSON.parse(doc.extractStructuredJson(0)),
        JSON.parse(doc.extractStructured(0)),
      );
    } finally {
      doc.free();
    }
  });

  // Each split part comes back as a Uint8Array, like every other
  // byte-returning call, not a plain number array (which took several
  // hundred MB of heap for a large PDF).
  it('splitByBookmarks returns each part as a Uint8Array', (t) => {
    if (!available) return t.skip('wasm package not built');
    const objs = [
      '<< /Type /Catalog /Pages 2 0 R /Outlines 5 0 R >>',
      '<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>',
      '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>',
      '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>',
      '<< /Type /Outlines /First 6 0 R /Last 7 0 R /Count 2 >>',
      '<< /Title (One) /Parent 5 0 R /Next 7 0 R /Dest [3 0 R /Fit] >>',
      '<< /Title (Two) /Parent 5 0 R /Prev 6 0 R /Dest [4 0 R /Fit] >>',
    ];
    let s = '%PDF-1.7\n';
    const offsets = [];
    objs.forEach((o, i) => {
      offsets.push(s.length);
      s += `${i + 1} 0 obj\n${o}\nendobj\n`;
    });
    const xref = s.length;
    s += `xref\n0 ${objs.length + 1}\n0000000000 65535 f \n`;
    for (const o of offsets) s += `${String(o).padStart(10, '0')} 00000 n \n`;
    s += `trailer\n<< /Size ${objs.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
    const parts = splitByBookmarks(new TextEncoder().encode(s), undefined, false, 0, false);
    assert.strictEqual(parts.length, 2);
    for (const [, bytes] of parts) assert.ok(bytes instanceof Uint8Array);
  });

  // Errors are Error objects, with a message and a stack, not bare strings.
  it('throws an Error object for an invalid PDF', (t) => {
    if (!available) return t.skip('wasm package not built');
    assert.throws(
      () => new WasmPdfDocument(new TextEncoder().encode('not a pdf')),
      (e) => e instanceof Error && typeof e.message === 'string' && e.message.length > 0,
    );
  });

  // A region erased on a page stays erased when a page edit re-reads the
  // document, and a region the editor refuses is not left behind to fail the
  // next edit.
  it('an erased region survives a page edit', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = open();
    try {
      doc.eraseRegion(0, 0, 0, 612, 792);
      assert.strictEqual(doc.extractText(0).trim(), '');
      doc.mergeFrom(makeBytes());
      assert.strictEqual(doc.pageCount(), 2);
      assert.strictEqual(doc.extractText(0).trim(), '');
      assert.notStrictEqual(doc.extractText(1).trim(), '');
    } finally {
      doc.free();
    }
  });

  it('a refused erase leaves no mark that fails a later page edit', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = open();
    try {
      assert.throws(() => doc.eraseRegion(5, 0, 0, 10, 10));
      doc.mergeFrom(makeBytes());
      assert.strictEqual(doc.pageCount(), 2);
    } finally {
      doc.free();
    }
  });
});

describe('handles and errors (WASM)', () => {
  // The shared contract: close is idempotent, and a closed handle throws one
  // "handle is closed" error, from the document and from a region made from it.
  it('close is idempotent and a closed document throws', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = open();
    const region = doc.within(0, [0, 0, 612, 792]);
    doc.close();
    doc.close();
    assert.throws(() => doc.pageCount(), (e) => /handle is closed/.test(e.message) && e.op === 'pageCount');
    assert.throws(() => doc.extractText(0), /handle is closed/);
    assert.throws(() => region.extractText(), /handle is closed/);
    region.free();
    doc.free();
  });

  it('close on a built PDF is idempotent and a closed PDF throws', (t) => {
    if (!available) return t.skip('wasm package not built');
    const pdf = WasmPdf.fromText('closing', undefined, undefined);
    assert.ok(pdf.toBytes().length > 0);
    pdf.close();
    pdf.close();
    assert.throws(() => pdf.toBytes(), /handle is closed/);
    pdf.free();
  });

  // Every failure carries the C ABI's code and the name of the call that failed.
  it('an error carries the C ABI code and the operation', (t) => {
    if (!available) return t.skip('wasm package not built');
    assert.throws(
      () => new WasmPdfDocument(new TextEncoder().encode('not a pdf')),
      (e) => e instanceof Error && e.code === 3 && e.op === 'constructor',
    );
    const doc = open();
    try {
      assert.throws(
        () => doc.extractText(7),
        (e) => typeof e.code === 'number' && e.code > 0 && e.op === 'extractText',
      );
      const protectedBytes = doc.saveEncryptedToBytes('user-pw');
      assert.throws(
        () => WasmPdfDocument.openWithPassword(protectedBytes, 'wrong'),
        (e) => e.code === 1 && e.op === 'openWithPassword' && e.name === 'PdfAuthenticationError',
      );
      // An argument the call refuses before reading the document is the
      // language's own argument error, with the operation and no code.
      assert.throws(
        () => doc.within(0, [1, 2]),
        (e) => e instanceof TypeError && e.op === 'within' && e.code === undefined,
      );
    } finally {
      doc.free();
    }
  });

  // Page edits are read back, however many come before the read.
  it('consecutive page edits are all read back', (t) => {
    if (!available) return t.skip('wasm package not built');
    const three = open();
    three.mergeFrom(makeBytes());
    three.mergeFrom(makeBytes());
    const doc = new WasmPdfDocument(three.saveToBytes());
    three.free();
    try {
      doc.deletePage(0);
      doc.movePage(1, 0);
      assert.strictEqual(doc.pageCount(), 2);
      assert.ok(doc.extractText(0).includes('Core parity'));
      const reopened = new WasmPdfDocument(doc.saveToBytes());
      try {
        assert.strictEqual(reopened.pageCount(), 2);
      } finally {
        reopened.free();
      }
    } finally {
      doc.free();
    }
  });
});

describe('document and page reads, conversion options, text order (WASM)', () => {
  const documentReads = {
    effectiveMetadata: 'object',
    fileIdentifier: 'array',
    optionalContent: 'null',
    documentAdditionalActions: 'array',
    signatureFieldConstraints: 'array',
    pdfExtensions: 'array',
    collectionItems: 'array',
    alternatePresentations: 'array',
    relatedFiles: 'array',
    documentJavascript: 'array',
    webCapture: 'null',
  };
  const pageReads = {
    pageXmpMetadata: 'null',
    pageThumbnail: 'null',
    pageTransition: 'object',
    pageUserUnit: 'number',
    pageTabOrder: 'string',
    pageDisplayDuration: 'number',
    pageLastModified: 'object',
    pageFontDescriptors: 'array',
    pageViewports: 'array',
    separationInfo: 'null',
    pageBoxColorInfo: 'null',
    pageAdditionalActions: 'array',
    threeD: 'array',
    richMedia: 'array',
  };
  const shape = (v) => (v === null ? 'null' : Array.isArray(v) ? 'array' : typeof v);
  const read = () => new WasmPdfDocument(fixture('read_surface.pdf'));

  it('the characters are read without /ToUnicode when asked', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = new WasmPdfDocument(fixture('to_unicode_one_letter_off.pdf'));
    const text = (...options) =>
      doc
        .extractChars(0, ...options)
        .map((c) => c.char)
        .join('');
    assert.strictEqual(text(), 'tbu');
    assert.strictEqual(text(undefined, undefined, false), 'sat');
    assert.strictEqual(text([0, 690, 612, 40], undefined, false), 'sat');
    assert.strictEqual(text([0, 0, 612, 40], undefined, false), '');
    assert.strictEqual(text(undefined, undefined, true), 'tbu');
  });

  it('every document and page read answers in its shape', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = read();
    for (const [name, want] of Object.entries(documentReads)) {
      assert.strictEqual(shape(doc[name]()), want, name);
    }
    for (const [name, want] of Object.entries(pageReads)) {
      assert.strictEqual(shape(doc[name](0)), want, name);
    }
    assert.strictEqual(doc.nameTree('Dests')[0].name, 'Intro');
    assert.strictEqual(doc.structureElementById('no-such-id'), null);
    assert.deepStrictEqual(doc.associatedFiles(), []);
    assert.strictEqual(doc.pieceInfo()[0].application, 'SyntheticApp');
    assert.deepStrictEqual(doc.pieceInfo(0), []);
    assert.throws(() => doc.nameTree('NoSuchTree'));
  });

  it('the reads round-trip the fixture values', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = read();
    assert.strictEqual(doc.effectiveMetadata().title, 'Read surface');
    assert.strictEqual(doc.pageUserUnit(0), 2);
    assert.strictEqual(doc.pageTabOrder(0), 'Structure');
  });

  it('the conversions take an options object and refuse an unknown key', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = read();
    const off = { include_artifacts: false };
    assert.ok(doc.toPlainText(0).includes('Running header'));
    assert.ok(!doc.toPlainText(0, off).includes('Running header'));
    assert.ok(!doc.toPlainTextAll(off).includes('Running header'));
    assert.ok(!doc.toHtml(0, undefined, undefined, undefined, undefined, off).includes('Running header'));
    assert.ok(!doc.toMarkdown(0, undefined, undefined, undefined, undefined, off).includes('Running header'));
    assert.throws(() => doc.toPlainText(0, { include_artefacts: false }));
  });

  it('spans and chars come in content-stream order', (t) => {
    if (!available) return t.skip('wasm package not built');
    const doc = read();
    const texts = doc.extractSpans(0, undefined, 'content_stream').map((s) => s.text);
    assert.deepStrictEqual(
      texts.filter((x) => ['tail', 'Title', 'Bo', 'dy'].includes(x)),
      ['tail', 'Title', 'Bo', 'dy'],
    );
    const seq = doc.extractChars(0, undefined, 'content_stream').map((c) => c.sequence);
    assert.deepStrictEqual(seq, [...seq].sort((a, b) => a - b));
    assert.throws(() => doc.extractChars(0, undefined, 'column_aware'));
  });

  it('chars carry the declared font metrics', (t) => {
    if (!available) return t.skip('wasm package not built');
    const chars = read().extractChars(0);
    const l = chars.find((c) => c.char === 'L');
    assert.ok(Math.abs(l.fontAscent - 0.8) < 1e-4, `${l.fontAscent}`);
    assert.ok(Math.abs(l.fontDescent + 0.2) < 1e-4, `${l.fontDescent}`);
  });
});
