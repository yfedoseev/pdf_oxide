import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { ParseException, PdfDocument, PdfException } from '../lib/index.js';

test('test_opening_a_non_pdf_throws_a_parse_exception', () => {
  const dir = mkdtempSync(join(tmpdir(), 'typed-err-'));
  const file = join(dir, 'not-a-pdf.pdf');
  writeFileSync(file, 'this is not a pdf');
  assert.throws(
    () => PdfDocument.open(file),
    (e) => e instanceof ParseException && e instanceof PdfException && e instanceof Error
  );
});

test('test_a_missing_file_throws_an_io_exception', async () => {
  const { IoException } = await import('../lib/index.js');
  assert.throws(
    () => PdfDocument.open(join(tmpdir(), 'no-such-dir', 'x.pdf')),
    (e) => e instanceof IoException
  );
});

test('test_errors_without_a_code_pass_through_unchanged', () => {
  assert.throws(
    () => PdfDocument.open(123),
    (e) => e instanceof Error && !(e instanceof PdfException)
  );
});

test('test_a_parse_failure_carries_the_reason_the_core_gave', () => {
  const dir = mkdtempSync(join(tmpdir(), 'typed-err-'));
  const file = join(dir, 'not-a-pdf.pdf');
  writeFileSync(file, 'this is not a pdf');
  assert.throws(
    () => PdfDocument.open(file),
    (e) => e instanceof ParseException && /\(error code 3\): \S/.test(e.message)
  );
});
