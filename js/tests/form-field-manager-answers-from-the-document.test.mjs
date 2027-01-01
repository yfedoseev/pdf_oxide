// What the manager says comes from the document; what the package cannot say
// or do throws UnsupportedFeatureException, and changes nothing.
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { UnsupportedFeatureException } from '../lib/errors.js';
import { DocumentEditor, PdfDocument } from '../lib/index.js';
import { FormFieldManager, FormFieldType } from '../lib/managers/index.js';

const FORM = fileURLToPath(new URL('../../tests/fixtures/forms_annotations.pdf', import.meta.url));
const RECORD = { name: 'Name', type: 'Text', value: 'Ada', readonly: false, required: false };
const NAME = {
  ...RECORD,
  fieldName: 'Name',
  fieldType: 'Text',
  currentValue: 'Ada',
  isReadOnly: false,
  isRequired: false,
};

async function assertUnsupported(manager, calls) {
  for (const [method, ...args] of calls) {
    await assert.rejects(
      async () => manager[method](...args),
      UnsupportedFeatureException,
      `${manager.constructor.name}.${method}`
    );
  }
}

test('test_form_reads_are_those_of_the_document', async (t) => {
  const doc = PdfDocument.open(FORM);
  t.after(() => doc.close());
  const form = new FormFieldManager(doc);
  assert.deepEqual(await form.getAllFields(), [NAME]);
  assert.deepEqual(await form.getField('Name'), NAME);
  assert.equal(await form.getField('Nobody'), undefined);
  assert.deepEqual(await form.getFieldsOfType(FormFieldType.Text), [NAME]);
  assert.deepEqual(await form.getFieldsOfType(FormFieldType.Choice), []);
  await assertUnsupported(form, [['getFieldsOfType', FormFieldType.CheckBox]]);
  assert.equal(await form.getFieldValue('Name'), 'Ada');
  assert.deepEqual(await form.getBatchValues(['Name', 'Nobody']), { Name: 'Ada' });
  assert.equal(await form.getFieldCount(), 1);
  assert.equal(await form.hasForm(), true);
  assert.equal(await form.isFieldReadonly('Name'), false);
  assert.equal(await form.isFieldRequired('Name'), false);
  await assert.rejects(form.isFieldRequired('Nobody'), {
    message: 'the document has no form field named Nobody',
  });
  assert.deepEqual(await form.getFormStatistics(), {
    total_fields: 1,
    required_fields: 0,
    readonly_fields: 0,
  });
});

test('test_form_edits_reach_the_saved_file', async (t) => {
  const editor = DocumentEditor.open(FORM);
  t.after(() => editor.close());
  assert.equal(await new FormFieldManager(editor).batchSetValues({ Name: 'Grace' }), 1);
  const saved = PdfDocument.openFromBuffer(editor.saveToBytes());
  t.after(() => saved.close());
  assert.deepEqual(await new FormFieldManager(saved).getAllFields(), [
    { ...NAME, value: 'Grace', currentValue: 'Grace' },
  ]);
});

test('test_a_form_is_flattened_in_the_saved_file', async (t) => {
  const editor = DocumentEditor.open(FORM);
  t.after(() => editor.close());
  await new FormFieldManager(editor).flattenForm();
  const saved = PdfDocument.openFromBuffer(editor.saveToBytes());
  t.after(() => saved.close());
  assert.equal(await new FormFieldManager(saved).hasForm(), false);
});

test('test_exported_form_data_fills_the_form_again', async (t) => {
  const editor = DocumentEditor.open(FORM);
  t.after(() => editor.close());
  editor.setFormFieldValue('Name', 'Grace');
  const filled = PdfDocument.openFromBuffer(editor.saveToBytes());
  t.after(() => filled.close());
  for (const [format, read] of [
    [0, 'importFdfBytes'],
    [1, 'importXfdfBytes'],
  ]) {
    const data = await new FormFieldManager(filled).exportFormDataBytes(format);
    const blank = DocumentEditor.open(FORM);
    t.after(() => blank.close());
    blank[read](data);
    const saved = PdfDocument.openFromBuffer(blank.saveToBytes());
    t.after(() => saved.close());
    assert.deepEqual(saved.getFormFields(), [{ ...RECORD, value: 'Grace' }]);
  }
  assert.throws(() => filled.exportFormData('json'), {
    message: "form data is 'fdf' or 'xfdf', not json",
  });
});

test('test_form_data_is_written_to_the_named_file', async (t) => {
  const doc = PdfDocument.open(FORM);
  const dir = mkdtempSync(join(tmpdir(), 'form-data-'));
  t.after(() => {
    doc.close();
    rmSync(dir, { recursive: true });
  });
  const form = new FormFieldManager(doc);
  const events = [];
  for (const name of ['formDataExported', 'formDataExportedToBytes']) {
    form.on(name, (...args) => events.push([name, ...args]));
  }
  const file = join(dir, 'form.xfdf');
  assert.equal(await form.exportFormData(file, 1), 1);
  assert.deepEqual(readFileSync(file), await form.exportFormDataBytes(1));
  assert.deepEqual(events, [
    ['formDataExported', file, 1],
    ['formDataExportedToBytes', 1],
  ]);
});

test('test_a_form_edit_that_cannot_be_made_is_refused', async (t) => {
  const doc = PdfDocument.open(FORM);
  t.after(() => doc.close());
  const form = new FormFieldManager(doc);
  const events = [];
  form.emit = (name) => events.push(name);
  await assertUnsupported(form, [
    ['setFieldValue', 'Name', 'x'],
    ['batchSetValues', { Name: 'x' }],
    ['flattenForm'],
    ['createField', { fieldName: 'f' }],
    ['removeField', 'Name'],
    ['resetForm'],
    ['resetAllFields'],
    ['getFormAcroform'],
    ['exportFormData', 'unused.json', 2],
    ['exportFormDataBytes', 2],
    ['getFieldDefaultValue', 'Name'],
    ['setFieldDefaultValue', 'Name', 'x'],
    ['getFieldFlags', 'Name'],
    ['setFieldFlags', 'Name', 1],
    ['getFieldTooltip', 'Name'],
    ['setFieldTooltip', 'Name', 'x'],
    ['getFieldAlternateName', 'Name'],
    ['setFieldAlternateName', 'Name', 'x'],
    ['setFieldReadonly', 'Name', true],
    ['setFieldRequired', 'Name', true],
    ['getFieldBackgroundColor', 'Name'],
    ['setFieldBackgroundColor', 'Name', 1, 2, 3],
    ['getFieldTextColor', 'Name'],
    ['setFieldTextColor', 'Name', 1, 2, 3],
    ['validateField', 'Name'],
  ]);
  assert.deepEqual(events, []);
});

test('test_a_form_that_cannot_be_read_is_not_an_empty_one', async () => {
  const failing = {
    getFormFields() {
      throw new Error('damaged');
    },
  };
  await assert.rejects(new FormFieldManager(failing).hasForm(), { message: 'damaged' });
  await assertUnsupported(new FormFieldManager({}), [['getAllFields'], ['hasForm']]);
});

test('test_of_two_fields_with_one_name_the_first_counts', async () => {
  const doc = { getFormFields: () => [RECORD, { ...RECORD, value: 'Grace' }] };
  const form = new FormFieldManager(doc);
  assert.equal(await form.getFieldValue('Name'), 'Ada');
  assert.deepEqual(await form.getBatchValues(['Name']), { Name: 'Ada' });
});
