/**
 * The form fields of a document, and the edits a `DocumentEditor` can make to
 * them.
 */

import { EventEmitter } from 'events';
import { writeFile } from 'fs/promises';

import { documentCall, unavailable } from './managers/unavailable.js';

/**
 * The kinds of field. The library names the four of ISO 32000-1:2008, 12.7.4:
 * `Button`, `Text`, `Choice` and `Signature`. Asking for one of the others
 * throws, as it does not tell them apart.
 */
export enum FormFieldType {
  Text = 'Text',
  CheckBox = 'CheckBox',
  RadioButton = 'RadioButton',
  ComboBox = 'ComboBox',
  ListBox = 'ListBox',
  Button = 'Button',
  Choice = 'Choice',
  Signature = 'Signature',
  TextArea = 'TextArea',
}

const NAMED_BY_THE_LIBRARY = new Set<string>(['Button', 'Text', 'Choice', 'Signature']);

export enum FieldVisibility {
  Visible = 'Visible',
  Hidden = 'Hidden',
  PrintOnly = 'PrintOnly',
  NoView = 'NoView',
}

/** A field as `PdfDocument.getFormFields()` returns it, under these names too. */
export interface FormField {
  fieldName: string;
  fieldType: FormFieldType;
  isRequired: boolean;
  isReadOnly: boolean;
  currentValue?: string;
  /** The library does not report this, nor the three below: they are `undefined`. */
  pageIndex?: number;
  visibility: FieldVisibility;
  defaultValue?: string;
  toolTip?: string;
}

export interface FormFieldConfig {
  fieldName: string;
  fieldType?: FormFieldType;
  pageIndex?: number;
  x?: number;
  y?: number;
  width?: number;
  height?: number;
  isRequired?: boolean;
  defaultValue?: string;
}

type Rgb = [number, number, number];

/**
 * Reads need a `PdfDocument`, edits a `DocumentEditor`. An operation the given
 * object cannot do, or the library does not have, throws
 * `UnsupportedFeatureException`.
 */
export class FormFieldManager extends EventEmitter {
  private fields?: FormField[];

  constructor(private readonly document: any) {
    super();
  }

  async getAllFields(): Promise<FormField[]> {
    if (!this.fields) {
      const records: any[] = await documentCall(this.document, 'getFormFields', 'getAllFields');
      this.fields = records.map((record) => ({
        ...record,
        fieldName: record.name,
        fieldType: record.type,
        currentValue: record.value,
        isReadOnly: record.readonly,
        isRequired: record.required,
      }));
      this.emit('fieldsRetrieved', this.fields.length);
    }
    return this.fields;
  }

  async getField(fieldName: string): Promise<FormField | undefined> {
    return (await this.getAllFields()).find((field) => field.fieldName === fieldName);
  }

  async getFieldsOfType(fieldType: FormFieldType): Promise<FormField[]> {
    if (!NAMED_BY_THE_LIBRARY.has(fieldType)) {
      unavailable('getFieldsOfType', `the library does not tell ${fieldType} fields apart`);
    }
    return (await this.getAllFields()).filter((field) => field.fieldType === fieldType);
  }

  /** The field's value, or `undefined` when there is no such field. */
  async getFieldValue(fieldName: string): Promise<string | undefined> {
    return (await this.getField(fieldName))?.currentValue;
  }

  /** The values of the named fields; a name no field has is left out. */
  async getBatchValues(fieldNames: string[]): Promise<Record<string, string>> {
    const wanted = new Set(fieldNames);
    const values = new Map<string, string>();
    for (const { fieldName, currentValue } of await this.getAllFields()) {
      // Of two fields with one name the first counts, as in getField().
      if (wanted.has(fieldName) && !values.has(fieldName)) {
        values.set(fieldName, currentValue ?? '');
      }
    }
    return Object.fromEntries(values);
  }

  async getFieldCount(): Promise<number> {
    return (await this.getAllFields()).length;
  }

  async hasForm(): Promise<boolean> {
    return (await this.getFieldCount()) > 0;
  }

  async isFieldReadonly(fieldName: string): Promise<boolean> {
    return (await this.existingField(fieldName)).isReadOnly;
  }

  async isFieldRequired(fieldName: string): Promise<boolean> {
    return (await this.existingField(fieldName)).isRequired;
  }

  async getFormStatistics(): Promise<Record<string, number>> {
    const fields = await this.getAllFields();
    return {
      total_fields: fields.length,
      required_fields: fields.filter((field) => field.isRequired).length,
      readonly_fields: fields.filter((field) => field.isReadOnly).length,
    };
  }

  async setFieldValue(fieldName: string, value: string): Promise<void> {
    await documentCall(this.document, 'setFormFieldValue', 'setFieldValue', fieldName, value);
    this.fields = undefined;
    this.emit('fieldValueChanged', fieldName, value);
  }

  /**
   * Sets each value in turn and returns how many were set. When one is refused
   * this throws, and the values before it stay set.
   */
  async batchSetValues(values: Record<string, string>): Promise<number> {
    const entries = Object.entries(values);
    for (const [fieldName, value] of entries) await this.setFieldValue(fieldName, value);
    this.emit('batchValuesSet', entries.length);
    return entries.length;
  }

  async flattenForm(): Promise<void> {
    await documentCall(this.document, 'flattenForms', 'flattenForm');
    this.fields = undefined;
    this.emit('formFlattened');
  }

  /** The form's values as an FDF (`0`) or an XFDF (`1`) file. */
  async exportFormDataBytes(format = 0): Promise<Uint8Array> {
    const bytes = await this.formDataFile(format, 'exportFormDataBytes');
    this.emit('formDataExportedToBytes', format);
    return bytes;
  }

  /** Writes what `exportFormDataBytes` gives and returns the number of fields. */
  async exportFormData(filename: string, format = 0): Promise<number> {
    const bytes = await this.formDataFile(format, 'exportFormData');
    const count = await this.getFieldCount();
    await writeFile(filename, bytes);
    this.emit('formDataExported', filename, format);
    return count;
  }

  private async formDataFile(format: number, operation: string): Promise<Uint8Array> {
    const name = ['fdf', 'xfdf'][format];
    if (!name) unavailable(operation, `form data has no format ${format}`);
    return await documentCall(this.document, 'exportFormData', operation, name);
  }

  clearCache(): void {
    this.fields = undefined;
    this.emit('cacheCleared');
  }

  getCacheStats(): Record<string, any> {
    const entries = this.fields ? ['formfields:all'] : [];
    return { cacheSize: entries.length, maxCacheSize: 1, entries };
  }

  async createField(_config: FormFieldConfig): Promise<void> {
    unavailable('createField', 'fields are added while a page is built, with DocumentBuilder');
  }

  async removeField(_fieldName: string): Promise<void> {
    unsupported('removeField');
  }

  async resetForm(): Promise<void> {
    unsupported('resetForm');
  }

  async resetAllFields(): Promise<number> {
    return unsupported('resetAllFields');
  }

  async getFormAcroform(): Promise<any> {
    return unsupported('getFormAcroform');
  }

  async getFieldDefaultValue(_fieldName: string): Promise<string> {
    return unsupported('getFieldDefaultValue');
  }

  async setFieldDefaultValue(_fieldName: string, _value: string): Promise<void> {
    unsupported('setFieldDefaultValue');
  }

  async getFieldFlags(_fieldName: string): Promise<number> {
    return unsupported('getFieldFlags');
  }

  async setFieldFlags(_fieldName: string, _flags: number): Promise<void> {
    unsupported('setFieldFlags');
  }

  async getFieldTooltip(_fieldName: string): Promise<string> {
    return unsupported('getFieldTooltip');
  }

  async setFieldTooltip(_fieldName: string, _tooltip: string): Promise<void> {
    unsupported('setFieldTooltip');
  }

  async getFieldAlternateName(_fieldName: string): Promise<string> {
    return unsupported('getFieldAlternateName');
  }

  async setFieldAlternateName(_fieldName: string, _alternateName: string): Promise<void> {
    unsupported('setFieldAlternateName');
  }

  async setFieldReadonly(_fieldName: string, _readonly: boolean): Promise<void> {
    unsupported('setFieldReadonly');
  }

  async setFieldRequired(_fieldName: string, _required: boolean): Promise<void> {
    unsupported('setFieldRequired');
  }

  async getFieldBackgroundColor(_fieldName: string): Promise<Rgb | null> {
    return unsupported('getFieldBackgroundColor');
  }

  async setFieldBackgroundColor(
    _fieldName: string,
    _red: number,
    _green: number,
    _blue: number
  ): Promise<void> {
    unsupported('setFieldBackgroundColor');
  }

  async getFieldTextColor(_fieldName: string): Promise<Rgb | null> {
    return unsupported('getFieldTextColor');
  }

  async setFieldTextColor(
    _fieldName: string,
    _red: number,
    _green: number,
    _blue: number
  ): Promise<void> {
    unsupported('setFieldTextColor');
  }

  async validateField(_fieldName: string): Promise<boolean> {
    return unsupported('validateField');
  }

  private async existingField(fieldName: string): Promise<FormField> {
    const field = await this.getField(fieldName);
    if (!field) throw new Error(`the document has no form field named ${fieldName}`);
    return field;
  }
}

function unsupported(op: string): never {
  return unavailable(op, 'the Node.js package has no such operation on form fields');
}

export default FormFieldManager;
