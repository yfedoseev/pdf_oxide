/**
 * ComplianceManager - Canonical Compliance Manager (merged from 2 implementations)
 *
 * Consolidates:
 * - src/compliance-manager.ts ComplianceManager (validation + issue analysis + native FFI)
 * - src/managers/ocr-compliance-cache.ts ComplianceManager (validation + conversion + fixing)
 *
 * Provides complete PDF/A, PDF/X, PDF/UA compliance operations.
 */

import { EventEmitter } from 'events';
import { promises as fs } from 'fs';
import { dirname } from 'path';
import { getNative } from '../native-loader.js';
import { documentCall, nativeFunction } from './unavailable.js';

// =============================================================================
// Type Definitions (from root-level compliance-manager.ts)
// =============================================================================

export enum PdfALevel {
  A1a = 'PDF/A-1a',
  A1b = 'PDF/A-1b',
  A2a = 'PDF/A-2a',
  A2b = 'PDF/A-2b',
  A3a = 'PDF/A-3a',
  A3b = 'PDF/A-3b',
}

export enum PdfXLevel {
  X1a = 'PDF/X-1a',
  X1a2001 = 'PDF/X-1a:2001',
  X1a2003 = 'PDF/X-1a:2003',
  X3 = 'PDF/X-3',
  X3_2002 = 'PDF/X-3:2002',
  X3_2003 = 'PDF/X-3:2003',
  X4 = 'PDF/X-4',
}

export enum PdfUALevel {
  UA1 = 'PDF/UA-1',
  UA2 = 'PDF/UA-2',
}

export enum ComplianceIssueType {
  FontNotEmbedded = 'font_not_embedded',
  InvalidColorSpace = 'invalid_color_space',
  MissingAltText = 'missing_alt_text',
  MissingLanguage = 'missing_language',
  MissingTitle = 'missing_title',
  InvalidAnnotation = 'invalid_annotation',
  MissingStructure = 'missing_structure',
  InvalidLink = 'invalid_link',
  Other = 'other',
}

export enum IssueSeverity {
  Error = 'error',
  Warning = 'warning',
  Info = 'info',
}

export interface ComplianceIssue {
  type: ComplianceIssueType;
  severity: IssueSeverity;
  message: string;
  pageIndex?: number;
}

export interface ComplianceValidationResult {
  isCompliant: boolean;
  level: string;
  issues: ComplianceIssue[];
  validationTime: number;
}

/** 'PDF/A-2b' (the enum value) or '2b' as the document's short level, '2b'. */
function shortPdfALevel(level: string): string {
  return String(level)
    .replace(/^PDF\/A-/i, '')
    .toLowerCase();
}

/**
 * 'PDF/X-4' (the enum value) or '4' as the document's short level, '4'
 * ('1a' and '3' name PDF/X-1a and PDF/X-3 without their year). The
 * validator checks PDF/X-1a:2001, PDF/X-3:2002 and PDF/X-4; a part named
 * without its year is the one edition it checks. A level it does not check
 * (the 2003 editions) is refused: validating another level and reporting it
 * as this one would be a wrong answer.
 */
function shortPdfXLevel(level: string): string {
  const short: Record<string, string> = {
    [PdfXLevel.X1a]: '1a_2001',
    [PdfXLevel.X1a2001]: '1a_2001',
    [PdfXLevel.X3]: '3_2002',
    [PdfXLevel.X3_2002]: '3_2002',
    [PdfXLevel.X4]: '4',
    '1a': '1a_2001',
    '3': '3_2002',
  };
  const name = String(level);
  if (name in short) return short[name] as string;
  if (['1a_2001', '3_2002', '4'].includes(name)) return name;
  throw new RangeError(`PDF/X level "${name}" is not checked by the validator`);
}

/** 'PDF/UA-1' (the enum value) or 'ua1' as the document's short level, 'ua1'. */
function shortPdfUALevel(level: string): string {
  return String(level)
    .replace(/^PDF\/UA-/i, 'ua')
    .toLowerCase();
}

/**
 * Reads a document validator's answer: a bare verdict, or the
 * `{ compliant, errors, warnings }` report the document returns. Any other
 * shape is an error — an object that merely exists is not a pass.
 */
function readVerdict(answer: unknown): { isCompliant: boolean; issues: ComplianceIssue[] } {
  if (typeof answer === 'boolean') return { isCompliant: answer, issues: [] };
  const report = answer as { compliant?: unknown; errors?: unknown; warnings?: unknown } | null;
  if (report && typeof report === 'object' && typeof report.compliant === 'boolean') {
    const asIssues = (messages: unknown, severity: IssueSeverity): ComplianceIssue[] =>
      Array.isArray(messages)
        ? messages.map((message) => ({
            type: ComplianceIssueType.Other,
            severity,
            message: String(message),
          }))
        : [];
    return {
      isCompliant: report.compliant,
      issues: [
        ...asIssues(report.errors, IssueSeverity.Error),
        ...asIssues(report.warnings, IssueSeverity.Warning),
      ],
    };
  }
  throw new Error('Validator returned neither a verdict nor a compliance report');
}

// Types from managers version
export interface ComplianceResult {
  type: string;
  valid: boolean;
  issues: string[];
  severity: string;
}

// =============================================================================
// Canonical ComplianceManager
// =============================================================================

export class ComplianceManager extends EventEmitter {
  private document: any;
  private resultCache = new Map<string, any>();
  private maxCacheSize = 100;
  private native: any;

  constructor(document: any) {
    super();
    this.document = document;
    this.native = getNative();
  }

  // ===========================================================================
  // Validation (from root-level with native FFI)
  // ===========================================================================

  async validatePdfA(
    level: PdfALevel | string = PdfALevel.A1b
  ): Promise<ComplianceValidationResult> {
    const cacheKey = `compliance:pdfa:${level}`;
    if (this.resultCache.has(cacheKey)) return this.resultCache.get(cacheKey);

    // A check that cannot run, or fails, is an error, never a pass: a
    // validator that reports success without checking turns an open question
    // into a false assurance.
    let isCompliant: boolean;
    let issues: ComplianceIssue[] = [];
    let validationTime = 0;

    if (this.native?.validate_pdf_a) {
      const nativeResult = this.native.validate_pdf_a(level);
      isCompliant = nativeResult.is_compliant ?? false;
      validationTime = nativeResult.validation_time ?? 0;
      if (nativeResult.issues_json) {
        issues = JSON.parse(nativeResult.issues_json);
      }
    } else if (this.document?.validatePdfA) {
      ({ isCompliant, issues } = readVerdict(
        await this.document.validatePdfA(shortPdfALevel(level))
      ));
    } else {
      throw new Error('PDF/A validation is not available: no validator is reachable');
    }

    const result: ComplianceValidationResult = {
      isCompliant,
      level: typeof level === 'string' ? level : level,
      issues,
      validationTime,
    };
    this.setCached(cacheKey, result);
    this.emit('pdfAValidated', { level, isCompliant, issueCount: issues.length });
    return result;
  }

  async validatePdfX(
    level: PdfXLevel | string = PdfXLevel.X1a
  ): Promise<ComplianceValidationResult> {
    const cacheKey = `compliance:pdfx:${level}`;
    if (this.resultCache.has(cacheKey)) return this.resultCache.get(cacheKey);

    // A check that cannot run, or fails, is an error, never a pass: a
    // validator that reports success without checking turns an open question
    // into a false assurance.
    let isCompliant: boolean;
    let issues: ComplianceIssue[] = [];
    let validationTime = 0;

    if (this.native?.validate_pdf_x) {
      const nativeResult = this.native.validate_pdf_x(level);
      isCompliant = nativeResult.is_compliant ?? false;
      validationTime = nativeResult.validation_time ?? 0;
      if (nativeResult.issues_json) {
        issues = JSON.parse(nativeResult.issues_json);
      }
    } else if (this.document?.validatePdfX) {
      ({ isCompliant, issues } = readVerdict(
        await this.document.validatePdfX(shortPdfXLevel(level))
      ));
    } else {
      throw new Error('PDF/X validation is not available: no validator is reachable');
    }

    const result: ComplianceValidationResult = {
      isCompliant,
      level: typeof level === 'string' ? level : level,
      issues,
      validationTime,
    };
    this.setCached(cacheKey, result);
    this.emit('pdfXValidated', { level, isCompliant, issueCount: issues.length });
    return result;
  }

  async validatePdfUA(
    level: PdfUALevel | string = PdfUALevel.UA1
  ): Promise<ComplianceValidationResult> {
    const cacheKey = `compliance:pdfua:${level}`;
    if (this.resultCache.has(cacheKey)) return this.resultCache.get(cacheKey);

    // A check that cannot run, or fails, is an error, never a pass.
    let isCompliant: boolean;
    let issues: ComplianceIssue[] = [];
    let validationTime = 0;

    if (this.native?.validate_pdf_ua) {
      const nativeResult = this.native.validate_pdf_ua(level);
      isCompliant = nativeResult.is_compliant ?? false;
      validationTime = nativeResult.validation_time ?? 0;
      if (nativeResult.issues_json) {
        issues = JSON.parse(nativeResult.issues_json);
      }
    } else if (this.document?.validatePdfUA) {
      ({ isCompliant, issues } = readVerdict(
        await this.document.validatePdfUA(shortPdfUALevel(level))
      ));
    } else {
      throw new Error('PDF/UA validation is not available: no validator is reachable');
    }

    const result: ComplianceValidationResult = {
      isCompliant,
      level: typeof level === 'string' ? level : level,
      issues,
      validationTime,
    };
    this.setCached(cacheKey, result);
    this.emit('pdfUAValidated', { level, isCompliant, issueCount: issues.length });
    return result;
  }

  // ===========================================================================
  // Issue Analysis (from root-level)
  // ===========================================================================

  async getAllIssues(): Promise<ComplianceIssue[]> {
    const cacheKey = 'compliance:all_issues';
    if (this.resultCache.has(cacheKey)) return this.resultCache.get(cacheKey);
    const issues: ComplianceIssue[] = JSON.parse(
      nativeFunction(this.native, 'compliance_get_all_issues', 'ComplianceManager.getAllIssues')()
    );
    this.setCached(cacheKey, issues);
    this.emit('issuesRetrieved', { count: issues.length });
    return issues;
  }

  async getIssuesOfType(type: ComplianceIssueType): Promise<ComplianceIssue[]> {
    const allIssues = await this.getAllIssues();
    return allIssues.filter((issue) => issue.type === type);
  }

  async getIssueCount(): Promise<number> {
    return (await this.getAllIssues()).length;
  }
  async getErrorCount(): Promise<number> {
    return (await this.getAllIssues()).filter((i) => i.severity === IssueSeverity.Error).length;
  }
  async getWarningCount(): Promise<number> {
    return (await this.getAllIssues()).filter((i) => i.severity === IssueSeverity.Warning).length;
  }

  // ===========================================================================
  // Conversion & Fixing (from managers version)
  // ===========================================================================

  async convertToPdfA(level: string = '1b'): Promise<boolean> {
    try {
      const result = await documentCall(
        this.document,
        'convertToPdfA',
        'ComplianceManager.convertToPdfA',
        level
      );
      this.resultCache.delete(`compliance:pdfa:${level}`);
      this.emit('conversion-complete', { type: 'PDF/A', level, success: result });
      return !!result;
    } catch (error) {
      this.emit('error', error);
      throw error;
    }
  }

  async convertToPdfUA(): Promise<boolean> {
    try {
      const result = await documentCall(
        this.document,
        'convertToPdfUA',
        'ComplianceManager.convertToPdfUA'
      );
      this.resultCache.delete('compliance:pdfua:');
      this.emit('conversion-complete', { type: 'PDF/UA', success: result });
      return !!result;
    } catch (error) {
      this.emit('error', error);
      throw error;
    }
  }

  async getComplianceReport(complianceType: string = 'all'): Promise<string> {
    try {
      return await documentCall(
        this.document,
        'getComplianceReport',
        'ComplianceManager.getComplianceReport',
        complianceType
      );
    } catch (error) {
      this.emit('error', error);
      throw error;
    }
  }

  async checkFontEmbedding(): Promise<boolean> {
    const cacheKey = 'compliance:fonts_embedded';
    if (this.resultCache.has(cacheKey)) return this.resultCache.get(cacheKey);
    const result = this.document?.checkFontEmbedding
      ? await this.document.checkFontEmbedding()
      : nativeFunction(
          this.native,
          'compliance_has_embedded_fonts',
          'ComplianceManager.checkFontEmbedding'
        )();
    this.setCached(cacheKey, result);
    return result;
  }

  /** @deprecated Use checkFontEmbedding() instead */
  async hasFontsEmbedded(): Promise<boolean> {
    return this.checkFontEmbedding();
  }

  async checkColorSpace(): Promise<boolean> {
    const cacheKey = 'compliance:valid_color_space';
    if (this.resultCache.has(cacheKey)) return this.resultCache.get(cacheKey);
    const result = this.document?.checkColorSpace
      ? await this.document.checkColorSpace()
      : nativeFunction(
          this.native,
          'compliance_has_valid_color_space',
          'ComplianceManager.checkColorSpace'
        )();
    this.setCached(cacheKey, result);
    return result;
  }

  /** @deprecated Use checkColorSpace() instead */
  async hasValidColorSpace(): Promise<boolean> {
    return this.checkColorSpace();
  }

  async checkTaggedContent(): Promise<boolean> {
    try {
      return await documentCall(
        this.document,
        'checkTaggedContent',
        'ComplianceManager.checkTaggedContent'
      );
    } catch (error) {
      this.emit('error', error);
      throw error;
    }
  }

  async addMissingTags(): Promise<boolean> {
    try {
      const result = await documentCall(
        this.document,
        'addMissingTags',
        'ComplianceManager.addMissingTags'
      );
      this.emit('tags-added');
      return !!result;
    } catch (error) {
      this.emit('error', error);
      throw error;
    }
  }

  async fixFontIssues(): Promise<number> {
    try {
      const count = await documentCall(
        this.document,
        'fixFontIssues',
        'ComplianceManager.fixFontIssues'
      );
      this.emit('fonts-fixed', { count });
      return count;
    } catch (error) {
      this.emit('error', error);
      throw error;
    }
  }

  async fixColorIssues(): Promise<number> {
    try {
      const count = await documentCall(
        this.document,
        'fixColorIssues',
        'ComplianceManager.fixColorIssues'
      );
      this.emit('colors-fixed', { count });
      return count;
    } catch (error) {
      this.emit('error', error);
      throw error;
    }
  }

  async removeUnsupportedFeatures(): Promise<number> {
    try {
      const count = await documentCall(
        this.document,
        'removeUnsupportedFeatures',
        'ComplianceManager.removeUnsupportedFeatures'
      );
      this.emit('features-removed', { count });
      return count;
    } catch (error) {
      this.emit('error', error);
      throw error;
    }
  }

  async getComplianceIssues(): Promise<string[]> {
    try {
      const issues: string[] = [];
      const pdfA = await this.validatePdfA(PdfALevel.A1b);
      if (!pdfA.isCompliant) issues.push('PDF/A non-compliant');
      const pdfX = await this.validatePdfX(PdfXLevel.X1a);
      if (!pdfX.isCompliant) issues.push('PDF/X non-compliant');
      const pdfUA = await this.validatePdfUA(PdfUALevel.UA1);
      if (!pdfUA.isCompliant) issues.push('PDF/UA non-accessible');
      const fontEmbedded = await this.checkFontEmbedding();
      if (!fontEmbedded) issues.push('Fonts not properly embedded');
      const taggedContent = await this.checkTaggedContent();
      if (!taggedContent) issues.push('Missing proper tagging');
      this.emit('issues-analyzed', { count: issues.length });
      return issues;
    } catch (error) {
      this.emit('error', error);
      throw error;
    }
  }

  getIssueSeverity(issue: string): string {
    if (issue.includes('Font') || issue.includes('PDF/UA')) return 'critical';
    if (issue.includes('PDF/A') || issue.includes('PDF/X')) return 'high';
    if (issue.includes('tagging')) return 'medium';
    return 'low';
  }

  async createComplianceReportFile(filePath: string): Promise<boolean> {
    try {
      const report = await this.getComplianceReport('all');
      await fs.mkdir(dirname(filePath), { recursive: true });
      await fs.writeFile(filePath, report, 'utf8');
      this.emit('report-created', { filePath });
      return true;
    } catch (error) {
      this.emit('error', error);
      throw error;
    }
  }

  async getComplianceSummary(): Promise<object> {
    try {
      return {
        pdfA: await this.validatePdfA(PdfALevel.A1b),
        pdfX: await this.validatePdfX(PdfXLevel.X1a),
        pdfUA: await this.validatePdfUA(PdfUALevel.UA1),
        fontEmbedded: await this.checkFontEmbedding(),
        colorSpace: await this.checkColorSpace(),
        taggedContent: await this.checkTaggedContent(),
        issues: await this.getComplianceIssues(),
      };
    } catch (error) {
      this.emit('error', error);
      throw error;
    }
  }

  // ===========================================================================
  // Cache
  // ===========================================================================

  clearCache(): void {
    this.resultCache.clear();
    this.emit('cacheCleared');
  }

  getCacheStats(): Record<string, any> {
    return {
      cacheSize: this.resultCache.size,
      maxCacheSize: this.maxCacheSize,
      entries: Array.from(this.resultCache.keys()),
    };
  }

  destroy(): void {
    this.resultCache.clear();
    this.removeAllListeners();
  }

  private setCached(key: string, value: any): void {
    this.resultCache.set(key, value);
    if (this.resultCache.size > this.maxCacheSize) {
      const firstKey = this.resultCache.keys().next().value;
      if (firstKey !== undefined) this.resultCache.delete(firstKey);
    }
  }
}

export default ComplianceManager;
