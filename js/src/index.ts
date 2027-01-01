// SPDX-License-Identifier: MIT OR Apache-2.0
// PDF Oxide Node.js bindings - Native module loader

import { createRequire } from 'node:module';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  Align,
  AnnotationBuilder,
  ConversionOptionsBuilder,
  DocumentBuilder,
  EmbeddedFont,
  MetadataBuilder,
  PageBuilder,
  PdfBuilder,
  SearchOptionsBuilder,
  StreamingTable,
} from './builders/index';
import { DocumentEditor } from './document-editor';
import {
  AccessibilityException,
  CertificateLoadFailed,
  ComplianceException,
  EncryptionException,
  ErrorCategory,
  ErrorSeverity,
  InvalidPassword,
  InvalidStateException,
  IoException,
  mapFfiErrorCode,
  OcrException,
  OptimizationException,
  ParseException,
  PdfException,
  RedactionException,
  RenderingException,
  SearchException,
  SignatureException,
  SigningFailed,
  UnknownError,
  UnsupportedFeatureException,
  ValidationException,
  wrapAsyncMethod,
  wrapError,
  wrapMethod,
} from './errors';
import {
  AnnotationManager,
  type BatchDocument,
  BatchManager,
  type BatchOptions,
  type BatchProgress,
  type BatchResult,
  type BatchStatistics,
  createExtractionStream,
  createMetadataStream,
  createSearchStream,
  ExtractionManager,
  ExtractionStream,
  LayerManager,
  MetadataManager,
  MetadataStream,
  OutlineManager,
  RenderingManager,
  SearchManager,
  SearchStream,
  SecurityManager,
  WorkerExtractionStream,
} from './managers/index';
import { getNative } from './native-loader.js';
import type {
  Char,
  Column,
  DocumentInfo,
  EmbeddedImage,
  ImageHandle,
  Path,
  SpanCell,
  StreamingTableConfig,
  Table,
  TableMode,
  TableSpec,
  Word,
} from './types/common.js';
import { type PdfWarning, parseWarnings } from './warnings';
import type { WorkerResult, WorkerTask } from './workers/index';
import { WorkerPool, workerPool } from './workers/index';

// Create require function for CommonJS modules
const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
const require = createRequire(import.meta.url);

// Phase 4+ managers (compiled JavaScript - use require for dynamic import)
// Phase 9: Now imports from canonical consolidated managers in managers/
const {
  OcrManager,
  OcrManager: OCRManager,
  OcrDetectionMode: OCRDetectionMode,
  ComplianceManager,
  PdfALevel,
  PdfXLevel,
  PdfUALevel,
  ComplianceIssueType,
  IssueSeverity,
  SignatureManager,
  SignatureAlgorithm,
  DigestAlgorithm,
  BarcodeManager,
  BarcodeFormat,
  BarcodeErrorCorrection,
  FormFieldManager,
  FormFieldType,
  FieldVisibility,
  ResultAccessorsManager,
  ThumbnailManager,
  ThumbnailSize,
  ImageFormat,
  HybridMLManager,
  PageComplexity,
  ContentType,
  XfaManager,
  XfaFormType,
  XfaFieldType,
  CacheManager,
  EditingManager,
  AccessibilityManager,
  OptimizationManager,
  EnterpriseManager,
} = require('../lib/managers/index.js') as any;
// OcrLanguage re-exported from canonical OcrManager
const { OcrLanguage: OCRLanguage } = require('../lib/managers/ocr-manager.js') as any;

// Load native module through the one shared loader (typed errors included)
const native = getNative();

// ---------------------------------------------------------------------------
// JS wrapper classes around native loose-function exports.
//
// The binding.cc addon exports flat C functions (openDocument, extractText,
// pdfFromMarkdown, …) not N-API class constructors. These TS classes provide
// the idiomatic JS/TS API that users import. They mirror the Go binding's
// PdfDocument / PdfCreator / DocumentEditor pattern exactly — a handle-based
// lifecycle wrapping the same FFI surface.
// ---------------------------------------------------------------------------

/**
 * Options mirroring Rust's `RenderOptions` struct
 * (see `src/rendering/page_renderer.rs:41`). Used by
 * {@link PdfDocumentImpl.renderPageWithOptions}.
 */
export interface RenderOptions {
  /** Resolution (default 150). */
  dpi?: number;
  /** Output format (default PNG). */
  format?: 'png' | 'jpeg';
  /** RGBA 0..=1 tuple (default opaque white). */
  background?: [number, number, number, number];
  /** Drop background fill entirely (overrides `background`). */
  transparentBackground?: boolean;
  /** Render annotation layer (default true). */
  renderAnnotations?: boolean;
  /** JPEG quality 1..=100 (default 85). */
  jpegQuality?: number;
  /** The `/Name` of each optional-content group (layer) to leave out
   *  (ISO 32000-1 §8.11); content in a membership dictionary that resolves
   *  to one of them is left out too. The same name as the text options'. */
  excludeLayers?: string[];
}

const RENDER_OPTION_KEYS: ReadonlySet<string> = new Set([
  'dpi',
  'format',
  'background',
  'transparentBackground',
  'renderAnnotations',
  'jpegQuality',
  'excludeLayers',
]);

/**
 * Raw premultiplied RGBA8888 pixel buffer. Layout: row-major, top-left origin,
 * 4 bytes (R,G,B,A) per pixel, `data.length === width * height * 4`.
 * Alpha is premultiplied (PDF spec §11 transparency model).
 */
export interface RgbaPixmap {
  data: Buffer;
  width: number;
  height: number;
}

/**
 * Parsed Document Security Store (`/DSS`, ISO 32000-2:2020 §12.8.4.3) —
 * PAdES-B-LT offline long-term-validation material. `certs` /
 * `crls` / `ocsps` are document-level DER blobs; `vriCount` is the
 * number of per-signature `/VRI` entries.
 */
export interface DocumentSecurityStore {
  certs: Buffer[];
  crls: Buffer[];
  ocsps: Buffer[];
  vriCount: number;
}

/**
 * PAdES baseline level (ETSI EN 319 142-1). The integer mapping is
 * frozen and shared with the C ABI and every binding.
 */
export const PadesLevel = {
  /** B-B: signed attrs incl. ESS signing-certificate-v2. */
  B_B: 0,
  /** B-T: B-B + an RFC 3161 signature-time-stamp. */
  B_T: 1,
  /** B-LT: B-T + a Document Security Store (DSS/VRI). */
  B_LT: 2,
  /** B-LTA: B-LT + a document-scoped /DocTimeStamp. */
  B_LTA: 3,
} as const;
export type PadesLevelValue = (typeof PadesLevel)[keyof typeof PadesLevel];

/** Offline B-LT validation set (DER X.509 certs / CRLs / OCSPs). */
export interface RevocationMaterial {
  certs?: Buffer[];
  crls?: Buffer[];
  ocsps?: Buffer[];
}

/** Options for {@link PdfDocument.signPdfBytesPades}-class signing. */
export interface PadesSignOptions {
  /** RFC 3161 TSA URL — required for B-T/B-LT/B-LTA. */
  tsaUrl?: string;
  reason?: string;
  location?: string;
  /** B-LT revocation material embedded into the DSS. */
  revocation?: RevocationMaterial;
}

/** One planned output segment of a bookmark split. */
export interface SplitSegment {
  index: number;
  start_page: number;
  end_page: number;
  title: string | null;
  file_stem: string;
  page_label: string | null;
}

/** Options controlling a {@link PdfDocument.planSplitByBookmarks}. */
export interface SplitByBookmarksOptions {
  /** Only split at bookmarks whose title starts with this prefix. */
  titlePrefix?: string;
  /** Case-insensitive prefix match (default false). */
  ignoreCase?: boolean;
  /** 0 = all depths, 1 = top-level only (default), n = up to depth n. */
  level?: number;
  /** Emit a leading front-matter segment for pre-bookmark pages. */
  includeFrontMatter?: boolean;
}

/** A text order of `extractChars` and `getPageElements`. */
export type ReadingOrder = 'top_to_bottom' | 'column_aware' | 'structure' | 'content_stream';

/** The conversion options by their Rust `ConversionOptions` names. */
export interface ConversionOptions {
  preserve_layout?: boolean;
  detect_headings?: boolean;
  extract_tables?: boolean;
  table_mode?: 'full' | 'ruled-only' | 'off';
  include_images?: boolean;
  image_output_dir?: string | null;
  embed_images?: boolean;
  include_form_fields?: boolean;
  include_artifacts?: boolean;
  strip_running_headers_footers?: boolean;
  expand_ligatures?: boolean;
  max_image_pixels?: number | null;
  reading_order?: 'top_to_bottom' | 'column_aware' | 'structure';
}

/** A text span of `getPageElements`. */
export interface PageElement {
  type: string | null;
  text: string | null;
  x: number;
  y: number;
  width: number;
  height: number;
  pageX: number;
  pageY: number;
  pageWidth: number;
  pageHeight: number;
  /** The span's place in the content stream. */
  sequence: number;
  /** How the span's text was mapped to Unicode (ISO 32000-1 §9.10.2):
   *  `'to_unicode'`, `'encoding'`, `'predefined_cmap'`, `'embedded_cmap'`,
   *  `'actual_text'` or `'fallback'` (a glyph-index echo, not read from the
   *  file); `null` when the span's font could not be resolved. */
  provenance: string | null;
}

const READING_ORDERS: Record<ReadingOrder, number> = {
  top_to_bottom: 0,
  column_aware: 1,
  structure: 2,
  content_stream: 3,
};

/** The C ABI value of a reading order; throws on one it does not define
 *  (and, for characters, on the column and structure orders). */
function readingOrderCode(order: string | undefined, spans: boolean): number {
  if (order === undefined) return 0;
  const code = (READING_ORDERS as Record<string, number>)[order];
  if (code === undefined || (!spans && (code === 1 || code === 2))) {
    throw new RangeError(`unknown reading order '${order}'`);
  }
  return code;
}

/** The options of {@link PdfDocumentImpl.extractText}. */
export interface TextExtractionOptions {
  /** Only the text intersecting this rectangle, in PDF points. */
  region?: { x: number; y: number; width: number; height: number };
  /** Optional-content group (layer) names whose content is left out. */
  excludeLayers?: string[];
  /** Separation or DeviceN ink names whose content is left out. */
  excludeInks?: string[];
  /** Detect tables (default true; whole-page extraction only). */
  extractTables?: boolean;
  /** Include content marked as an artifact (default true; whole-page
   *  extraction only). */
  includeArtifacts?: boolean;
}

const TEXT_OPTION_KEYS: Record<keyof TextExtractionOptions, string> = {
  region: 'region',
  excludeLayers: 'exclude_layers',
  excludeInks: 'exclude_inks',
  extractTables: 'extract_tables',
  includeArtifacts: 'include_artifacts',
};

/** The C ABI's JSON for text-extraction options; an unknown key throws. */
function textOptionsJson(options: TextExtractionOptions): string {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(options)) {
    const wire = (TEXT_OPTION_KEYS as Record<string, string>)[key];
    if (wire === undefined) throw new TypeError(`unknown text extraction option '${key}'`);
    if (value === undefined) continue;
    if (key === 'region') {
      const r = value as TextExtractionOptions['region'] & object;
      out[wire] = [r.x, r.y, r.width, r.height];
    } else {
      out[wire] = value;
    }
  }
  return JSON.stringify(out);
}

class PdfDocumentImpl {
  private _handle: any;
  private _closed = false;
  /** Promise-cached mutex; single Promise ensures no race on concurrent first calls. */
  private _muPromise: Promise<import('async-mutex').Mutex> | null = null;

  constructor(handle: any) {
    if (typeof handle === 'string') {
      throw new Error(
        `PdfDocument constructor takes an internal handle, not a path. Use PdfDocument.open(${JSON.stringify(handle)}) to open a file.`
      );
    }
    if (!handle) throw new Error('Failed to open document');
    this._handle = handle;
  }

  static open(path: string): PdfDocumentImpl {
    const handle = native.openDocument(path);
    return new PdfDocumentImpl(handle);
  }

  /** Open a document from its bytes (the binding contract's `open_from_bytes`). */
  static openFromBytes(buffer: Buffer | Uint8Array): PdfDocumentImpl {
    const handle = native.openFromBuffer(buffer);
    return new PdfDocumentImpl(handle);
  }

  /** The same as {@link openFromBytes}; kept for existing callers. */
  static openFromBuffer(buffer: Buffer | Uint8Array): PdfDocumentImpl {
    return PdfDocumentImpl.openFromBytes(buffer);
  }

  /** Open a password-protected PDF with its user or owner password. A
   *  password that opens neither throws `InvalidPassword` (its `ffiCode` is
   *  the C ABI's 1). */
  static openWithPassword(path: string, password: string): PdfDocumentImpl {
    let handle;
    try {
      handle = native.openWithPassword(path, password);
    } catch (e) {
      if (e instanceof PdfException && e.ffiCode === 1) {
        const refused = new InvalidPassword(e.message);
        refused.ffiCode = e.ffiCode;
        refused.op = e.op;
        throw refused;
      }
      throw e;
    }
    return new PdfDocumentImpl(handle);
  }

  static openFromDocxBytes(buffer: Buffer | Uint8Array): PdfDocumentImpl {
    const handle = native.openFromDocxBytes(buffer);
    return new PdfDocumentImpl(handle);
  }

  static openFromPptxBytes(buffer: Buffer | Uint8Array): PdfDocumentImpl {
    const handle = native.openFromPptxBytes(buffer);
    return new PdfDocumentImpl(handle);
  }

  static openFromXlsxBytes(buffer: Buffer | Uint8Array): PdfDocumentImpl {
    const handle = native.openFromXlsxBytes(buffer);
    return new PdfDocumentImpl(handle);
  }

  private ensureOpen(): void {
    if (this._closed) throw new Error('Document is closed');
  }

  get handle(): any {
    return this._handle;
  }

  pageCount(): number {
    this.ensureOpen();
    return native.getPageCount(this._handle);
  }
  getPageCount(): number {
    return this.pageCount();
  }
  get PageCount(): number {
    return this.pageCount();
  }

  /** The text of a page. With `options`, only the text in `region`, without
   *  the content of `excludeLayers` (optional-content group names) or
   *  `excludeInks` (Separation/DeviceN ink names), or the whole page without
   *  table detection (`extractTables: false`) or without artifacts
   *  (`includeArtifacts: false`). The last two apply to whole-page extraction
   *  only: turning one off together with a region or an exclusion throws
   *  rather than being ignored. An option this method does not know throws a
   *  TypeError. */
  extractText(pageIndex: number, options?: TextExtractionOptions): string {
    this.ensureOpen();
    if (options === undefined) {
      return native.extractText(this._handle, pageIndex);
    }
    return native.extractTextWithOptions(this._handle, pageIndex, textOptionsJson(options));
  }

  /** The structured extraction of a page as the C ABI's JSON text (the
   *  binding contract's `extract_structured_json`); `JSON.parse` it. */
  extractStructuredJson(pageIndex: number): string {
    this.ensureOpen();
    return native.extractStructuredJson(this._handle, pageIndex);
  }

  /** The names of the document's optional-content groups (layers), which
   *  `extractText`'s `excludeLayers` takes. */
  getLayers(): string[] {
    this.ensureOpen();
    return JSON.parse(native.getLayersJson(this._handle));
  }

  /** The Separation and DeviceN ink names a page uses, which `extractText`'s
   *  `excludeInks` takes. */
  getPageInks(pageIndex: number): string[] {
    this.ensureOpen();
    return JSON.parse(native.getPageInksJson(this._handle, pageIndex));
  }

  /** The page label of every page, as `{page, label}` records. */
  getPageLabels(): Array<{ page: number; label: string }> {
    this.ensureOpen();
    return JSON.parse(native.getPageLabels(this._handle));
  }

  /** The document's XMP metadata fields (an empty object when it has none). */
  getXmpMetadata(): Record<string, any> {
    this.ensureOpen();
    return JSON.parse(native.getXmpMetadata(this._handle));
  }

  /** an earlier report: cheap per-page text-vs-OCR classification → JSON
   * PageClassification string (the frozen cross-binding envelope;
   * `JSON.parse` it). No OCR/rasterisation. */
  classifyPage(pageIndex: number): string {
    this.ensureOpen();
    return native.classifyPage(this._handle, pageIndex);
  }

  /** an earlier report: cheap whole-document classification → JSON
   * DocumentClassification (per-page kinds + pagesNeedingOcr). */
  classifyDocument(): string {
    this.ensureOpen();
    return native.classifyDocument(this._handle);
  }

  /** The document's structured diagnostics as the raw C ABI JSON array
   * string (`'[]'` when there are none). Prefer {@link structuredWarnings},
   * which returns records; this is for callers forwarding the wire format
   * verbatim. Non-destructive: a later call returns the same entries plus
   * any raised since. */
  structuredWarningsJson(): string {
    this.ensureOpen();
    return native.structuredWarnings(this._handle);
  }

  /** As {@link structuredWarningsJson}, but drains: the returned entries
   * are removed, so a batch pipeline can read per document without the
   * sink growing across the run. */
  takeStructuredWarningsJson(): string {
    this.ensureOpen();
    return native.takeStructuredWarnings(this._handle);
  }

  /** The document's structured diagnostics as records. Non-destructive: a
   * later call returns the same entries plus any raised since.
   *
   * `category` is a plain `string`, never a union of known tokens: the
   * underlying category set is `#[non_exhaustive]` and gains variants in
   * minor releases, so a token this version has never seen is returned
   * verbatim rather than rejected. */
  structuredWarnings(): PdfWarning[] {
    return parseWarnings(this.structuredWarningsJson());
  }

  /** As {@link structuredWarnings}, but drains: the returned entries are
   * removed, so a batch pipeline can read per document without the sink
   * growing across the run. */
  takeStructuredWarnings(): PdfWarning[] {
    return parseWarnings(this.takeStructuredWarningsJson());
  }

  /** One-shot auto text extraction — graceful native
   * fallback (never an opaque OCR error). */
  extractTextAuto(pageIndex: number): string {
    this.ensureOpen();
    return native.extractTextAuto(this._handle, pageIndex);
  }

  /** an earlier report: rich per-page extraction → JSON PageExtraction (per-region
   * bbox + typed reason). `optionsJson` is `{}`-tolerant
   * AutoExtractOptions; omitted → defaults. */
  extractPageAuto(pageIndex: number, optionsJson?: string): string {
    this.ensureOpen();
    return native.extractPageAuto(this._handle, pageIndex, optionsJson ?? '');
  }

  /** Convert a page; with `options` (`ConversionOptions` fields by their
   * Rust names, e.g. `{ include_artifacts: false }`) through the C ABI's
   * `_with_options` call, which refuses an unknown key. */
  toMarkdown(pageIndex: number, options?: ConversionOptions): string {
    this.ensureOpen();
    if (options !== undefined) {
      return native.convertWithOptions(this._handle, 0, pageIndex, JSON.stringify(options), false);
    }
    return native.toMarkdown(this._handle, pageIndex);
  }
  /** Convert a page; with `options` (`ConversionOptions` fields by their
   * Rust names, e.g. `{ include_artifacts: false }`) through the C ABI's
   * `_with_options` call, which refuses an unknown key. */
  toHtml(pageIndex: number, options?: ConversionOptions): string {
    this.ensureOpen();
    if (options !== undefined) {
      return native.convertWithOptions(this._handle, 1, pageIndex, JSON.stringify(options), false);
    }
    return native.toHtml(this._handle, pageIndex);
  }
  /** Convert a page; with `options` (`ConversionOptions` fields by their
   * Rust names, e.g. `{ include_artifacts: false }`) through the C ABI's
   * `_with_options` call, which refuses an unknown key. */
  toPlainText(pageIndex: number, options?: ConversionOptions): string {
    this.ensureOpen();
    if (options !== undefined) {
      return native.convertWithOptions(this._handle, 2, pageIndex, JSON.stringify(options), false);
    }
    return native.toPlainText(this._handle, pageIndex);
  }
  /** Convert every page; `options` as for the single-page form. */
  toMarkdownAll(options?: ConversionOptions): string {
    this.ensureOpen();
    if (options !== undefined) {
      return native.convertWithOptions(this._handle, 0, 0, JSON.stringify(options), true);
    }
    return native.toMarkdownAll(this._handle);
  }
  extractAllText(): string {
    this.ensureOpen();
    return native.extractAllText(this._handle);
  }
  /** Convert every page; `options` as for the single-page form. */
  toHtmlAll(options?: ConversionOptions): string {
    this.ensureOpen();
    if (options !== undefined) {
      return native.convertWithOptions(this._handle, 1, 0, JSON.stringify(options), true);
    }
    return native.toHtmlAll(this._handle);
  }
  /** Convert every page; `options` as for the single-page form. */
  toPlainTextAll(options?: ConversionOptions): string {
    this.ensureOpen();
    if (options !== undefined) {
      return native.convertWithOptions(this._handle, 2, 0, JSON.stringify(options), true);
    }
    return native.toPlainTextAll(this._handle);
  }
  toDocxBytes(): Buffer {
    this.ensureOpen();
    return native.toDocxBytes(this._handle);
  }
  toPptxBytes(): Buffer {
    this.ensureOpen();
    return native.toPptxBytes(this._handle);
  }
  toXlsxBytes(): Buffer {
    this.ensureOpen();
    return native.toXlsxBytes(this._handle);
  }

  getVersion(): { major: number; minor: number } {
    this.ensureOpen();
    return native.getVersion(this._handle);
  }

  /** The PDF version (the binding contract's `version`); the same as
   *  {@link getVersion}. */
  version(): { major: number; minor: number } {
    return this.getVersion();
  }
  hasStructureTree(): boolean {
    this.ensureOpen();
    return native.hasStructureTree(this._handle);
  }
  hasXFA(): boolean {
    this.ensureOpen();
    return native.hasXFA(this._handle);
  }

  /**
   * Reads the document's Document Security Store (`/DSS`,
   * ISO 32000-2:2020 §12.8.4.3), or `null` when the PDF has no DSS
   * (not an error). PAdES-B-LT long-term-validation material.
   */
  getDocumentSecurityStore(): DocumentSecurityStore | null {
    this.ensureOpen();
    return native.documentGetDss(this._handle) as DocumentSecurityStore | null;
  }

  /**
   * Whether the document carries a document-scoped RFC 3161
   * `/DocTimeStamp` archival timestamp (PAdES-B-LTA,
   * ISO 32000-2:2020 §12.8.5). This is the document-level reader
   * signal; per-signature classification tops out at B-LT.
   */
  hasDocumentTimestamp(): boolean {
    this.ensureOpen();
    return native.documentHasTimestamp(this._handle) as boolean;
  }

  /**
   * Plans (does not produce) a split of the document at outline /
   * bookmark boundaries, mirroring the core
   * `plan_split_by_bookmarks`. Returns the planned segments.
   */
  planSplitByBookmarks(options: SplitByBookmarksOptions = {}): SplitSegment[] {
    this.ensureOpen();
    const optsJson = JSON.stringify({
      title_prefix: options.titlePrefix ?? null,
      ignore_case: options.ignoreCase ?? false,
      level: options.level ?? 1,
      include_front_matter: options.includeFrontMatter ?? true,
    });
    const json = native.planSplitByBookmarks(this._handle, optsJson) as string;
    return json ? (JSON.parse(json) as SplitSegment[]) : [];
  }

  getPageWidth(pageIndex: number): number {
    this.ensureOpen();
    return native.getPageWidth(this._handle, pageIndex);
  }
  getPageHeight(pageIndex: number): number {
    this.ensureOpen();
    return native.getPageHeight(this._handle, pageIndex);
  }
  getPageRotation(pageIndex: number): number {
    this.ensureOpen();
    return native.getPageRotation(this._handle, pageIndex);
  }

  searchPage(pageIndex: number, query: string, caseSensitive = false): any {
    this.ensureOpen();
    return native.searchPage(this._handle, query, pageIndex, caseSensitive);
  }

  searchAll(query: string, caseSensitive = false): any {
    this.ensureOpen();
    return native.searchAll(this._handle, query, caseSensitive);
  }

  /**
   * The matches of `query` as plain objects, on one page or (without
   * `pageIndex`) on every page. Each has `text`, `pageIndex`, a
   * `boundingBox` of `{ x, y, width, height }` (the union of `spanBoxes`),
   * `spanBoxes` (one such box per text run the match touches, so one per
   * line: highlight or redact these, not `boundingBox`) and `bboxFromGlyphs`
   * (false when a run kept its whole box because its glyph positions were
   * not recorded).
   */
  searchMatches(
    query: string,
    caseSensitive = false,
    pageIndex?: number
  ): Array<{
    text: string;
    pageIndex: number;
    boundingBox: { x: number; y: number; width: number; height: number };
    spanBoxes: Array<{ x: number; y: number; width: number; height: number }>;
    bboxFromGlyphs: boolean;
  }> {
    this.ensureOpen();
    const results =
      pageIndex === undefined
        ? native.searchAll(this._handle, query, caseSensitive)
        : native.searchPage(this._handle, query, pageIndex, caseSensitive);
    try {
      // One crossing for the whole list (pdf_oxide_search_results_to_json).
      type Box = { x: number; y: number; width: number; height: number };
      const rows: Array<
        Box & { text: string; page: number; span_boxes: Box[]; bbox_from_glyphs: boolean }
      > = JSON.parse(native.searchResultsToJson(results));
      return rows.map((r) => ({
        text: r.text,
        pageIndex: r.page,
        boundingBox: { x: r.x, y: r.y, width: r.width, height: r.height },
        spanBoxes: r.span_boxes.map((b) => ({ x: b.x, y: b.y, width: b.width, height: b.height })),
        bboxFromGlyphs: r.bbox_from_glyphs,
      }));
    } finally {
      native.searchResultFree(results);
    }
  }

  /**
   * Build the search index for every page up front, instead of the
   * lazy per-page build `searchPage`/`searchAll` otherwise do on
   * first use.
   */
  prepareSearch(): void {
    this.ensureOpen();
    native.prepareSearch(this._handle);
  }

  /**
   * Drop the cached search index, if any, freeing its memory.
   * `searchPage`/`searchAll` rebuild it lazily on next use.
   */
  clearSearchIndex(): void {
    this.ensureOpen();
    native.clearSearchIndex(this._handle);
  }

  getFormFields(): any {
    this.ensureOpen();
    return native.getFormFields(this._handle);
  }

  /** The values of the form as an FDF (ISO 32000-1:2008, 12.7.7) or an XFDF file. */
  exportFormData(format: 'fdf' | 'xfdf' = 'fdf'): Buffer {
    this.ensureOpen();
    const formatType = ['fdf', 'xfdf'].indexOf(format);
    if (formatType < 0) throw new TypeError(`form data is 'fdf' or 'xfdf', not ${format}`);
    return native.documentExportFormData(this._handle, formatType);
  }
  getOutline(): any {
    this.ensureOpen();
    return native.getOutline(this._handle);
  }

  /** The catalog's viewer settings (ISO 32000-1 §7.7.2 Table 28, §12.2
   * Table 150): `page_mode`, `page_layout`, `preferences` (`hide_toolbar`,
   * `fit_window`, `right_to_left`, ...), `uri_base`, `needs_rendering`,
   * `requirements`, `permissions`, `legal` and `collection`, in the C ABI's
   * JSON shape. An entry the document leaves out reads as its default. */
  getViewerSettings(): Record<string, any> {
    this.ensureOpen();
    return JSON.parse(native.getViewerSettingsJson(this._handle));
  }

  /** What the document does when opened (the catalog's `/OpenAction`), or
   * `null` when it has none: `{ kind: 'destination', destination }` (an
   * `explicit` destination has a 0-based `page`, `fit` and `params`; a
   * `named` one a `name`) or `{ kind: 'action', action }` (whose `type` is
   * the PDF action name, e.g. `'URI'`). */
  getOpenAction(): Record<string, any> | null {
    this.ensureOpen();
    return JSON.parse(native.getOpenActionJson(this._handle));
  }

  /** The document information dictionary (`/Info`). Entries the document
   * does not carry are `null`; dates are raw PDF date strings. */
  getDocumentInfo(): DocumentInfo {
    this.ensureOpen();
    const raw = JSON.parse(native.getDocumentInfoJson(this._handle));
    return {
      title: raw.title ?? null,
      author: raw.author ?? null,
      subject: raw.subject ?? null,
      keywords: raw.keywords ?? null,
      creator: raw.creator ?? null,
      producer: raw.producer ?? null,
      creationDate: raw.creation_date ?? null,
      modificationDate: raw.mod_date ?? null,
    };
  }

  /** Property form of {@link getDocumentInfo}; what `MetadataManager` reads. */
  get documentInfo(): DocumentInfo {
    return this.getDocumentInfo();
  }
  getPageAnnotations(pageIndex: number): any {
    this.ensureOpen();
    return native.getPageAnnotations(this._handle, pageIndex);
  }
  getEmbeddedFonts(pageIndex: number): any {
    this.ensureOpen();
    return native.getEmbeddedFonts(this._handle, pageIndex);
  }
  /** A page's annotations as the C ABI's JSON array
   *  (`pdf_oxide_annotations_to_json`), read in one call. */
  getPageAnnotationsJson(pageIndex: number): string {
    this.ensureOpen();
    return native.getPageAnnotationsJson(this._handle, pageIndex);
  }
  /** A page's fonts as the C ABI's JSON array (`pdf_oxide_fonts_to_json`):
   *  `name`, `type`, `encoding`, `isEmbedded`, `isSubset`, read in one call. */
  getEmbeddedFontsJson(pageIndex: number): string {
    this.ensureOpen();
    return native.getEmbeddedFontsJson(this._handle, pageIndex);
  }
  /** A page's text spans as the C ABI's JSON array
   *  (`pdf_oxide_elements_to_json`), in `readingOrder`, read in one call; each
   *  has the fields of {@link PageElement}, `provenance` omitted when none. */
  getPageElementsJson(pageIndex: number, readingOrder?: ReadingOrder): string {
    this.ensureOpen();
    return native.getPageElementsJson(
      this._handle,
      pageIndex,
      readingOrderCode(readingOrder, true)
    );
  }
  getEmbeddedImages(pageIndex: number): EmbeddedImage[] {
    this.ensureOpen();
    return native.getEmbeddedImages(this._handle, pageIndex);
  }
  /** The images a page paints, in paint order, read without decoding any
   *  of them: the size, colour space and depth each image dictionary
   *  declares and where the page paints it, as {@link getEmbeddedImages}
   *  reports them, without its `format` and data. An Indexed image reports
   *  the colour space `Indexed`, and images `getEmbeddedImages` leaves out
   *  as too small are listed. */
  pageImageHandles(pageIndex: number): ImageHandle[] {
    this.ensureOpen();
    return native.pageImageHandles(this._handle, pageIndex);
  }
  extractWords(pageIndex: number): Word[] {
    this.ensureOpen();
    return native.extractWords(this._handle, pageIndex);
  }
  /** The characters of a page, each with its box, font, metrics, place in
   *  the content stream and whether the library inserted it (`synthetic`).
   *  `readingOrder` is `'top_to_bottom'` (default) or `'content_stream'`
   *  (sorted by `sequence`); any other value throws. With `useToUnicode`
   *  false every font is read as one that has no `/ToUnicode`: by its
   *  encoding and by the tables of its own program. It is for a file whose
   *  `/ToUnicode` is known to be wrong; where the map is right, the text read
   *  without it is poorer. */
  extractChars(
    pageIndex: number,
    readingOrder?: 'top_to_bottom' | 'content_stream',
    useToUnicode = true
  ): Char[] {
    this.ensureOpen();
    const order = readingOrderCode(readingOrder, false);
    return native.extractChars(this._handle, pageIndex, order, useToUnicode);
  }

  /** The text spans of a page in `readingOrder`: `'top_to_bottom'`
   *  (default), `'column_aware'`, `'structure'` or `'content_stream'` (one
   *  span per text run, unmerged, in drawing order). Each has its text,
   *  boxes and `sequence`. */
  getPageElements(pageIndex: number, readingOrder?: ReadingOrder): PageElement[] {
    this.ensureOpen();
    return native.getPageElements(this._handle, pageIndex, readingOrderCode(readingOrder, true));
  }

  /** The text spans of a page (the Rust and Python `extract_spans`); the same
   *  as {@link getPageElements}. */
  extractSpans(pageIndex: number, readingOrder?: ReadingOrder): PageElement[] {
    return this.getPageElements(pageIndex, readingOrder);
  }

  /** One read of the C ABI's `pdf_document_read_json`, parsed. */
  private readJson(name: string, pageIndex: number, arg: string | null): any {
    this.ensureOpen();
    return JSON.parse(native.readJson(this._handle, name, pageIndex, arg));
  }

  /** The document information with the XMP metadata's precedence applied. */
  getEffectiveMetadata(): any {
    return this.readJson('effective_metadata', -1, null);
  }

  /** The trailer /ID pair as two base64 strings, or null. */
  getFileIdentifier(): any {
    return this.readJson('file_identifier', -1, null);
  }

  /** The optional content properties (/OCProperties), or null. */
  getOptionalContent(): any {
    return this.readJson('optional_content', -1, null);
  }

  /** The catalog's additional actions (/AA) as [{event, action}]. */
  getDocumentAdditionalActions(): any {
    return this.readJson('document_actions', -1, null);
  }

  /** The /Lock and /SV entries of each signature field. */
  getSignatureFieldConstraints(): any {
    return this.readJson('signature_field_constraints', -1, null);
  }

  /** The developer extensions the catalog declares (/Extensions). */
  getPdfExtensions(): any {
    return this.readJson('extensions', -1, null);
  }

  /** The items of a portable collection. */
  getCollectionItems(): any {
    return this.readJson('collection_items', -1, null);
  }

  /** The alternate presentations (slide shows). */
  getAlternatePresentations(): any {
    return this.readJson('alternate_presentations', -1, null);
  }

  /** The related-files arrays (/RF) of the embedded files. */
  getRelatedFiles(): any {
    return this.readJson('related_files', -1, null);
  }

  /** The document-level JavaScript as [{name, script}]. */
  getDocumentJavascript(): any {
    return this.readJson('document_javascript', -1, null);
  }

  /** The web capture information, or null. */
  getWebCapture(): any {
    return this.readJson('web_capture', -1, null);
  }

  /** The entries of one name tree, by its key (Dests, AP, JavaScript, Pages, Templates, IDS, URLS, EmbeddedFiles, AlternatePresentations, Renditions). */
  getNameTree(tree: string): any {
    return this.readJson('name_tree', -1, tree);
  }

  /** The structure element with this /ID, or null. */
  getStructureElementById(id: string): any {
    return this.readJson('structure_element', -1, id);
  }

  /** The associated files (/AF) of a page, or of the document when no page is given. */
  getAssociatedFiles(pageIndex?: number): any {
    return this.readJson('associated_files', pageIndex ?? -1, null);
  }

  /** The page-piece data (/PieceInfo) of a page, or of the document when no page is given. */
  getPieceInfo(pageIndex?: number): any {
    return this.readJson('piece_info', pageIndex ?? -1, null);
  }

  /** The page's own XMP metadata, or null. */
  getPageXmpMetadata(pageIndex: number): any {
    return this.readJson('xmp_metadata', pageIndex, null);
  }

  /** The page's thumbnail as {width, height, png}, or null. */
  getPageThumbnail(pageIndex: number): any {
    return this.readJson('thumbnail', pageIndex, null);
  }

  /** The page's transition (/Trans), or null. */
  getPageTransition(pageIndex: number): any {
    return this.readJson('transition', pageIndex, null);
  }

  /** The page's user unit (/UserUnit, 1 when absent). */
  getPageUserUnit(pageIndex: number): any {
    return this.readJson('user_unit', pageIndex, null);
  }

  /** The page's tab order (/Tabs), or null. */
  getPageTabOrder(pageIndex: number): any {
    return this.readJson('tab_order', pageIndex, null);
  }

  /** The page's display duration in seconds (/Dur), or null. */
  getPageDisplayDuration(pageIndex: number): any {
    return this.readJson('display_duration', pageIndex, null);
  }

  /** The page's modification date (/LastModified), or null. */
  getPageLastModified(pageIndex: number): any {
    return this.readJson('last_modified', pageIndex, null);
  }

  /** The font descriptors of the page's fonts. */
  getPageFontDescriptors(pageIndex: number): any {
    return this.readJson('font_descriptors', pageIndex, null);
  }

  /** The page's viewports (/VP) and their measures. */
  getPageViewports(pageIndex: number): any {
    return this.readJson('viewports', pageIndex, null);
  }

  /** The page's separation information, or null. */
  getSeparationInfo(pageIndex: number): any {
    return this.readJson('separation_info', pageIndex, null);
  }

  /** The page's box colour information, or null. */
  getPageBoxColorInfo(pageIndex: number): any {
    return this.readJson('box_color_info', pageIndex, null);
  }

  /** The page's additional actions (/AA) as [{event, action}]. */
  getPageAdditionalActions(pageIndex: number): any {
    return this.readJson('page_actions', pageIndex, null);
  }

  /** The page's 3D annotations. */
  getThreeD(pageIndex: number): any {
    return this.readJson('three_d', pageIndex, null);
  }

  /** The page's rich media annotations. */
  getRichMedia(pageIndex: number): any {
    return this.readJson('rich_media', pageIndex, null);
  }
  extractTextLines(pageIndex: number): any {
    this.ensureOpen();
    return native.extractTextLines(this._handle, pageIndex);
  }
  extractTables(pageIndex: number): Table[] {
    this.ensureOpen();
    return native.extractTables(this._handle, pageIndex);
  }
  extractPaths(pageIndex: number): Path[] {
    this.ensureOpen();
    return native.extractPaths(this._handle, pageIndex);
  }
  ocrExtractText(pageIndex: number, engineHandle: any): any {
    this.ensureOpen();
    return native.ocrExtractText(this._handle, pageIndex, engineHandle);
  }

  /**
   * Render a page with the full Rust `RenderOptions` surface
   * (DPI, format, RGBA background, transparency, annotation toggle,
   * JPEG quality). Returns the image bytes.
   */
  renderPageWithOptions(pageIndex: number, options: RenderOptions = {}): Uint8Array {
    this.ensureOpen();
    for (const key of Object.keys(options)) {
      if (!RENDER_OPTION_KEYS.has(key)) throw new TypeError(`unknown render option '${key}'`);
    }
    const dpi = options.dpi ?? 150;
    if (dpi <= 0) throw new RangeError(`dpi must be > 0, got ${dpi}`);
    const format = options.format === 'jpeg' ? 1 : 0;
    const quality = options.jpegQuality ?? 85;
    if (quality < 1 || quality > 100) {
      throw new RangeError(`jpegQuality must be in 1..=100, got ${quality}`);
    }
    const bg = options.background ?? [1, 1, 1, 1];
    const renderAnnotations = options.renderAnnotations === false ? 0 : 1;
    const transparent = options.transparentBackground ? 1 : 0;
    const layers = options.excludeLayers;
    if (
      layers !== undefined &&
      (!Array.isArray(layers) || layers.some((l) => typeof l !== 'string'))
    ) {
      throw new TypeError('excludeLayers must be an array of strings');
    }

    const imgHandle = native.renderPageWithOptions(
      this._handle,
      pageIndex,
      dpi,
      format,
      bg[0],
      bg[1],
      bg[2],
      bg[3],
      transparent,
      renderAnnotations,
      quality,
      layers ?? null
    );
    try {
      const buf = native.pdfGetRenderedImageData(imgHandle);
      return new Uint8Array(buf);
    } finally {
      if (native.freeRenderedImage) {
        native.freeRenderedImage(imgHandle);
      }
    }
  }

  /**
   * Estimate render time (milliseconds) for a page at a given DPI.
   * Thin wrapper around the existing `estimateRenderTime` N-API
   * export — exposed in TS for the first time as part of gap L.
   */
  estimateRenderTime(pageIndex: number, dpi = 150): number {
    this.ensureOpen();
    return native.estimateRenderTime(this._handle, pageIndex, dpi);
  }

  /**
   * Render a page to fit inside a `width × height` pixel box, preserving
   * aspect ratio. Picks the largest DPI such that both rendered
   * dimensions are ≤ the target box, so the output may be smaller than
   * `width × height` on one axis. Issue an earlier report.
   *
   * @param pageIndex   zero-based page index
   * @param width       target box width (pixels, must be > 0)
   * @param height      target box height (pixels, must be > 0)
   * @param format      `'png'` (default) or `'jpeg'`
   */
  renderPageFit(
    pageIndex: number,
    width: number,
    height: number,
    format: 'png' | 'jpeg' = 'png'
  ): Uint8Array {
    this.ensureOpen();
    if (width <= 0 || height <= 0) {
      throw new RangeError(`width and height must be > 0, got ${width}×${height}`);
    }
    const fmt = format === 'jpeg' ? 1 : 0;
    const imgHandle = native.renderPageFit(this._handle, pageIndex, width, height, fmt);
    try {
      const buf = native.pdfGetRenderedImageData(imgHandle);
      return new Uint8Array(buf);
    } finally {
      if (native.freeRenderedImage) {
        native.freeRenderedImage(imgHandle);
      }
    }
  }

  /** Lazy-initialises the per-instance Mutex (avoids a hard dep at load time). */
  private _getMutex(): Promise<import('async-mutex').Mutex> {
    if (!this._muPromise) {
      this._muPromise = import('async-mutex').then(({ Mutex }) => new Mutex());
    }
    return this._muPromise;
  }

  /**
   * Async variant of {@link renderPageWithOptions} serialised through a
   * per-instance mutex. Use when calling from `worker_threads` or `Promise.all`.
   */
  async renderPageWithOptionsAsync(
    pageIndex: number,
    options: RenderOptions = {}
  ): Promise<Uint8Array> {
    const mu = await this._getMutex();
    return mu.runExclusive(() => this.renderPageWithOptions(pageIndex, options));
  }

  /**
   * Async variant of {@link renderPageFit} serialised through a per-instance mutex.
   */
  async renderPageFitAsync(
    pageIndex: number,
    width: number,
    height: number,
    format: 'png' | 'jpeg' = 'png'
  ): Promise<Uint8Array> {
    const mu = await this._getMutex();
    return mu.runExclusive(() => this.renderPageFit(pageIndex, width, height, format));
  }

  /**
   * Renders a page as raw premultiplied RGBA8888 pixels. No PNG/JPEG encoding
   * overhead — useful for direct handoff to image-processing libraries.
   * @param pageIndex Zero-based page index.
   * @param dpi Resolution in dots per inch (default 150).
   */
  renderToPixmap(pageIndex: number, dpi = 150): RgbaPixmap {
    this.ensureOpen();
    if (dpi <= 0) throw new RangeError(`dpi must be > 0, got ${dpi}`);
    const { imgHandle, width, height } = native.renderPageRaw(this._handle, pageIndex, dpi);
    try {
      const buf = native.pdfGetRenderedImageData(imgHandle);
      return { data: Buffer.from(buf), width, height };
    } finally {
      if (native.freeRenderedImage) native.freeRenderedImage(imgHandle);
    }
  }

  /**
   * Async variant of {@link renderToPixmap} serialised through a per-instance mutex.
   */
  async renderToPixmapAsync(pageIndex: number, dpi = 150): Promise<RgbaPixmap> {
    const mu = await this._getMutex();
    return mu.runExclusive(() => this.renderToPixmap(pageIndex, dpi));
  }

  page(index: number): Page {
    this.ensureOpen();
    if (!Number.isInteger(index) || index < 0 || index >= this.pageCount()) {
      throw new RangeError(`page index ${index} out of range`);
    }
    return new Page(this, index);
  }

  /** Unlocks an encrypted document; true when the password was accepted. */
  authenticate(password: string): boolean {
    this.ensureOpen();
    return native.authenticate(this._handle, password);
  }

  /** The page's /MediaBox as { x, y, width, height }. */
  getMediaBox(pageIndex: number): { x: number; y: number; width: number; height: number } {
    this.ensureOpen();
    return native.getPageMediaBox(this._handle, pageIndex);
  }

  /** The page's /CropBox as { x, y, width, height }. */
  getCropBox(pageIndex: number): { x: number; y: number; width: number; height: number } {
    this.ensureOpen();
    return native.getPageCropBox(this._handle, pageIndex);
  }

  /** The page's /ArtBox as { x, y, width, height }. */
  getArtBox(pageIndex: number): { x: number; y: number; width: number; height: number } {
    this.ensureOpen();
    return native.getPageArtBox(this._handle, pageIndex);
  }

  /** The page's /BleedBox as { x, y, width, height }. */
  getBleedBox(pageIndex: number): { x: number; y: number; width: number; height: number } {
    this.ensureOpen();
    return native.getPageBleedBox(this._handle, pageIndex);
  }

  /** The page's /TrimBox as { x, y, width, height }. */
  getTrimBox(pageIndex: number): { x: number; y: number; width: number; height: number } {
    this.ensureOpen();
    return native.getPageTrimBox(this._handle, pageIndex);
  }

  /** Whether the document is encrypted. */
  isEncrypted(): boolean {
    this.ensureOpen();
    return native.isEncrypted(this._handle);
  }

  [Symbol.iterator](): Iterator<Page> {
    this.ensureOpen();
    const count = this.pageCount();
    let i = 0;
    const doc = this;
    return {
      next(): IteratorResult<Page> {
        if (i >= count) return { value: undefined as any, done: true };
        return { value: new Page(doc, i++), done: false };
      },
    };
  }

  /**
   * Async iteration over the document's pages — an earlier report. The body
   * is identical to the sync iterator (page handles are constructed
   * synchronously) but exposing this surface lets consumers `for await`
   * uniformly with other async resources without an explicit
   * `Promise.resolve(...)`.
   */
  [Symbol.asyncIterator](): AsyncIterator<Page> {
    this.ensureOpen();
    const count = this.pageCount();
    let i = 0;
    const doc = this;
    return {
      async next(): Promise<IteratorResult<Page>> {
        if (i >= count) return { value: undefined as any, done: true };
        return { value: new Page(doc, i++), done: false };
      },
    };
  }

  /**
   * Validate PDF/A conformance at a given level.
   * @param level - "1a"|"1b"|"2a"|"2b"|"2u"|"3a"|"3b"|"3u" (default "2b")
   */
  validatePdfA(level: '1a' | '1b' | '2a' | '2b' | '2u' | '3a' | '3b' | '3u' = '2b'): {
    compliant: boolean;
    errors: string[];
    warnings: string[];
  } {
    this.ensureOpen();
    const levelMap: Record<string, number> = {
      '1b': 0,
      '1a': 1,
      '2b': 2,
      '2a': 3,
      '2u': 4,
      '3b': 5,
      '3a': 6,
      '3u': 7,
    };
    const levelInt = levelMap[level];
    if (levelInt === undefined) throw new RangeError(`Unknown PDF/A level: "${level}"`);
    return native.validatePdfALevel(this._handle, levelInt);
  }

  /**
   * Validate PDF/X conformance at a given level.
   * @param level - "1a_2001" (PDF/X-1a:2001), "3_2002" (PDF/X-3:2002) or "4" (PDF/X-4); default "1a_2001"
   * @returns the verdict, its errors and warnings, and the rules not checked
   */
  validatePdfX(level: '1a_2001' | '3_2002' | '4' = '1a_2001'): {
    compliant: boolean;
    errors: string[];
    warnings: string[];
    /** Rules the validator did not check: their absence from `errors` is no pass. */
    uncheckedRules: string[];
  } {
    this.ensureOpen();
    const levelMap: Record<string, number> = { '1a_2001': 0, '3_2002': 1, '4': 2 };
    const levelInt = levelMap[level];
    if (levelInt === undefined) throw new RangeError(`Unknown PDF/X level: "${level}"`);
    return native.validatePdfXLevel(this._handle, levelInt);
  }

  /**
   * Validate PDF/UA accessibility at a given level.
   * @param level - "ua1" (PDF/UA-1) or "ua2" (PDF/UA-2); default "ua1"
   * @returns `compliant` (the same verdict as `accessible`), the errors and
   *   warnings, and counts of what was checked
   */
  validatePdfUA(level: 'ua1' | 'ua2' = 'ua1'): {
    compliant: boolean;
    accessible: boolean;
    errors: string[];
    warnings: string[];
    stats: {
      structureElements: number;
      images: number;
      tables: number;
      formFields: number;
      annotations: number;
      pages: number;
    };
  } {
    this.ensureOpen();
    const levelMap: Record<string, number> = { ua1: 1, ua2: 2 };
    const levelInt = levelMap[level];
    if (levelInt === undefined) throw new RangeError(`Unknown PDF/UA level: "${level}"`);
    const report = native.validatePdfUA(this._handle, levelInt);
    return { compliant: report.accessible, ...report };
  }

  /**
   * Convert document to PDF/A conformance in-place.
   * @param level - "1b"|"2b"|"2u"|"3b" etc. (default "2b")
   * @returns true if the document is fully PDF/A-compliant after conversion (false if errors remain, e.g. fonts not embeddable without the rendering feature)
   */
  convertToPdfA(level: '1a' | '1b' | '2a' | '2b' | '2u' | '3a' | '3b' | '3u' = '2b'): boolean {
    this.ensureOpen();
    const levelMap: Record<string, number> = {
      '1b': 0,
      '1a': 1,
      '2b': 2,
      '2a': 3,
      '2u': 4,
      '3b': 5,
      '3a': 6,
      '3u': 7,
    };
    const levelInt = levelMap[level];
    if (levelInt === undefined) throw new RangeError(`Unknown PDF/A level: "${level}"`);
    return native.convertToPdfA(this._handle, levelInt);
  }

  /**
   * Return the current document bytes (including any in-place modifications
   * made by convertToPdfA).
   */
  toBuffer(): Buffer {
    this.ensureOpen();
    return native.documentGetSourceBytes(this._handle);
  }

  close(): void {
    if (!this._closed && this._handle) {
      native.closeDocument(this._handle);
      this._closed = true;
    }
  }

  [Symbol.dispose](): void {
    this.close();
  }
}

class Page {
  private _doc: PdfDocumentImpl;
  private _index: number;
  private _cache: Map<string, any> = new Map();

  constructor(doc: PdfDocumentImpl, index: number) {
    this._doc = doc;
    this._index = index;
  }

  get index(): number {
    return this._index;
  }

  get width(): number {
    if (!this._cache.has('width')) this._cache.set('width', this._doc.getPageWidth(this._index));
    return this._cache.get('width');
  }

  get height(): number {
    if (!this._cache.has('height')) this._cache.set('height', this._doc.getPageHeight(this._index));
    return this._cache.get('height');
  }

  get rotation(): number {
    if (!this._cache.has('rotation'))
      this._cache.set('rotation', this._doc.getPageRotation(this._index));
    return this._cache.get('rotation');
  }

  text(): string {
    return this._doc.extractText(this._index);
  }
  markdown(): string {
    return this._doc.toMarkdown(this._index);
  }
  html(): string {
    return this._doc.toHtml(this._index);
  }
  plainText(): string {
    return this._doc.toPlainText(this._index);
  }
  words(): Word[] {
    return this._doc.extractWords(this._index);
  }
  chars(): Char[] {
    return this._doc.extractChars(this._index);
  }
  lines(): any {
    return this._doc.extractTextLines(this._index);
  }
  tables(): Table[] {
    return this._doc.extractTables(this._index);
  }
  images(): EmbeddedImage[] {
    return this._doc.getEmbeddedImages(this._index);
  }
  paths(): Path[] {
    return this._doc.extractPaths(this._index);
  }
  annotations(): any {
    return this._doc.getPageAnnotations(this._index);
  }
  fonts(): any {
    return this._doc.getEmbeddedFonts(this._index);
  }
  search(query: string, caseSensitive = false): any {
    return this._doc.searchPage(this._index, query, caseSensitive);
  }

  toString(): string {
    return `Page(index=${this._index})`;
  }
}

class PdfImpl {
  private _handle: any;
  private _closed = false;

  constructor(handle: any) {
    if (!handle) throw new Error('Failed to create PDF');
    this._handle = handle;
  }

  static fromMarkdown(markdown: string): PdfImpl {
    return new PdfImpl(native.pdfFromMarkdown(markdown));
  }

  static fromHtml(html: string): PdfImpl {
    return new PdfImpl(native.pdfFromHtml(html));
  }

  static fromText(text: string): PdfImpl {
    return new PdfImpl(native.pdfFromText(text));
  }

  static fromImage(path: string): PdfImpl {
    return new PdfImpl(native.pdfFromImage(path));
  }

  static fromImageBytes(data: Buffer | Uint8Array): PdfImpl {
    return new PdfImpl(native.pdfFromImageBytes(data));
  }

  static fromHtmlCss(html: string, css: string, fontBytes: Buffer | Uint8Array): PdfImpl {
    return new PdfImpl(native.pdfFromHtmlCss(html, css, fontBytes));
  }

  static fromHtmlCssWithFonts(
    html: string,
    css: string,
    families: string[],
    fonts: (Buffer | Uint8Array)[]
  ): PdfImpl {
    if (families.length !== fonts.length) {
      throw new Error(
        `fromHtmlCssWithFonts: families.length (${families.length}) must equal fonts.length (${fonts.length})`
      );
    }
    return new PdfImpl(native.pdfFromHtmlCssWithFonts(html, css, families, fonts));
  }

  private ensureOpen(): void {
    if (this._closed) throw new Error('PDF handle is closed');
  }

  save(path: string): void {
    this.ensureOpen();
    native.pdfSave(this._handle, path);
  }
  saveToBytes(): Buffer {
    this.ensureOpen();
    return native.pdfSaveToBytes(this._handle);
  }
  pageCount(): number {
    this.ensureOpen();
    return native.pdfGetPageCount(this._handle);
  }

  close(): void {
    if (!this._closed && this._handle) {
      native.pdfFree(this._handle);
      this._closed = true;
    }
  }

  [Symbol.dispose](): void {
    this.close();
  }
}

// Generate a 1D barcode as a vector SVG string.
// format: 0=Code128, 1=Code39, 2=EAN13, 3=EAN8, 4=UPCA, 5=ITF, 6=Code93, 7=Codabar.
function generateBarcodeSvg(data: string, format: number = 0, sizePx: number = 300): string {
  const handle = native.generateBarcode(format, data);
  try {
    return native.barcodeGetSVG(handle, sizePx) as string;
  } finally {
    native.freeBarcode(handle);
  }
}

// Generate a QR code as a vector SVG string.
// errorCorrection: 0=Low, 1=Medium, 2=Quartile, 3=High.
function generateQrCodeSvg(
  data: string,
  errorCorrection: number = 1,
  sizePx: number = 300
): string {
  const handle = native.generateQRCode(data, errorCorrection);
  try {
    return native.barcodeGetSVG(handle, sizePx) as string;
  } finally {
    native.freeBarcode(handle);
  }
}

// Export as ES module
const getActiveCryptoProvider = native.getActiveCryptoProvider;
const isFipsCryptoAvailable = native.isFipsCryptoAvailable;
const useFipsCryptoProvider = native.useFipsCryptoProvider;

// ── OCR model provisioning — process-wide, no handle ──
/**
 * Build-time / first-run OCR model prefetch. Downloads the shared
 * detector + the recognition model & dict for each requested language
 * code (e.g. `["english", "chinese"]`; empty → English) into the model
 * cache dir and returns that dir. Idempotent. Actual download requires
 * the addon built with the `ocr` feature — query `prefetchAvailable()`.
 */
const prefetchModels: (languages?: string[]) => string = (languages = []) =>
  native.prefetchModels(languages);
/** Air-gapped OCR model manifest as JSON (detector + per-language files & URLs). */
const modelManifest: () => string = native.modelManifest;
/** Whether this build can actually download models (`ocr` feature). */
const prefetchAvailable: () => boolean = native.prefetchAvailable;

// ── Runtime crypto-governance policy — process-wide, no handle ──
/**
 * Install the process-wide runtime crypto policy from its grammar
 * string (`"compat"|"strict"|"fips-strict"[;…]`). Fail-closed: throws
 * on an unparseable spec or if a policy is already set.
 */
const setCryptoPolicy: (spec: string) => void = native.setCryptoPolicy;
/** The active crypto policy as its canonical grammar string. */
const cryptoPolicy: () => string = native.cryptoPolicy;
/**
 * Set the process-wide cap on the operators read from one content stream; a
 * negative `limit` restores the default (1,000,000). Returns the previous
 * cap, or -1 when the default was in force.
 */
function setMaxOpsPerStream(limit: number): number {
  if (!Number.isSafeInteger(limit)) throw new TypeError('limit must be a safe integer');
  return native.setMaxOpsPerStream(limit);
}

/**
 * Set, for the whole process, whether text reads keep U+FFFD for glyphs
 * that map to no character (default: they are dropped). Returns the
 * previous setting.
 */
function setPreserveUnmappedGlyphs(preserve: boolean): boolean {
  if (typeof preserve !== 'boolean') throw new TypeError('preserve must be a boolean');
  return native.setPreserveUnmappedGlyphs(preserve);
}

/** Algorithm tokens exercised so far this process (governance report). */
const cryptoInventory: () => string[] = native.cryptoInventory;
/** CycloneDX 1.6 Cryptographic Bill of Materials (JSON). */
const cryptoCbom: () => string = native.cryptoCbom;

/**
 * Sign raw PDF bytes at a PAdES baseline level (ETSI EN 319 142-1) and
 * return the signed PDF. The certificate is loaded and freed
 * within this call. For B-T/B-LT/B-LTA an `opts.tsaUrl` is required.
 */
function signPdfBytesPades(
  pdfData: Buffer | Uint8Array,
  cert: { certPem: string; keyPem: string } | { pkcs12: Buffer | Uint8Array; password: string },
  level: PadesLevelValue,
  opts?: PadesSignOptions
): Buffer {
  const certHandle =
    'certPem' in cert
      ? native.certificateLoadFromPem(cert.certPem, cert.keyPem)
      : native.certificateLoadFromBytes(Buffer.from(cert.pkcs12), cert.password);
  if (!certHandle) throw new Error('Failed to load signing certificate');
  try {
    const out = native.signPdfBytesPades(
      // A Buffer or any typed array is read in place: no copy.
      pdfData,
      certHandle,
      level,
      opts?.tsaUrl ?? null,
      opts?.reason ?? null,
      opts?.location ?? null,
      opts?.revocation
        ? {
            certs: opts.revocation.certs ?? [],
            crls: opts.revocation.crls ?? [],
            ocsps: opts.revocation.ocsps ?? [],
          }
        : undefined
    );
    if (!out) throw new Error('signPdfBytesPades returned null');
    // Already a Buffer V8 owns (transferable): returned as it is.
    return out;
  } finally {
    native.certificateFree?.(certHandle);
  }
}

/** Signing credentials: a PEM certificate and key, or a PKCS#12 blob and its password. */
type SigningCredentialsInput =
  | { certPem: string; keyPem: string }
  | { pkcs12: Buffer | Uint8Array; password: string };

/**
 * Sign raw PDF bytes into the document's existing, empty signature field
 * named `fieldName` (its fully qualified name: its ancestors' names and its
 * own, joined by periods) and return the signed PDF. The field's seed values
 * (`/SV`) are checked against the signing and its lock (`/Lock`) is recorded
 * in the signature. A field the document does not have, one that is not a
 * signature field or one already signed throws; the signature never goes
 * into a new field instead. The certificate is loaded and freed within this
 * call.
 */
function signPdfBytesIntoField(
  pdfData: Buffer | Uint8Array,
  cert: SigningCredentialsInput,
  fieldName: string,
  opts?: { reason?: string; location?: string }
): Buffer {
  const certHandle =
    'certPem' in cert
      ? native.certificateLoadFromPem(cert.certPem, cert.keyPem)
      : native.certificateLoadFromBytes(Buffer.from(cert.pkcs12), cert.password);
  if (!certHandle) throw new Error('Failed to load signing certificate');
  try {
    return native.signPdfBytesIntoField(
      // A Buffer or any typed array is read in place: no copy.
      pdfData,
      certHandle,
      fieldName,
      opts?.reason ?? null,
      opts?.location ?? null
    );
  } finally {
    native.certificateFree(certHandle);
  }
}

const PdfDocument = PdfDocumentImpl as any;
const Pdf = PdfImpl as any;
const PdfError = PdfException;

// RFC 3161 Timestamp + TSA Client — standalone, re-exported from
// their own modules so downstream users get the full API surface.
export type {
  AnnotationProperties,
  FontProperties,
  ImageProperties,
  SearchResultProperties,
  WorkerExtractionStreamOptions,
} from './managers/index';
export { Timestamp, TimestampHashAlgorithm } from './timestamp.js';
export { TsaClient, type TsaClientOptions } from './tsa-client.js';
export { type PdfWarning, parseWarnings, WarningCategory } from './warnings.js';
export type {
  BatchDocument,
  BatchOptions,
  BatchProgress,
  BatchResult,
  BatchStatistics,
  Char,
  Column,
  DocumentInfo,
  EmbeddedImage,
  ImageHandle,
  Path,
  SpanCell,
  StreamingTableConfig,
  Table,
  TableMode,
  TableSpec,
  Word,
  WorkerResult,
  WorkerTask,
};
export {
  AccessibilityException,
  AccessibilityManager,
  // v0.3.39 — DocumentBuilder tables
  Align,
  AnnotationBuilder,
  AnnotationManager,
  BarcodeErrorCorrection,
  BarcodeFormat,
  BarcodeManager,
  // Phase 2.5: Batch Processing API
  BatchManager,
  CacheManager,
  CertificateLoadFailed,
  ComplianceException,
  ComplianceIssueType,
  ComplianceManager,
  ContentType,
  ConversionOptionsBuilder,
  createExtractionStream,
  createMetadataStream,
  createSearchStream,
  cryptoCbom,
  cryptoInventory,
  cryptoPolicy,
  DigestAlgorithm,
  // Write-side fluent API
  DocumentBuilder,
  // Editor mutation API
  DocumentEditor,
  EditingManager,
  EmbeddedFont,
  EncryptionException,
  EnterpriseManager,
  // Error utilities
  ErrorCategory,
  ErrorSeverity,
  ExtractionManager,
  ExtractionStream,
  FieldVisibility,
  FormFieldManager,
  FormFieldType,
  generateBarcodeSvg,
  generateQrCodeSvg,
  getActiveCryptoProvider,
  HybridMLManager,
  ImageFormat,
  InvalidPassword,
  InvalidStateException,
  IoException,
  IssueSeverity,
  isFipsCryptoAvailable,
  LayerManager,
  MetadataBuilder,
  MetadataManager,
  MetadataStream,
  mapFfiErrorCode,
  modelManifest,
  OCRDetectionMode,
  OCRLanguage,
  OCRManager,
  OcrException,
  // Managers (Phase 4+, consolidated in Phase 9)
  OcrManager,
  OptimizationException,
  OptimizationManager,
  // Managers (Phase 1-3: Core)
  OutlineManager,
  Page,
  PageBuilder,
  PageComplexity,
  // Types
  ParseException,
  Pdf,
  PdfALevel,
  // Builders
  PdfBuilder,
  // Main classes
  PdfDocument,
  // Error types
  PdfError,
  PdfException,
  PdfUALevel,
  PdfXLevel,
  prefetchAvailable,
  prefetchModels,
  RedactionException,
  RenderingException,
  RenderingManager,
  ResultAccessorsManager,
  SearchException,
  SearchManager,
  SearchOptionsBuilder,
  // Phase 2.4: Stream API
  SearchStream,
  SecurityManager,
  SignatureAlgorithm,
  SignatureException,
  SignatureManager,
  SigningFailed,
  // v0.3.39 — managed streaming-table adapter
  StreamingTable,
  setCryptoPolicy,
  setMaxOpsPerStream,
  setPreserveUnmappedGlyphs,
  signPdfBytesIntoField,
  signPdfBytesPades,
  // Utilities
  ThumbnailManager,
  ThumbnailSize,
  UnknownError,
  UnsupportedFeatureException,
  useFipsCryptoProvider,
  ValidationException,
  // Worker Threads API
  WorkerExtractionStream,
  WorkerPool,
  workerPool,
  wrapAsyncMethod,
  wrapError,
  wrapMethod,
  XfaFieldType,
  XfaFormType,
  XfaManager,
};
