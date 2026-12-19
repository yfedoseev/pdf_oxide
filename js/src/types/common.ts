/**
 * Common type definitions and utilities
 */

import type { Rect } from './native-bindings';

/** A table extracted from a PDF page. */
export interface Table {
  /** Number of rows. */
  rows: number;
  /** Number of columns. */
  cols: number;
  /** True if the first row is a header row. */
  hasHeader: boolean;
  /** Cell text: cells[row][col]. Individual cells may be `null` when the
   *  native binding has no text for that position (missing cell, decoding
   *  failure, etc.). */
  cells: (string | null)[][];
}

/** A single character extracted from a PDF page. */
export interface Char {
  /** The Unicode code point (use `String.fromCodePoint` for the character). */
  character: number;
  /** X coordinate of the character's bounding box. */
  x: number;
  /** Y coordinate of the character's bounding box. */
  y: number;
  /** Width of the character's bounding box. */
  width: number;
  /** Height of the character's bounding box. */
  height: number;
  /** Font name, or `null` when unavailable. */
  fontName: string | null;
  /** Font size in points. */
  fontSize: number;
  /** True for a character the library inserted (the space at a `TJ` word gap),
   *  false for every character the content stream shows. */
  synthetic: boolean;
  /** Distance from the baseline to the top of the glyph box, in points. */
  ascent: number;
  /** Distance from the baseline to the bottom of the glyph box (negative), in points. */
  descent: number;
  /** Advance to the next glyph's origin with character and word spacing, in points. */
  renderedAdvance: number;
  /** The text rendering matrix `[a, b, c, d, e, f]`, or `null`. */
  matrix: number[] | null;
  /** The character's place in the content stream. */
  sequence: number;
  /** The font's own ascent in em (descriptor `/Ascent` ÷ 1000, or a
   *  standard 14 font's metric), or `null` when the font declares none. */
  fontAscent: number | null;
  /** The font's own descent in em, or `null` when the font declares none. */
  fontDescent: number | null;
  /** The fill colour as `[r, g, b]`, each in 0..1. */
  color: number[];
  /** The stroke colour as `[r, g, b]`, each in 0..1, or `null` when the
   *  character does not record one. */
  strokeColor: number[] | null;
  /** The text rendering mode `Tr`, 0..7 (3 is invisible, 7 is clip only). */
  renderMode: number;
}

/** A single word extracted from a PDF page. */
export interface Word {
  /** The word's text. A word whose text cannot be read fails the whole
   *  extraction instead of reporting `null`. */
  text: string;
  /** X coordinate of the word's bounding box. */
  x: number;
  /** Y coordinate of the word's bounding box. */
  y: number;
  /** Width of the word's bounding box. */
  width: number;
  /** Height of the word's bounding box. */
  height: number;
  /** Font name, or `null` when unavailable. Only set by `extractWords`. */
  fontName?: string | null;
  /** Font size in points. Only set by `extractWords`. */
  fontSize?: number;
  /** True if the word is rendered bold. Only set by `extractWords`. */
  isBold?: boolean;
  /** Content-stream emission order of the word's originating span. Words drawn
   *  consecutively have adjacent sequence values, which distinguishes truly
   *  consecutive draws from words that merely happen to be spatially close,
   *  independent of reading order. */
  sequence: number;
  /** Rotation of the word's glyph run in degrees, snapped to a quadrant
   *  (0 / 90 / 180 / -90). 90 means the text reads bottom-to-top on an
   *  unrotated page — e.g. a landscape table typeset on a portrait page —
   *  so callers can transform coordinates into the reading frame. Horizontal
   *  text reports 0. */
  rotationDegrees: number;
}

/** A vector path extracted from a PDF page. */
export interface Path {
  /** X coordinate of the path's geometric bounding box. */
  x: number;
  /** Y coordinate of the path's geometric bounding box. */
  y: number;
  /** Width of the path's geometric bounding box. */
  width: number;
  /** Height of the path's geometric bounding box. */
  height: number;
  /** X coordinate of the path's rendered bounding box: the geometric bbox
   *  inflated by the stroke (half the line width straddles each side of the
   *  path), reporting the mark the reader sees — e.g. a thin table rule
   *  stroked as wide as the table is tall. Identical to the geometric bbox
   *  for unstroked paths. */
  renderedX: number;
  /** Y coordinate of the path's rendered bounding box. */
  renderedY: number;
  /** Width of the path's rendered bounding box. */
  renderedWidth: number;
  /** Height of the path's rendered bounding box. */
  renderedHeight: number;
  /** Stroke width in points. */
  strokeWidth: number;
  /** True if the path is stroked. */
  hasStroke: boolean;
  /** True if the path is filled. */
  hasFill: boolean;
  /** Number of path construction operations. */
  operationCount: number;
}

/** An image embedded in a PDF page. */
export interface EmbeddedImage {
  /** Width in pixels. */
  width: number;
  /** Height in pixels. */
  height: number;
  /** Image format, or `null` when unavailable. */
  format: string | null;
  /** Colour space name, or `null` when unavailable. */
  colorspace: string | null;
  /** Bits per colour component. */
  bitsPerComponent: number;
  /** Where the image is drawn on the page, in PDF user space (origin at
   *  bottom-left), or `null` when the image has no placement. */
  bbox: Rect | null;
  /** Rotation in degrees taken from the placement matrix; 0 when upright. */
  rotation: number;
  /** The transformation matrix `[a, b, c, d, e, f]` in force when the image
   *  was painted. */
  matrix: number[];
}

/** An image a page paints, read without decoding it
 *  (`PdfDocument.pageImageHandles`). */
export interface ImageHandle {
  /** `/Width` in samples. */
  width: number;
  /** `/Height` in samples. */
  height: number;
  /** Colour space name. */
  colorspace: string | null;
  /** Bits per colour component. */
  bitsPerComponent: number;
  /** Where the image is drawn on the page, in PDF user space (origin at
   *  bottom-left). */
  bbox: Rect;
  /** Rotation in degrees taken from the matrix; 0 when upright. */
  rotation: number;
  /** The transformation matrix `[a, b, c, d, e, f]` the image is painted
   *  under. */
  matrix: number[];
  /** Whether the image is an inline image (`BI` … `EI`). */
  isInline: boolean;
}

// Re-export commonly used native types
export type {
  Annotation,
  CircleAnnotation,
  Color,
  DocumentInfo,
  EmbeddedFile,
  HighlightAnnotation,
  InkAnnotation,
  LineAnnotation,
  LinkAnnotation,
  Metadata,
  NativePdf,
  NativePdfDocument,
  NativePdfPage,
  PdfElement,
  PdfImage,
  PdfPath,
  PdfTable,
  PdfTableCell,
  PdfText,
  Point,
  PolygonAnnotation,
  Rect,
  SearchOptions,
  SearchResult,
  SquareAnnotation,
  TextAnnotation,
} from './native-bindings';

/**
 * Page range specification for document operations
 */
export interface PageRange {
  startPage?: number;
  endPage?: number;
  pages?: number[];
}

/**
 * Generic extraction result with metadata
 */
export interface ExtractionResult<T> {
  data: T;
  pageIndex: number;
  timestamp: Date;
  processingTimeMs?: number;
}

/**
 * Async operation callback function type
 */
export type AsyncOperationCallback<T> = (err: Error | null, result?: T) => void;

/**
 * Manager configuration interface for all managers
 */
export interface ManagerConfig {
  maxCacheSize?: number;
  cacheExpirationMs?: number;
  enableCaching?: boolean;
  timeout?: number;
  retryAttempts?: number;
  retryDelayMs?: number;
}

/**
 * Batch operation options
 */
export interface BatchOptions {
  batchSize?: number;
  parallel?: boolean;
  maxParallel?: number;
  progressCallback?: (processed: number, total: number) => void;
  continueOnError?: boolean;
}

/**
 * Error details for exception context
 */
export interface PdfErrorDetails {
  timestamp?: string;
  operation?: string;
  context?: Record<string, any>;
  originalError?: Error;
  stack?: string;
}

/**
 * Optional content (layers) information
 */
export interface OptionalContent {
  id: string;
  name: string;
  visible: boolean;
  locked?: boolean;
  printable?: boolean;
  exportable?: boolean;
  viewState?: string;
}

/**
 * Form field value map for filling forms
 */
export type FormFieldValues = Record<string, string | number | boolean | string[]>;

/**
 * Type for validation result
 */
export interface ValidationResult {
  isValid: boolean;
  errors: string[];
  warnings: string[];
}

/**
 * Stream operation callback
 */
export type StreamCallback<T> = (data: T) => void;

/**
 * Stream error callback
 */
export type StreamErrorCallback = (error: Error) => void;

/**
 * Stream end callback
 */
export type StreamEndCallback = () => void;

// ============================================================================
// DocumentBuilder — table primitives (v0.3.39, an earlier report)
// ============================================================================

/**
 * Horizontal alignment for wrapped text and table cells.
 * Matches the C FFI integer encoding used by
 * `pdf_page_builder_text_in_rect` and `pdf_page_builder_table`.
 */
export enum Align {
  Left = 0,
  Center = 1,
  Right = 2,
}

/**
 * Column descriptor for {@link TableSpec} / {@link StreamingTableConfig}.
 */
export interface Column {
  /** Header label rendered in bold (used only when `hasHeader`/`repeatHeader`). */
  header: string;
  /** Column width in PDF points. */
  width: number;
  /** Cell alignment (default {@link Align.Left}). */
  align?: Align;
}

/**
 * Buffered-table spec passed to `PageBuilder.table(...)`.
 *
 * All rows are held in JS memory and flushed to the native
 * `pdf_page_builder_table` call in a single step.
 */
export interface TableSpec {
  /** Column layout — widths, alignments, and header labels. */
  columns: Column[];
  /** Body rows, each row has `columns.length` cells (nullable = empty). */
  rows: Array<Array<string | null | undefined>>;
  /** Promote the column headers to a styled first row. Defaults to true. */
  hasHeader?: boolean;
}

/**
 * Column-sizing strategy for streaming tables.
 *
 * - `fixed` — use the `width` from each `Column` as-is (default).
 * - `sample` — buffer the first N rows, measure content, then freeze
 *   column widths automatically.  Supply `sampleRows`, `minColWidth`,
 *   and `maxColWidth` to tune.
 */
export type TableMode =
  | { kind: 'fixed' }
  | { kind: 'sample'; sampleRows?: number; minColWidthPt?: number; maxColWidthPt?: number };

/**
 * Configuration for the managed streaming-table adapter.
 */
export interface StreamingTableConfig {
  /** Column layout — widths, alignments, and header labels. */
  columns: Column[];
  /**
   * Whether to repeat the header row on every page break. Defaults to true.
   */
  repeatHeader?: boolean;
  /**
   * Column-sizing mode. Defaults to `{ kind: 'fixed' }`.
   */
  mode?: TableMode;
  /**
   * Maximum rowspan a cell may carry.  0 or 1 (default) disables rowspan.
   * Set to ≥2 to allow `pushRowSpan` cells to span multiple rows.
   */
  maxRowspan?: number;
  /**
   * Maximum rows to buffer before an automatic batch flush in the native
   * layer. 0 or unset defaults to 256.
   */
  batchSize?: number;
}

/**
 * A single cell value for `StreamingTable.pushRowSpan`.
 * `rowspan == 1` is equivalent to a normal cell.
 */
export interface SpanCell {
  text: string;
  rowspan: number;
}
