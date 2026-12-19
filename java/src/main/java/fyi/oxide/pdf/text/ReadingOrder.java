// Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
// Licensed under MIT OR Apache-2.0.
package fyi.oxide.pdf.text;

/**
 * The order of a page's characters and spans (the C ABI's
 * {@code PDF_READING_ORDER_*} values, in ordinal order).
 */
public enum ReadingOrder {
    /** Top to bottom, left to right. */
    TOP_TO_BOTTOM,
    /** Columns found by an XY-cut, each top to bottom. Spans only. */
    COLUMN_AWARE,
    /** The tagged structure tree's order for table cells. Spans only. */
    STRUCTURE,
    /** The order the page draws in: one span per text run, unmerged; characters by sequence. */
    CONTENT_STREAM
}
