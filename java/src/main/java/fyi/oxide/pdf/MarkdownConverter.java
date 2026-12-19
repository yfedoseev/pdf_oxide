/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf;

import fyi.oxide.pdf.internal.NativeLoader;
import java.util.Objects;

/**
 * Static converters from a {@link PdfDocument} to Markdown or HTML.
 *
 * <p>Thread-safe (the methods are stateless static; the underlying
 * Rust call takes a borrowed {@code &PdfDocument}). Threads may convert
 * pages of one shared document concurrently; see the thread-safety note
 * on {@link PdfDocument} for the calls that run exclusively.
 *
 * <p>The per-page and whole-document converters use the default
 * conversion options; table extraction, image embedding and heading
 * inference are not tunable from this class.
 */
public final class MarkdownConverter {

    static {
        NativeLoader.ensureLoaded();
    }

    private MarkdownConverter() {
        // Static-only.
    }

    /**
     * Convert a single page to Markdown.
     *
     * @param doc       open {@link PdfDocument} (must not be closed).
     * @param pageIndex 0-based page index.
     * @return Markdown representation of the page.
     */
    public static String toMarkdown(PdfDocument doc, int pageIndex) {
        Objects.requireNonNull(doc, "doc");
        return doc.withHandle(nativePtr -> nativeToMarkdownPage(nativePtr, pageIndex));
    }

    /**
     * Convert the entire document to Markdown.
     *
     * @param doc open {@link PdfDocument} (must not be closed).
     * @return Markdown representation of the whole document.
     */
    public static String toMarkdown(PdfDocument doc) {
        Objects.requireNonNull(doc, "doc");
        return doc.withHandle(nativePtr -> nativeToMarkdownAll(nativePtr));
    }

    /**
     * Convert a single page to HTML.
     *
     * @param doc       open {@link PdfDocument} (must not be closed).
     * @param pageIndex 0-based page index.
     * @return HTML representation of the page.
     */
    public static String toHtml(PdfDocument doc, int pageIndex) {
        Objects.requireNonNull(doc, "doc");
        return doc.withHandle(nativePtr -> nativeToHtmlPage(nativePtr, pageIndex));
    }

    /**
     * Convert the entire document to HTML.
     *
     * @param doc open {@link PdfDocument} (must not be closed).
     * @return HTML representation of the whole document.
     */
    public static String toHtml(PdfDocument doc) {
        Objects.requireNonNull(doc, "doc");
        return doc.withHandle(nativePtr -> nativeToHtmlAll(nativePtr));
    }

    // ─────────────────────── native ────────────────────────

    private static native String nativeToMarkdownPage(long handle, int pageIndex);

    private static native String nativeToMarkdownAll(long handle);

    private static native String nativeToHtmlPage(long handle, int pageIndex);

    private static native String nativeToHtmlAll(long handle);
}
