/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf;

import fyi.oxide.pdf.geometry.BBox;
import fyi.oxide.pdf.internal.NativeLoader;
import fyi.oxide.pdf.text.TextChar;
import fyi.oxide.pdf.text.TextLine;
import fyi.oxide.pdf.text.TextWord;
import java.util.List;
import java.util.Objects;

/**
 * A page within a {@link PdfDocument}, identified by its 0-based
 * page index.
 *
 * <p>{@code PdfPage} is a lightweight view — it holds no native
 * handle of its own; it borrows from its parent {@link PdfDocument}.
 * Calls on a {@code PdfPage} after the parent document's
 * {@link PdfDocument#close()} throw
 * {@link fyi.oxide.pdf.exception.PdfInvalidStateException}.
 *
 * <p>Construction is package-private: obtain a {@code PdfPage} via
 * {@link PdfDocument#page(int)} or by iterating
 * {@link PdfDocument#pages()}.
 */
public final class PdfPage {

    static {
        NativeLoader.ensureLoaded();
    }

    private final PdfDocument parent;
    private final int index;

    PdfPage(PdfDocument parent, int index) {
        this.parent = Objects.requireNonNull(parent, "parent");
        this.index = index;
    }

    /** @return owning document; useful for re-acquiring shared state. */
    public PdfDocument parent() {
        return parent;
    }

    /** @return 0-based page index. */
    public int index() {
        return index;
    }

    /** @return the {@code /MediaBox} entry in PDF user-space coordinates. */
    public BBox mediaBox() {
        return readBBox(true);
    }

    /** @return the {@code /CropBox}, which defaults to {@link #mediaBox()} when the page has none. */
    public BBox cropBox() {
        return readBBox(false);
    }

    /** @return page width in PDF user-space units. */
    public double width() {
        BBox m = mediaBox();
        return m.width();
    }

    /** @return page height in PDF user-space units. */
    public double height() {
        BBox m = mediaBox();
        return m.height();
    }

    /** @return clockwise page rotation in degrees (0, 90, 180, 270). */
    public int rotation() {
        return parent.withHandle(nativePtr -> nativeRotation(nativePtr, index));
    }

    /**
     * @return extracted text for this page (same as
     *         {@link PdfDocument#extractText(int)}).
     */
    public String text() {
        return parent.extractText(index);
    }

    /**
     * Extract text within a region of this page (PDF user-space
     * coordinates; y grows upward).
     *
     * @param region the rectangular region in PDF user-space.
     * @return text contained in the region.
     */
    public String text(BBox region) {
        java.util.Objects.requireNonNull(region, "region");
        return parent.withHandle(
                nativePtr -> nativeTextInRect(nativePtr, index, region.x0(), region.y0(), region.x1(), region.y1()));
    }

    /** @return list of words on this page, in reading order. */
    public List<TextWord> words() {
        return parent.withHandle(nativePtr -> nativeWords(nativePtr, index));
    }

    /** @return list of text lines on this page, in reading order. */
    public List<TextLine> lines() {
        return parent.withHandle(nativePtr -> nativeLines(nativePtr, index));
    }

    /** @return list of characters on this page, in reading order. */
    public List<TextChar> chars() {
        return chars(true);
    }

    /**
     * The characters on this page, in reading order, as {@link #chars()} gives them.
     *
     * @param useToUnicode {@code false} to read every font as one that has no
     *     {@code /ToUnicode}: by its encoding and by the tables of its own program. It is for a
     *     file whose {@code /ToUnicode} is known to be wrong; where the map is right, the text
     *     read without it is poorer.
     * @return list of characters on this page
     */
    public List<TextChar> chars(boolean useToUnicode) {
        return parent.withHandle(nativePtr -> nativeCharsWithOptions(nativePtr, index, useToUnicode));
    }

    /**
     * The page's characters as a JSON array of objects with the char, its box,
     * font, {@code ascent}, {@code descent}, {@code rendered_advance},
     * {@code matrix}, {@code sequence}, and {@code font_ascent} /
     * {@code font_descent} (the font's own metrics in em, {@code null} when it
     * declares none), the fill {@code color} and {@code stroke_color} as
     * {@code {r, g, b}} objects ({@code stroke_color} {@code null} when the
     * character does not record one), and the text rendering mode
     * {@code render_mode} (0 to 7; 3 and 7 paint nothing).
     *
     * @param order {@link fyi.oxide.pdf.text.ReadingOrder#TOP_TO_BOTTOM} or
     *     {@link fyi.oxide.pdf.text.ReadingOrder#CONTENT_STREAM} (sorted by
     *     {@code sequence}); another order throws.
     */
    public String charsJson(fyi.oxide.pdf.text.ReadingOrder order) {
        return charsJson(order, true);
    }

    /**
     * The page's characters in {@code order} as JSON, as
     * {@link #charsJson(fyi.oxide.pdf.text.ReadingOrder)} gives them.
     *
     * @param order the order, as there
     * @param useToUnicode as in {@link #chars(boolean)}
     */
    public String charsJson(fyi.oxide.pdf.text.ReadingOrder order, boolean useToUnicode) {
        java.util.Objects.requireNonNull(order, "order");
        return parent.withHandle(
                nativePtr -> nativeCharsJsonWithOptions(nativePtr, index, order.ordinal(), useToUnicode));
    }

    /**
     * The page's text spans in {@code order} as a JSON array of objects with
     * the text, box, font and {@code sequence};
     * {@link fyi.oxide.pdf.text.ReadingOrder#CONTENT_STREAM} gives one span per
     * text run, unmerged, in drawing order.
     */
    public String spansJson(fyi.oxide.pdf.text.ReadingOrder order) {
        java.util.Objects.requireNonNull(order, "order");
        return parent.withHandle(nativePtr -> nativeSpansJson(nativePtr, index, order.ordinal()));
    }

    /**
     * @return list of raster images embedded in this page. Each
     *         {@link fyi.oxide.pdf.image.ExtractedImage} carries the
     *         encoded bytes (JPEG or raw pixels per {@link
     *         fyi.oxide.pdf.image.ImageFormat}), pixel dimensions,
     *         and on-page placement bbox (zero-rect if unknown).
     */
    public List<fyi.oxide.pdf.image.ExtractedImage> images() {
        return parent.withHandle(nativePtr -> nativeImages(nativePtr, index));
    }

    /**
     * @return the images this page paints, in paint order, read without
     *         decoding any of them: each
     *         {@link fyi.oxide.pdf.image.ImageHandle} carries the size,
     *         colour space and depth its image dictionary declares and the
     *         box, rotation and matrix the page paints it under. An Indexed
     *         image reports the colour space {@code Indexed}; images
     *         {@link #images()} leaves out as too small are listed.
     */
    public List<fyi.oxide.pdf.image.ImageHandle> imageHandles() {
        Object[] packed = parent.withHandle(nativePtr -> nativeImageHandles(nativePtr, index));
        double[] n = (double[]) packed[0];
        String[] spaces = (String[]) packed[1];
        final int fields = 15;
        java.util.List<fyi.oxide.pdf.image.ImageHandle> out = new java.util.ArrayList<>(spaces.length);
        for (int i = 0; i < spaces.length; i++) {
            int o = i * fields;
            out.add(new fyi.oxide.pdf.image.ImageHandle(
                    (int) n[o],
                    (int) n[o + 1],
                    spaces[i],
                    (int) n[o + 2],
                    new fyi.oxide.pdf.geometry.BBox(n[o + 4], n[o + 5], n[o + 4] + n[o + 6], n[o + 5] + n[o + 7]),
                    (int) n[o + 3],
                    java.util.Arrays.copyOfRange(n, o + 8, o + 14),
                    n[o + 14] != 0.0));
        }
        return java.util.Collections.unmodifiableList(out);
    }

    /**
     * @return list of tables on this page. Each
     *         {@link fyi.oxide.pdf.table.Table} carries a flat
     *         list of cells with explicit row/column indices and
     *         spans.
     */
    public List<fyi.oxide.pdf.table.Table> tables() {
        return parent.withHandle(nativePtr -> nativeTables(nativePtr, index));
    }

    /**
     * @return list of annotations on this page (highlights, text
     *         notes, links, stamps, etc.). Annotations with subtypes
     *         not yet exposed by the binding bucket as
     *         {@link fyi.oxide.pdf.annotation.AnnotationType#OTHER}.
     */
    public List<fyi.oxide.pdf.annotation.Annotation> annotations() {
        return parent.withHandle(nativePtr -> nativeAnnotations(nativePtr, index));
    }

    @Override
    public String toString() {
        return "PdfPage[index=" + index + "]";
    }

    /**
     * Helper: read the {@code /MediaBox} or {@code /CropBox} via JNI.
     * The native side returns 4 doubles via a fresh {@code double[4]}
     * to keep the FFI surface tight (no need for a {@link BBox}
     * Java object to be constructible from JNI).
     */
    private BBox readBBox(boolean media) {
        double[] xy = parent.withHandle(nativePtr -> nativeReadBBox(nativePtr, index, media));
        return new BBox(xy[0], xy[1], xy[2], xy[3]);
    }

    // ─────────────────────── native ────────────────────────

    /** Returns {@code double[]{x0, y0, x1, y1}} for the requested box. */
    private static native double[] nativeReadBBox(long handle, int pageIndex, boolean media);

    private static native int nativeRotation(long handle, int pageIndex);

    private static native String nativeTextInRect(
            long handle, int pageIndex, double x0, double y0, double x1, double y1);

    private static native List<TextWord> nativeWords(long handle, int pageIndex);

    private static native List<TextLine> nativeLines(long handle, int pageIndex);

    private static native List<TextChar> nativeCharsWithOptions(long handle, int pageIndex, boolean useToUnicode);

    private static native String nativeCharsJsonWithOptions(
            long handle, int pageIndex, int order, boolean useToUnicode);

    private static native String nativeSpansJson(long handle, int pageIndex, int order);

    private static native List<fyi.oxide.pdf.image.ExtractedImage> nativeImages(long handle, int pageIndex);

    private static native Object[] nativeImageHandles(long handle, int pageIndex);

    private static native List<fyi.oxide.pdf.table.Table> nativeTables(long handle, int pageIndex);

    private static native List<fyi.oxide.pdf.annotation.Annotation> nativeAnnotations(long handle, int pageIndex);
}
