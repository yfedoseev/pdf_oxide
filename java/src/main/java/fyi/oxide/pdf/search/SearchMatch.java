/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf.search;

import fyi.oxide.pdf.geometry.BBox;
import java.util.List;
import java.util.Objects;

/**
 * A single match in a {@link SearchResult}. Carries the matched text,
 * the page index where it was found, its bounding box on the page, the box
 * of each text run it touches, and whether those boxes were measured from
 * the glyphs.
 */
public final class SearchMatch {
    private final int pageIndex;
    private final BBox bbox;
    private final String text;
    private final List<BBox> spanBoxes;
    private final boolean bboxFromGlyphs;

    /** A match with one box, its own, not measured from glyphs. */
    public SearchMatch(int pageIndex, BBox bbox, String text) {
        this(pageIndex, bbox, text, List.of(bbox), false);
    }

    public SearchMatch(int pageIndex, BBox bbox, String text, List<BBox> spanBoxes, boolean bboxFromGlyphs) {
        this.pageIndex = pageIndex;
        this.bbox = Objects.requireNonNull(bbox, "bbox");
        this.text = Objects.requireNonNull(text, "text");
        this.spanBoxes = List.copyOf(Objects.requireNonNull(spanBoxes, "spanBoxes"));
        this.bboxFromGlyphs = bboxFromGlyphs;
    }

    /**
     * One box per text run the match touches, so one per line: highlight or
     * redact these, not {@link #bbox()}, which is their union and also covers
     * the text between lines.
     */
    public List<BBox> spanBoxes() {
        return spanBoxes;
    }

    /**
     * {@code false} when a run kept its whole box because its glyph positions
     * were not recorded (or it is right-to-left, rotated, vertical or
     * mirrored).
     */
    public boolean bboxFromGlyphs() {
        return bboxFromGlyphs;
    }

    public int pageIndex() {
        return pageIndex;
    }

    public BBox bbox() {
        return bbox;
    }

    public String text() {
        return text;
    }

    @Override
    public String toString() {
        return "SearchMatch[page=" + pageIndex + " bbox=" + bbox + " text=" + text + "]";
    }
}
