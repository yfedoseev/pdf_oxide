/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf.image;

import fyi.oxide.pdf.geometry.BBox;
import java.util.Arrays;
import java.util.Objects;

/**
 * An image a page paints, read without decoding it
 * ({@link fyi.oxide.pdf.PdfPage#imageHandles()}): the size, colour space
 * and depth its dictionary declares, and where the page paints it.
 */
public final class ImageHandle {
    private final int width;
    private final int height;
    private final String colorSpace;
    private final int bitsPerComponent;
    private final BBox bbox;
    private final int rotation;
    private final double[] matrix;
    private final boolean inline;

    public ImageHandle(
            int width,
            int height,
            String colorSpace,
            int bitsPerComponent,
            BBox bbox,
            int rotation,
            double[] matrix,
            boolean inline) {
        this.width = width;
        this.height = height;
        this.colorSpace = Objects.requireNonNull(colorSpace, "colorSpace");
        this.bitsPerComponent = bitsPerComponent;
        this.bbox = Objects.requireNonNull(bbox, "bbox");
        this.rotation = rotation;
        Objects.requireNonNull(matrix, "matrix");
        if (matrix.length != 6) {
            throw new IllegalArgumentException("a matrix has six entries, got " + matrix.length);
        }
        this.matrix = matrix.clone();
        this.inline = inline;
    }

    /** @return the image's {@code /Width} in samples. */
    public int width() {
        return width;
    }

    /** @return the image's {@code /Height} in samples. */
    public int height() {
        return height;
    }

    /** @return the colour space name ({@code DeviceRGB}, {@code ICCBased}, {@code Indexed}, ...). */
    public String colorSpace() {
        return colorSpace;
    }

    /** @return bits per component. */
    public int bitsPerComponent() {
        return bitsPerComponent;
    }

    /** @return where the image is drawn on the page, in PDF user space. */
    public BBox bbox() {
        return bbox;
    }

    /** @return rotation on the page in degrees, from the matrix; 0 when upright. */
    public int rotation() {
        return rotation;
    }

    /** @return a copy of the matrix {@code [a b c d e f]} the image is painted under. */
    public double[] matrix() {
        return matrix.clone();
    }

    /** @return whether the image is an inline image ({@code BI ... EI}). */
    public boolean isInline() {
        return inline;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof ImageHandle)) return false;
        ImageHandle h = (ImageHandle) o;
        return width == h.width
                && height == h.height
                && bitsPerComponent == h.bitsPerComponent
                && rotation == h.rotation
                && inline == h.inline
                && colorSpace.equals(h.colorSpace)
                && bbox.equals(h.bbox)
                && Arrays.equals(matrix, h.matrix);
    }

    @Override
    public int hashCode() {
        return 31 * Objects.hash(width, height, colorSpace, bitsPerComponent, bbox, rotation, inline)
                + Arrays.hashCode(matrix);
    }

    @Override
    public String toString() {
        return "ImageHandle[" + colorSpace + " " + width + "x" + height + " bbox=" + bbox + " rotation=" + rotation
                + (inline ? " inline" : "") + "]";
    }
}
