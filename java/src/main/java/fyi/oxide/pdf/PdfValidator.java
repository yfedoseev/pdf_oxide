/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf;

import fyi.oxide.pdf.compliance.PdfALevel;
import fyi.oxide.pdf.compliance.PdfUaLevel;
import fyi.oxide.pdf.compliance.PdfXLevel;
import fyi.oxide.pdf.compliance.ValidationResult;
import fyi.oxide.pdf.internal.NativeLoader;
import java.util.Objects;

/**
 * Static façade for PDF/A · PDF/X · PDF/UA compliance validation
 * (v0.3.50).
 *
 * <p>{@link #isPdfA(PdfDocument, PdfALevel)} and
 * {@link #isPdfUa(PdfDocument, PdfUaLevel)} return just the verdict;
 * {@code validatePdfA}, {@code validatePdfX} and {@code validatePdfUa}
 * return a {@link ValidationResult} with every violation found.
 *
 * <p><b>Thread safety:</b> {@code validate*} takes a {@code &mut
 * PdfDocument} on the Rust side, so do not invoke concurrently
 * against the same document.
 */
public final class PdfValidator {

    static {
        NativeLoader.ensureLoaded();
    }

    private PdfValidator() {
        // Static-only.
    }

    /**
     * Quick PDF/A compliance check.
     *
     * @return true if the document conforms to {@code level}.
     * @throws fyi.oxide.pdf.exception.PdfUnsupportedException for
     *         PDF/A-4 levels (pdf_oxide supports PDF/A-1/2/3 only).
     */
    public static boolean isPdfA(PdfDocument doc, PdfALevel level) {
        Objects.requireNonNull(doc, "doc");
        Objects.requireNonNull(level, "level");
        return doc.withExclusiveHandle(nativePtr -> nativeIsPdfA(nativePtr, level.ordinal()));
    }

    /**
     * Quick PDF/UA compliance check.
     *
     * <p>Uses {@link PdfUaLevel#code()} rather than {@code .ordinal()}
     * because the cdylib wire format is {@code level == 2 ? UA-2 :
     * UA-1} — i.e. 1-indexed, not 0-indexed. See PdfUaLevel for the
     * source-of-truth integer encoding.
     */
    public static boolean isPdfUa(PdfDocument doc, PdfUaLevel level) {
        Objects.requireNonNull(doc, "doc");
        Objects.requireNonNull(level, "level");
        return doc.withExclusiveHandle(nativePtr -> nativeIsPdfUa(nativePtr, level.code()));
    }

    /** Validates against a PDF/A level and reports the verdict with every violation found. */
    public static ValidationResult validatePdfA(PdfDocument doc, PdfALevel level) {
        Objects.requireNonNull(doc, "doc");
        Objects.requireNonNull(level, "level");
        return parseViolations(doc.withExclusiveHandle(nativePtr -> nativeViolations(nativePtr, 0, level.ordinal())));
    }

    private static ValidationResult parseViolations(String text) {
        String[] lines = text.split("\n", -1);
        java.util.List<fyi.oxide.pdf.compliance.ValidationViolation> violations = new java.util.ArrayList<>();
        for (int i = 1; i < lines.length; i++) {
            int tab = lines[i].indexOf('\t');
            String rule = tab < 0 ? lines[i] : lines[i].substring(0, tab);
            String description = tab < 0 ? "" : lines[i].substring(tab + 1);
            violations.add(new fyi.oxide.pdf.compliance.ValidationViolation(rule, description, null));
        }
        return new ValidationResult("1".equals(lines[0]), violations);
    }

    /**
     * Validates against a PDF/X level and reports the verdict with every violation found.
     * Rules the validator does not check are listed as violations with the rule id
     * {@code UNCHECKED}, and a document is not reported valid while any rule is unchecked.
     *
     * @throws fyi.oxide.pdf.exception.PdfUnsupportedException for {@code X_6P} and {@code X_6N}.
     */
    public static ValidationResult validatePdfX(PdfDocument doc, PdfXLevel level) {
        Objects.requireNonNull(doc, "doc");
        Objects.requireNonNull(level, "level");
        return parseViolations(doc.withExclusiveHandle(nativePtr -> nativeViolations(nativePtr, 2, level.ordinal())));
    }

    /** Validates against a PDF/UA level and reports the verdict with every violation found. */
    public static ValidationResult validatePdfUa(PdfDocument doc, PdfUaLevel level) {
        Objects.requireNonNull(doc, "doc");
        Objects.requireNonNull(level, "level");
        return parseViolations(doc.withExclusiveHandle(nativePtr -> nativeViolations(nativePtr, 1, level.code())));
    }

    private static native boolean nativeIsPdfA(long handle, int levelOrdinal);

    private static native boolean nativeIsPdfUa(long handle, int levelOrdinal);

    private static native String nativeViolations(long handle, int kind, int level);
}
