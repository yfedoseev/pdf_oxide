/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import fyi.oxide.pdf.exception.PdfIoException;
import org.junit.jupiter.api.Test;

/**
 * Core functional test-parity suite (Java) — mirrors the shared cross-language
 * spec ({@code docs/releases/plans/v0.3.61/core-test-parity-spec.md}) with the
 * idiomatic Java API. Every binding asserts the same behaviors.
 *
 * <p>Each case is self-contained: it builds its own input via
 * {@link Pdf#fromMarkdown(String)} and opens it from bytes, so there is no
 * fixture-file dependency.
 */
class CoreParityTest {

    private static final String MARKDOWN = "# Core Parity\n\nFunctional parity across all language bindings.\n";

    private static byte[] buildBytes() {
        try (Pdf pdf = Pdf.fromMarkdown(MARKDOWN)) {
            return pdf.save();
        }
    }

    private static PdfDocument open() {
        return PdfDocument.open(buildBytes());
    }

    @Test
    void openAndPageCount() {
        try (PdfDocument doc = open()) {
            assertThat(doc.pageCount()).isGreaterThanOrEqualTo(1);
        }
    }

    @Test
    void extractTextReturnsString() {
        try (PdfDocument doc = open()) {
            assertThat(doc.extractText(0)).isNotNull();
        }
    }

    @Test
    void convertMarkdownAndHtmlReturnStrings() {
        try (PdfDocument doc = open()) {
            assertThat(doc.toMarkdown(0)).isNotNull();
            assertThat(doc.toHtml(0)).isNotNull();
        }
    }

    @Test
    void searchReturnsList() {
        try (PdfDocument doc = open()) {
            assertThat(doc.search("parity")).isNotNull();
        }
    }

    @Test
    void structuredExtraction() {
        try (PdfDocument doc = open()) {
            assertThat(doc.extractStructured(0)).isNotNull();
        }
    }

    @Test
    void createPdfFromMarkdown() {
        byte[] bytes = buildBytes();
        assertThat(bytes).hasSizeGreaterThan(4);
        assertThat(new String(bytes, 0, 5, java.nio.charset.StandardCharsets.ISO_8859_1))
                .isEqualTo("%PDF-");
    }

    @Test
    void openFromBytesPageCount() {
        try (PdfDocument doc = PdfDocument.open(buildBytes())) {
            assertThat(doc.pageCount()).isGreaterThanOrEqualTo(1);
        }
    }

    @Test
    void openingMissingPathThrows() {
        assertThatThrownBy(() -> PdfDocument.open("/no/such/file/does/not/exist.pdf"))
                .isInstanceOf(PdfIoException.class);
    }

    @Test
    void versionIsMajorMinor() {
        try (PdfDocument doc = open()) {
            PdfDocument.Version v = doc.version();
            assertThat(v.major()).isEqualTo(1);
            assertThat(v.minor()).isBetween(0, 9);
        }
    }

    @Test
    void anUnencryptedDocumentIsNotEncrypted() {
        try (PdfDocument doc = open()) {
            assertThat(doc.isEncrypted()).isFalse();
        }
    }

    @Test
    void aGeneratedDocumentHasNoStructureTree() {
        try (PdfDocument doc = open()) {
            assertThat(doc.hasStructureTree()).isFalse();
        }
    }

    @Test
    void toPlainTextReadsTheWholeDocument() {
        try (PdfDocument doc = open()) {
            assertThat(doc.toPlainText()).contains("Functional parity across all language bindings");
        }
    }

    @Test
    void aPdfBuiltFromTextReadsBackTheText() {
        byte[] bytes;
        try (Pdf pdf = Pdf.fromText("Plain text built document")) {
            bytes = pdf.save();
        }
        try (PdfDocument doc = PdfDocument.open(bytes)) {
            assertThat(doc.toPlainText()).contains("Plain text built document");
        }
    }

    @Test
    void aFailureNamesTheOperationThatFailed() {
        byte[] garbage = "this is not a pdf".getBytes(java.nio.charset.StandardCharsets.UTF_8);
        fyi.oxide.pdf.exception.PdfException e = org.junit.jupiter.api.Assertions.assertThrows(
                fyi.oxide.pdf.exception.PdfException.class, () -> PdfDocument.open(garbage));
        assertThat(e.op()).isEqualTo("open");
    }

    private static byte[] pageWithCropBox() {
        String[] objects = {
            "<</Type/Catalog/Pages 2 0 R>>",
            "<</Type/Pages/Kids[3 0 R]/Count 1>>",
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 400 600]/CropBox[20 30 220 330]>>",
        };
        StringBuilder out = new StringBuilder("%PDF-1.4\n");
        int[] offsets = new int[objects.length];
        for (int i = 0; i < objects.length; i++) {
            offsets[i] = out.length();
            out.append(i + 1).append(" 0 obj\n").append(objects[i]).append("\nendobj\n");
        }
        int xref = out.length();
        out.append("xref\n0 ").append(objects.length + 1).append("\n0000000000 65535 f \n");
        for (int offset : offsets) {
            out.append(String.format("%010d 00000 n \n", offset));
        }
        out.append("trailer<</Size ")
                .append(objects.length + 1)
                .append("/Root 1 0 R>>\nstartxref\n")
                .append(xref)
                .append("\n%%EOF");
        return out.toString().getBytes(java.nio.charset.StandardCharsets.ISO_8859_1);
    }

    @Test
    void theCropBoxIsReadFromThePageNotCopiedFromTheMediaBox() {
        try (PdfDocument doc = PdfDocument.open(pageWithCropBox())) {
            fyi.oxide.pdf.geometry.BBox media = doc.page(0).mediaBox();
            fyi.oxide.pdf.geometry.BBox crop = doc.page(0).cropBox();
            assertThat(media.x1()).isEqualTo(400.0);
            assertThat(crop.x0()).isEqualTo(20.0);
            assertThat(crop.y0()).isEqualTo(30.0);
            assertThat(crop.x1()).isEqualTo(220.0);
            assertThat(crop.y1()).isEqualTo(330.0);
        }
    }

    @Test
    void aFailingPdfAReportsItsViolations() {
        try (PdfDocument doc = open()) {
            fyi.oxide.pdf.compliance.ValidationResult result =
                    fyi.oxide.pdf.PdfValidator.validatePdfA(doc, fyi.oxide.pdf.compliance.PdfALevel.A_1B);
            assertThat(result.valid()).isFalse();
            assertThat(result.violations()).isNotEmpty();
            assertThat(result.violations().get(0).description()).isNotBlank();
        }
    }

    @Test
    void anIncrementalSaveKeepsTheOriginalBytesAsItsPrefix() {
        byte[] original = buildBytes();
        try (DocumentEditor editor = DocumentEditor.open(original)) {
            byte[] saved = editor.saveIncremental();
            assertThat(saved.length).isGreaterThanOrEqualTo(original.length);
            assertThat(java.util.Arrays.copyOf(saved, original.length)).isEqualTo(original);
        }
    }

    private static byte[] twoPagesTwoBookmarks() {
        String[] objects = {
            "<</Type/Catalog/Pages 2 0 R/Outlines 5 0 R>>",
            "<</Type/Pages/Kids[3 0 R 4 0 R]/Count 2>>",
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]>>",
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]>>",
            "<</Type/Outlines/First 6 0 R/Last 7 0 R/Count 2>>",
            "<</Title(One)/Parent 5 0 R/Next 7 0 R/Dest[3 0 R/Fit]>>",
            "<</Title(Two)/Parent 5 0 R/Prev 6 0 R/Dest[4 0 R/Fit]>>",
        };
        StringBuilder out = new StringBuilder("%PDF-1.4\n");
        int[] offsets = new int[objects.length];
        for (int i = 0; i < objects.length; i++) {
            offsets[i] = out.length();
            out.append(i + 1).append(" 0 obj\n").append(objects[i]).append("\nendobj\n");
        }
        int xref = out.length();
        out.append("xref\n0 ").append(objects.length + 1).append("\n0000000000 65535 f \n");
        for (int offset : offsets) {
            out.append(String.format("%010d 00000 n \n", offset));
        }
        out.append("trailer<</Size ")
                .append(objects.length + 1)
                .append("/Root 1 0 R>>\nstartxref\n")
                .append(xref)
                .append("\n%%EOF");
        return out.toString().getBytes(java.nio.charset.StandardCharsets.ISO_8859_1);
    }

    @Test
    void splittingAtBookmarksGivesOneDocumentPerBookmark() {
        assertThat(Pdf.splitByBookmarksFromBytes(twoPagesTwoBookmarks(), 1).length)
                .isEqualTo(2);
    }

    @Test
    void anInstanceSplitRefusesADocumentWithoutBookmarksLikeTheStaticSplit() {
        fyi.oxide.pdf.split.SplitByBookmarksOptions opts = fyi.oxide.pdf.split.SplitByBookmarksOptions.builder()
                .withLevel(1)
                .build();
        try (Pdf pdf = Pdf.fromMarkdown(MARKDOWN)) {
            org.junit.jupiter.api.Assertions.assertThrows(
                    fyi.oxide.pdf.exception.PdfInvalidStateException.class, () -> pdf.splitByBookmarks(opts));
        }
    }

    @Test
    void searchTakesAnOptionsObject() {
        try (PdfDocument doc = open()) {
            fyi.oxide.pdf.search.SearchOptions options = fyi.oxide.pdf.search.SearchOptions.builder()
                    .withCaseSensitive(true)
                    .build();
            assertThat(doc.search("Functional", options)).isNotEmpty();
            assertThat(doc.search("FUNCTIONAL", options)).isEmpty();
        }
    }

    @Test
    void aFailureNamesThePublicMethodNotAnInternalHelper() {
        PdfDocument doc = open();
        doc.close();
        fyi.oxide.pdf.exception.PdfException e = org.junit.jupiter.api.Assertions.assertThrows(
                fyi.oxide.pdf.exception.PdfException.class,
                () -> fyi.oxide.pdf.PdfValidator.validatePdfA(doc, fyi.oxide.pdf.compliance.PdfALevel.A_1B));
        assertThat(e.op()).isEqualTo("validatePdfA");
    }
}
