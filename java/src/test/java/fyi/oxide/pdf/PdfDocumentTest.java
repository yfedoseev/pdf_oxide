/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import fyi.oxide.pdf.exception.PdfEncryptedException;
import fyi.oxide.pdf.exception.PdfInvalidStateException;
import fyi.oxide.pdf.exception.PdfIoException;
import fyi.oxide.pdf.exception.PdfParseException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * Smoke tests for {@link PdfDocument} that validate the native side
 * end-to-end. Requires {@code -Dfyi.oxide.pdf.lib.path=…} pointing at
 * a pre-built {@code libpdf_oxide_jni.so} (the Maven {@code dev}
 * profile produces it via {@code questdb/rust-maven-plugin}; the
 * default Surefire config in {@code pom.xml} points at
 * {@code ../target/release/libpdf_oxide_jni.so}).
 *
 * <p>Fixtures are pdf_oxide's existing {@code tests/fixtures/} from
 * the workspace root; we resolve them relative to the project basedir.
 */
class PdfDocumentTest {

    private static Path fixturesDir;

    @BeforeAll
    static void resolveFixtures() {
        // java/src/test/java/... → java/ → ../tests/fixtures/
        fixturesDir = Paths.get("..")
                .resolve("tests")
                .resolve("fixtures")
                .toAbsolutePath()
                .normalize();
        // Skip the entire class if the fixture path doesn't exist — useful
        // when the tests run from a non-workspace context (Maven Central
        // standalone consumer). Won't happen in our CI.
        org.junit.jupiter.api.Assumptions.assumeTrue(
                Files.isDirectory(fixturesDir),
                "fixtures dir not present (skipping native-bound tests): " + fixturesDir);
    }

    @Test
    void openAndCloseSimplePdf() {
        Path simple = fixturesDir.resolve("simple.pdf");
        try (PdfDocument doc = PdfDocument.open(simple)) {
            assertThat(doc.isOpen()).isTrue();
            assertThat(doc.pageCount()).isGreaterThan(0);
        }
    }

    @Test
    void closeIsIdempotent() {
        Path simple = fixturesDir.resolve("simple.pdf");
        PdfDocument doc = PdfDocument.open(simple);
        try {
            assertThat(doc.isOpen()).isTrue();
            doc.close();
            assertThat(doc.isOpen()).isFalse();
            // Second + third close: no exception, no JVM crash.
            doc.close();
            doc.close();
        } finally {
            // safety net even if asserts above throw
            doc.close();
        }
    }

    @Test
    void operationsOnClosedHandleThrowInvalidState() {
        Path simple = fixturesDir.resolve("simple.pdf");
        PdfDocument doc = PdfDocument.open(simple);
        doc.close();
        assertThatThrownBy(doc::pageCount)
                .isInstanceOf(PdfInvalidStateException.class)
                .hasMessageContaining("closed");
        assertThatThrownBy(() -> doc.extractText(0)).isInstanceOf(PdfInvalidStateException.class);
    }

    @Test
    void extractTextOnHelloStructureReturnsContent() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(hello), "hello_structure.pdf not present");
        try (PdfDocument doc = PdfDocument.open(hello)) {
            String text = doc.extractText(0);
            assertThat(text).isNotEmpty();
            assertThat(text).containsIgnoringCase("hello");
        }
    }

    @Test
    @org.junit.jupiter.api.Tag("legacy-crypto")
    void encryptedPdfTextWithoutItsPasswordThrowsTheEncryptionException() {
        Path enc = fixturesDir.resolve("encrypted_needs_password.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(enc), "encrypted fixture not present");
        try (PdfDocument doc = PdfDocument.open(enc)) {
            // open succeeded (it just parsed metadata). A document still locked
            // after the empty password is tried refuses its text: empty text
            // would read as a blank page.
            assertThatThrownBy(() -> doc.extractText(0))
                    .isInstanceOf(fyi.oxide.pdf.exception.PdfEncryptedException.class);
        }
    }

    @Test
    void nonexistentFileThrowsIoException() {
        Path missing = fixturesDir.resolve("__does_not_exist__.pdf");
        assertThatThrownBy(() -> PdfDocument.open(missing)).isInstanceOf(PdfIoException.class);
    }

    @Test
    @org.junit.jupiter.api.Tag("legacy-crypto")
    void authenticateWithWrongPasswordReturnsFalse() {
        Path enc = fixturesDir.resolve("encrypted_needs_password.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(enc), "encrypted fixture not present");
        try (PdfDocument doc = PdfDocument.open(enc)) {
            assertThat(doc.authenticate("totally-wrong-password")).isFalse();
        }
    }

    @Test
    @org.junit.jupiter.api.Tag("legacy-crypto")
    void authenticateWithEmptyPasswordOnNonPasswordedEncryptionReturnsTrue() {
        // encrypted_cid_truetype.pdf is encrypted but with an empty user
        // password — authenticate("") should still return true (the
        // PdfDocument may have already auto-authenticated on open()).
        Path enc = fixturesDir.resolve("encrypted_cid_truetype.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(enc), "encrypted_cid_truetype.pdf not present");
        try (PdfDocument doc = PdfDocument.open(enc)) {
            assertThat(doc.authenticate("")).isTrue();
        }
    }

    @Test
    void authenticateOnUnencryptedDocReturnsTrue() {
        Path simple = fixturesDir.resolve("simple.pdf");
        try (PdfDocument doc = PdfDocument.open(simple)) {
            // Unencrypted PDFs return true regardless of the password.
            assertThat(doc.authenticate("anything")).isTrue();
            assertThat(doc.authenticate(new byte[0])).isTrue();
        }
    }

    @Test
    @org.junit.jupiter.api.Tag("legacy-crypto")
    void openWithWrongPasswordThrowsEncrypted() {
        Path enc = fixturesDir.resolve("encrypted_needs_password.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(enc), "encrypted fixture not present");
        assertThatThrownBy(() -> PdfDocument.open(enc, "wrong"))
                .isInstanceOf(PdfEncryptedException.class)
                .hasMessageContaining("wrong password");
    }

    @Test
    @org.junit.jupiter.api.Tag("legacy-crypto")
    void openWithEmptyPasswordOnNonPasswordedEncryptionWorks() {
        Path enc = fixturesDir.resolve("encrypted_cid_truetype.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(enc), "encrypted_cid_truetype.pdf not present");
        try (PdfDocument doc = PdfDocument.open(enc, "")) {
            assertThat(doc.pageCount()).isGreaterThan(0);
        }
    }

    @Test
    void autoExtractorExtractPageTypedReturnsAutoResult() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(hello), "hello_structure.pdf not present");
        try (PdfDocument doc = PdfDocument.open(hello)) {
            AutoExtractor extractor = AutoExtractor.of(doc);
            fyi.oxide.pdf.auto.AutoResult r = extractor.extractPage(0);
            assertThat(r).isNotNull();
            assertThat(r.text()).isNotEmpty();
            assertThat(r.text()).containsIgnoringCase("hello");
            assertThat(r.confidence()).isBetween(0.0, 1.0);
            assertThat(r.regions()).isNotNull();
        }
    }

    @Test
    void autoExtractorExtractDocumentTypedReturnsAutoResult() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(hello), "hello_structure.pdf not present");
        try (PdfDocument doc = PdfDocument.open(hello)) {
            AutoExtractor extractor = AutoExtractor.of(doc);
            fyi.oxide.pdf.auto.AutoResult r = extractor.extractDocument();
            assertThat(r).isNotNull();
            assertThat(r.text()).isNotEmpty();
            assertThat(r.pagesNeedingOcr()).isNotNull();
        }
    }

    @Test
    void autoExtractorExtractPageJsonContainsRichShape() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(hello), "hello_structure.pdf not present");
        try (PdfDocument doc = PdfDocument.open(hello)) {
            AutoExtractor extractor = AutoExtractor.of(doc);
            String json = extractor.extractPageJson(0);
            assertThat(json).isNotEmpty();
            assertThat(json).startsWith("{").endsWith("}");
            assertThat(json).contains("\"page\"");
            assertThat(json).contains("\"text\"");
            assertThat(json).contains("\"regions\"");
            assertThat(json).contains("\"confidence\"");
            assertThat(json).contains("\"reason\"");
        }
    }

    @Test
    void autoExtractorExtractDocumentJsonAlsoWorks() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(hello), "hello_structure.pdf not present");
        try (PdfDocument doc = PdfDocument.open(hello)) {
            AutoExtractor extractor = AutoExtractor.of(doc);
            String json = extractor.extractDocumentJson();
            assertThat(json).isNotEmpty().startsWith("{").endsWith("}");
        }
    }

    @Test
    void autoExtractorExtractAutoPageReturnsResult() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(hello), "hello_structure.pdf not present");
        try (PdfDocument doc = PdfDocument.open(hello)) {
            AutoExtractor extractor = AutoExtractor.of(doc);
            fyi.oxide.pdf.auto.AutoResult r = extractor.extractAutoPage(0);
            assertThat(r).isNotNull();
            assertThat(r.text()).isNotEmpty();
            assertThat(r.text()).containsIgnoringCase("hello");
            assertThat(r.reason()).isEqualTo(fyi.oxide.pdf.auto.ExtractReason.OK);
        }
    }

    @Test
    void autoExtractorSimplifiedSurfaceReportsTheCoresResultNotConstants() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        Path blank = fixturesDir.resolve("simple.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(
                Files.exists(hello) && Files.exists(blank), "fixtures not present");
        for (Path file : new Path[] {hello, blank}) {
            try (PdfDocument doc = PdfDocument.open(file)) {
                AutoExtractor extractor = AutoExtractor.of(doc);
                fyi.oxide.pdf.auto.AutoResult simple = extractor.extractAutoPage(0);
                fyi.oxide.pdf.auto.AutoResult typed = extractor.extractPage(0);
                assertThat(simple.reason()).as(file.toString()).isEqualTo(typed.reason());
                assertThat(simple.confidence()).as(file.toString()).isEqualTo(typed.confidence());
                assertThat(simple.ocrUsed()).as(file.toString()).isEqualTo(typed.ocrUsed());
                assertThat(simple.regions()).as(file.toString()).hasSameSizeAs(typed.regions());
                fyi.oxide.pdf.auto.AutoResult whole = extractor.extractAutoDocument();
                assertThat(whole.confidence())
                        .as(file.toString())
                        .isEqualTo(extractor.extractDocument().confidence());
            }
        }
    }

    @Test
    void autoExtractorExtractTextConcatenatesPages() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(hello), "hello_structure.pdf not present");
        try (PdfDocument doc = PdfDocument.open(hello)) {
            AutoExtractor extractor = AutoExtractor.of(doc);
            String all = extractor.extractText();
            assertThat(all).isNotEmpty();
            assertThat(all).containsIgnoringCase("hello");
            // Per-page split also works
            assertThat(extractor.extractTextForPage(0)).isNotEmpty();
        }
    }

    @Test
    void autoExtractorClassifyDocumentReturnsList() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(hello), "hello_structure.pdf not present");
        try (PdfDocument doc = PdfDocument.open(hello)) {
            AutoExtractor extractor = AutoExtractor.of(doc);
            java.util.List<fyi.oxide.pdf.auto.PageClass> kinds = extractor.classifyDocumentKinds();
            assertThat(kinds).isNotNull();
            assertThat(kinds).hasSize(doc.pageCount());
        }
    }

    @Test
    void autoExtractorClassifyPageReturnsKind() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(hello), "hello_structure.pdf not present");
        try (PdfDocument doc = PdfDocument.open(hello)) {
            AutoExtractor extractor = AutoExtractor.of(doc);
            fyi.oxide.pdf.auto.PageClass cls = extractor.classifyPageKind(0);
            // hello_structure.pdf has native text → TEXT_LAYER expected.
            assertThat(cls).isIn(fyi.oxide.pdf.auto.PageClass.TEXT_LAYER, fyi.oxide.pdf.auto.PageClass.MIXED);
        }
    }

    @Test
    void extractTextAutoOnNativeTextDocReturnsContent() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(hello), "hello_structure.pdf not present");
        try (PdfDocument doc = PdfDocument.open(hello)) {
            String text = doc.extractTextAuto(0);
            // For a born-digital PDF, extractTextAuto should match
            // extractText since no OCR is needed.
            assertThat(text).isNotEmpty();
            assertThat(text).containsIgnoringCase("hello");
        }
    }

    @Test
    void extractTextAutoGracefulFallbackWhenOcrUnavailable() {
        // The .so under test is built WITHOUT the `ocr` Cargo feature.
        // On a scanned-image PDF, extractTextAuto must gracefully fall
        // back to the native text-layer (empty string here), NOT throw
        // PdfOcrUnavailableException. This is the v0.3.51
        // feedback_extraction_graceful_fallback contract.
        Path simple = fixturesDir.resolve("simple.pdf");
        try (PdfDocument doc = PdfDocument.open(simple)) {
            // No exception — just an empty string for a no-text PDF.
            String text = doc.extractTextAuto(0);
            assertThat(text).isNotNull();
        }
    }

    @Test
    void searchFindsLiteralText() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(hello), "hello_structure.pdf not present");
        try (PdfDocument doc = PdfDocument.open(hello)) {
            java.util.List<fyi.oxide.pdf.search.SearchMatch> matches = doc.search("Hello");
            assertThat(matches).isNotNull().isNotEmpty();
            assertThat(matches.get(0).text()).containsIgnoringCase("hello");
            assertThat(matches.get(0).pageIndex()).isGreaterThanOrEqualTo(0);
            assertThat(matches.get(0).bbox()).isNotNull();
        }
    }

    @Test
    void searchCaseInsensitive() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(hello), "hello_structure.pdf not present");
        try (PdfDocument doc = PdfDocument.open(hello)) {
            java.util.List<fyi.oxide.pdf.search.SearchMatch> ci = doc.search("hello", true, false, 0);
            assertThat(ci).isNotEmpty();
        }
    }

    @Test
    void searchNonexistentReturnsEmpty() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(hello), "hello_structure.pdf not present");
        try (PdfDocument doc = PdfDocument.open(hello)) {
            assertThat(doc.search("xyzzyq42notthere")).isEmpty();
        }
    }

    @Test
    void prepareSearchThenSearchFindsTerm() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(hello), "hello_structure.pdf not present");
        try (PdfDocument doc = PdfDocument.open(hello)) {
            doc.prepareSearch();
            assertThat(doc.search("Hello")).isNotEmpty();
        }
    }

    @Test
    void clearSearchIndexThenSearchStillFindsTerm() {
        Path hello = fixturesDir.resolve("hello_structure.pdf");
        org.junit.jupiter.api.Assumptions.assumeTrue(Files.exists(hello), "hello_structure.pdf not present");
        try (PdfDocument doc = PdfDocument.open(hello)) {
            doc.prepareSearch();
            doc.clearSearchIndex();
            assertThat(doc.search("Hello")).isNotEmpty();
        }
    }

    @Test
    void formFieldsReturnsNonNullList() {
        Path simple = fixturesDir.resolve("simple.pdf");
        try (PdfDocument doc = PdfDocument.open(simple)) {
            java.util.List<fyi.oxide.pdf.form.FormField> fields = doc.formFields();
            // simple.pdf has no AcroForm — list should be empty but
            // non-null. Contract: no exception, no crash.
            assertThat(fields).isNotNull();
        }
    }

    @Test
    void producerAndCreatorAreOptional() {
        Path simple = fixturesDir.resolve("simple.pdf");
        try (PdfDocument doc = PdfDocument.open(simple)) {
            // Both must return an Optional (may be empty or populated);
            // the contract is "no exception, no crash".
            assertThat(doc.producer()).isNotNull();
            assertThat(doc.creator()).isNotNull();
        }
    }

    @Test
    void malformedFileThrowsPdfParseException() throws Exception {
        // Construct a tiny non-PDF file in /tmp; pdf_oxide should
        // reject it with Error::InvalidHeader → PdfParseException.
        Path tmp = Files.createTempFile("pdf-oxide-jni-test-", ".pdf");
        Files.write(tmp, new byte[] {'N', 'O', 'T', 'A', 'P', 'D', 'F', '\n'});
        try {
            assertThatThrownBy(() -> PdfDocument.open(tmp)).isInstanceOf(PdfParseException.class);
        } finally {
            Files.deleteIfExists(tmp);
        }
    }

    /** One page, with {@code info} as the trailer's information dictionary. */
    private static byte[] pdfWithInfo(String info) {
        String[] objects = {
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>",
            info,
        };
        StringBuilder out = new StringBuilder("%PDF-1.7\n");
        int[] offsets = new int[objects.length];
        for (int i = 0; i < objects.length; i++) {
            offsets[i] = out.length();
            out.append(i + 1).append(" 0 obj\n").append(objects[i]).append("\nendobj\n");
        }
        int xref = out.length();
        out.append("xref\n0 ").append(objects.length + 1).append("\n0000000000 65535 f \n");
        for (int off : offsets) {
            out.append(String.format("%010d 00000 n \n", off));
        }
        out.append("trailer\n<< /Size ")
                .append(objects.length + 1)
                .append(" /Root 1 0 R /Info 4 0 R >>\nstartxref\n")
                .append(xref)
                .append("\n%%EOF\n");
        return out.toString().getBytes(java.nio.charset.StandardCharsets.ISO_8859_1);
    }

    @Test
    void documentInfoReadsTheInformationDictionary() {
        byte[] bytes = pdfWithInfo("<< /Title (Quarterly) /Author (Writer) /Creator (Editor) /Producer (Press) "
                + "/ModDate (D:20240102030405Z) >>");
        try (PdfDocument doc = PdfDocument.open(bytes)) {
            fyi.oxide.pdf.metadata.DocumentInfo info = doc.documentInfo();
            assertThat(info.title()).contains("Quarterly");
            assertThat(info.author()).contains("Writer");
            assertThat(info.creator()).contains("Editor");
            assertThat(info.producer()).contains("Press");
            assertThat(info.modificationDate()).contains("D:20240102030405Z");
            assertThat(info.subject()).isEmpty();
            assertThat(info.keywords()).isEmpty();
            assertThat(info.creationDate()).isEmpty();
        }
    }

    @Test
    void viewerSettingsJsonReadsTheCatalogEntries() {
        try (PdfDocument doc = PdfDocument.open(fixturesDir.resolve("viewer_settings_open_action.pdf"))) {
            org.json.JSONObject s = new org.json.JSONObject(doc.viewerSettingsJson());
            assertThat(s.getString("page_mode")).isEqualTo("UseOutlines");
            assertThat(s.getString("page_layout")).isEqualTo("TwoColumnLeft");
            assertThat(s.getJSONObject("preferences").getBoolean("hide_toolbar"))
                    .isTrue();
            assertThat(s.getJSONObject("preferences").getBoolean("right_to_left"))
                    .isTrue();
        }
    }

    @Test
    void openActionJsonIsTheDestinationTheDocumentOpensAt() {
        try (PdfDocument doc = PdfDocument.open(fixturesDir.resolve("viewer_settings_open_action.pdf"))) {
            org.json.JSONObject a = new org.json.JSONObject(doc.openActionJson().orElseThrow());
            assertThat(a.getString("kind")).isEqualTo("destination");
            org.json.JSONObject d = a.getJSONObject("destination");
            assertThat(d.getString("type")).isEqualTo("explicit");
            assertThat(d.getInt("page")).isZero();
            assertThat(d.getString("fit")).isEqualTo("Fit");
        }
        try (PdfDocument doc = PdfDocument.open(fixturesDir.resolve("simple.pdf"))) {
            assertThat(doc.openActionJson()).isEmpty();
        }
    }
}
