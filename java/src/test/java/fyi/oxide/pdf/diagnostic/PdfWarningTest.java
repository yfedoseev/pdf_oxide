package fyi.oxide.pdf.diagnostic;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.json.JSONException;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Structured diagnostics as native records.
 *
 * <p>The JNI layer hands warnings across as a JSON array because JSON is the
 * right WIRE format — it is the frozen contract, and fields can be added
 * without touching a native signature. It is the wrong API format: returning
 * the string would push the parsing burden onto every Java application.
 *
 * <p>The release-safety property is the unknown category. Rust's
 * {@code WarningCategory} is {@code #[non_exhaustive]} and gains variants in
 * minor releases, so {@code category} is a {@link String} and not an enum — an
 * enum's {@code valueOf} would throw on the first unseen token, which is
 * exactly the minor-release crash this issue exists to prevent.
 *
 * <p>These drive {@link PdfWarning#parseList} directly rather than a live
 * document, so they need no native library and can feed a category that does
 * not exist yet.
 */
class PdfWarningTest {

    @Test
    @DisplayName("an unknown category deserialises rather than throwing")
    void unknownWarningCategoryDeserialises() {
        String raw = "[{\"category\":\"a_category_from_a_future_release\","
                + "\"page\":3,"
                + "\"message\":\"something new happened\","
                + "\"spec_section\":\"9.9.9\"}]";

        List<PdfWarning> got = PdfWarning.parseList(raw);

        assertEquals(1, got.size());
        assertEquals("a_category_from_a_future_release", got.get(0).category());
        assertEquals(3, got.get(0).page());
    }

    @Test
    @DisplayName("structuredWarnings returns records, not a String")
    void returnsRecords() {
        String raw = "[{\"category\":\"spec_violation\","
                + "\"page\":0,"
                + "\"message\":\"SPEC VIOLATION: No newline after stream keyword\","
                + "\"spec_section\":\"7.3.8.1\"}]";

        PdfWarning w = PdfWarning.parseList(raw).get(0);

        assertEquals(PdfWarning.CATEGORY_SPEC_VIOLATION, w.category());
        assertEquals(0, w.page());
        assertEquals("7.3.8.1", w.specSection());
        assertFalse(w.isDocumentScoped());
    }

    @Test
    @DisplayName("a document-scoped warning has no page — null and 0 differ")
    void documentScopedWarningHasNoPage() {
        String raw = "[{\"category\":\"xref_recovery\","
                + "\"page\":null,"
                + "\"message\":\"Xref table corrupt; reconstructing\","
                + "\"spec_section\":null}]";

        PdfWarning w = PdfWarning.parseList(raw).get(0);

        assertNull(w.page(), "a boxed Integer is used precisely so this can be null");
        assertNull(w.specSection());
        assertTrue(w.isDocumentScoped());
    }

    @ParameterizedTest
    @ValueSource(strings = {"", "  ", "[]", "null"})
    @DisplayName("every empty payload is no warnings, not an error")
    void noWarningsIsNotAnError(String raw) {
        assertTrue(PdfWarning.parseList(raw).isEmpty());
    }

    @Test
    @DisplayName("a null payload is no warnings, not an NPE")
    void nullPayloadIsNotAnError() {
        assertTrue(PdfWarning.parseList(null).isEmpty());
    }

    @Test
    @DisplayName("unknown FIELDS are ignored, not just unknown categories")
    void unknownFieldsAreIgnored() {
        String raw = "[{\"category\":\"font\","
                + "\"page\":1,"
                + "\"message\":\"m\","
                + "\"spec_section\":null,"
                + "\"severity\":\"advisory\","
                + "\"introduced_in\":\"0.4.0\"}]";

        PdfWarning w = PdfWarning.parseList(raw).get(0);

        assertEquals(PdfWarning.CATEGORY_FONT, w.category());
        assertEquals(1, w.page());
    }

    @Test
    @DisplayName("a malformed payload is a real error")
    void malformedPayloadThrows() {
        // Without this, every permissive case above could be satisfied by a
        // parse that never fails and returns nothing.
        assertThrows(JSONException.class, () -> PdfWarning.parseList("[{\"category\":"));
        assertThrows(JSONException.class, () -> PdfWarning.parseList("{\"category\":\"font\"}"));
    }

    @Test
    @DisplayName("order and per-entry pages survive")
    void multipleWarningsKeepOrderAndPages() {
        String raw = "[{\"category\":\"type3_font\",\"page\":0,\"message\":\"a\",\"spec_section\":null},"
                + "{\"category\":\"encryption\",\"page\":2,\"message\":\"b\",\"spec_section\":null},"
                + "{\"category\":\"font\",\"page\":null,\"message\":\"c\",\"spec_section\":null}]";

        List<PdfWarning> got = PdfWarning.parseList(raw);

        assertEquals(3, got.size());
        assertEquals(
                List.of("a", "b", "c"),
                got.stream().map(PdfWarning::message).collect(java.util.stream.Collectors.toList()));
        assertEquals(2, got.get(1).page());
        assertNull(got.get(2).page());
    }

    @Test
    @DisplayName("the returned list is unmodifiable")
    void listIsUnmodifiable() {
        List<PdfWarning> got = PdfWarning.parseList("[{\"category\":\"font\",\"page\":0,\"message\":\"m\"}]");
        assertThrows(UnsupportedOperationException.class, () -> got.add(new PdfWarning("x", null, "y", null)));
    }

    @Test
    @DisplayName("toString omits the page when there is none")
    void toStringOmitsAbsentPage() {
        assertTrue(new PdfWarning("font", 4, "m", null).toString().contains("p4"));
        assertEquals("[xref_recovery] m", new PdfWarning("xref_recovery", null, "m", null).toString());
    }
}
