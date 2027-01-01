package fyi.oxide.pdf;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import fyi.oxide.pdf.exception.PdfException;
import fyi.oxide.pdf.text.ReadingOrder;
import fyi.oxide.pdf.text.TextChar;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.stream.Collectors;
import org.json.JSONArray;
import org.json.JSONObject;
import org.json.JSONTokener;
import org.junit.jupiter.api.Test;

/**
 * The document and page reads, the conversion options, the content-stream
 * text order and the declared font metrics are reachable from Java. Surface
 * only: each method exists, answers in its shape on the shared synthetic
 * fixture, and one value round-trips; semantics are tested in Rust.
 */
class ReadsOptionsAndTextOrderTest {

    private static final Path FIXTURE = Paths.get("..")
            .resolve("tests")
            .resolve("fixtures")
            .resolve("read_surface.pdf")
            .toAbsolutePath()
            .normalize();

    private static String shape(String json) {
        Object v = new JSONTokener(json).nextValue();
        if (v == JSONObject.NULL) return "null";
        if (v instanceof JSONObject) return "object";
        if (v instanceof JSONArray) return "array";
        if (v instanceof Number) return "number";
        if (v instanceof String) return "string";
        return "other";
    }

    @Test
    void everyDocumentAndPageReadAnswersInItsShape() {
        try (PdfDocument doc = PdfDocument.open(FIXTURE)) {
            Map<String, Supplier<String>> documentReads = Map.ofEntries(
                    Map.entry("object:effectiveMetadata", doc::effectiveMetadataJson),
                    Map.entry("array:fileIdentifier", doc::fileIdentifierJson),
                    Map.entry("null:optionalContent", doc::optionalContentJson),
                    Map.entry("array:documentAdditionalActions", doc::documentAdditionalActionsJson),
                    Map.entry("array:signatureFieldConstraints", doc::signatureFieldConstraintsJson),
                    Map.entry("array:pdfExtensions", doc::pdfExtensionsJson),
                    Map.entry("array:collectionItems", doc::collectionItemsJson),
                    Map.entry("array:alternatePresentations", doc::alternatePresentationsJson),
                    Map.entry("array:relatedFiles", doc::relatedFilesJson),
                    Map.entry("array:documentJavascript", doc::documentJavascriptJson),
                    Map.entry("null:webCapture", doc::webCaptureJson),
                    Map.entry("array:associatedFiles", doc::associatedFilesJson),
                    Map.entry("array:pieceInfo", doc::pieceInfoJson));
            documentReads.forEach(
                    (key, read) -> assertThat(shape(read.get())).as(key).isEqualTo(key.split(":")[0]));
            Map<String, Function<Integer, String>> pageReads = Map.ofEntries(
                    Map.entry("null:pageXmpMetadata", doc::pageXmpMetadataJson),
                    Map.entry("null:pageThumbnail", doc::pageThumbnailJson),
                    Map.entry("object:pageTransition", doc::pageTransitionJson),
                    Map.entry("number:pageUserUnit", doc::pageUserUnitJson),
                    Map.entry("string:pageTabOrder", doc::pageTabOrderJson),
                    Map.entry("number:pageDisplayDuration", doc::pageDisplayDurationJson),
                    Map.entry("object:pageLastModified", doc::pageLastModifiedJson),
                    Map.entry("array:pageFontDescriptors", doc::pageFontDescriptorsJson),
                    Map.entry("array:pageViewports", doc::pageViewportsJson),
                    Map.entry("null:separationInfo", doc::separationInfoJson),
                    Map.entry("null:pageBoxColorInfo", doc::pageBoxColorInfoJson),
                    Map.entry("array:pageAdditionalActions", doc::pageAdditionalActionsJson),
                    Map.entry("array:threeD", doc::threeDJson),
                    Map.entry("array:richMedia", doc::richMediaJson),
                    Map.entry("array:associatedFilesOfPage", doc::associatedFilesJson),
                    Map.entry("array:pieceInfoOfPage", doc::pieceInfoJson));
            pageReads.forEach(
                    (key, read) -> assertThat(shape(read.apply(0))).as(key).isEqualTo(key.split(":")[0]));
            assertThat(new JSONArray(doc.nameTreeJson("Dests")).getJSONObject(0).getString("name"))
                    .isEqualTo("Intro");
            assertThat(shape(doc.structureElementByIdJson("no-such-id"))).isEqualTo("null");
            assertThat(new JSONArray(doc.pieceInfoJson()).getJSONObject(0).getString("application"))
                    .isEqualTo("SyntheticApp");
            assertThatThrownBy(() -> doc.nameTreeJson("NoSuchTree")).isInstanceOf(PdfException.class);
        }
    }

    @Test
    void theReadsRoundTripTheFixtureValues() {
        try (PdfDocument doc = PdfDocument.open(FIXTURE)) {
            assertThat(new JSONObject(doc.effectiveMetadataJson()).getString("title"))
                    .isEqualTo("Read surface");
            assertThat(Double.parseDouble(doc.pageUserUnitJson(0))).isEqualTo(2.0);
            assertThat(doc.pageTabOrderJson(0)).isEqualTo("\"Structure\"");
        }
    }

    @Test
    void theConversionsTakeOptionsAndRefuseAnUnknownOne() {
        try (PdfDocument doc = PdfDocument.open(FIXTURE)) {
            Map<String, Object> off = Map.of("include_artifacts", false);
            assertThat(doc.toPlainText(0, Map.of())).contains("Running header");
            for (String out : List.of(
                    doc.toMarkdown(0, off),
                    doc.toHtml(0, off),
                    doc.toPlainText(0, off),
                    doc.toMarkdown(off),
                    doc.toHtml(off),
                    doc.toPlainText(off))) {
                assertThat(out).doesNotContain("Running header").contains("Ledger");
            }
            assertThatThrownBy(() -> doc.toHtml(0, Map.of("include_artefacts", false)))
                    .isInstanceOf(PdfException.class);
            // A negative page is refused, not read as every page.
            assertThatThrownBy(() -> doc.toMarkdown(-1, Map.of())).isInstanceOf(PdfException.class);
            assertThatThrownBy(() -> doc.toHtml(-1, Map.of())).isInstanceOf(PdfException.class);
            assertThatThrownBy(() -> doc.toPlainText(-1, Map.of())).isInstanceOf(PdfException.class);
        }
    }

    @Test
    void spansAndCharsComeInContentStreamOrderWithTheirMetrics() {
        try (PdfDocument doc = PdfDocument.open(FIXTURE)) {
            PdfPage page = doc.page(0);
            JSONArray spans = new JSONArray(page.spansJson(ReadingOrder.CONTENT_STREAM));
            List<String> drawn = new ArrayList<>();
            long last = -1;
            for (int i = 0; i < spans.length(); i++) {
                JSONObject s = spans.getJSONObject(i);
                String text = s.getString("text");
                if (List.of("tail", "Title", "Bo", "dy").contains(text)) drawn.add(text);
                assertThat(s.getLong("sequence")).isGreaterThan(last);
                last = s.getLong("sequence");
            }
            assertThat(drawn).containsExactly("tail", "Title", "Bo", "dy");
            JSONArray chars = new JSONArray(page.charsJson(ReadingOrder.TOP_TO_BOTTOM));
            boolean found = false;
            for (int i = 0; i < chars.length(); i++) {
                JSONObject c = chars.getJSONObject(i);
                assertThat(c.getInt("render_mode")).isBetween(0, 7);
                assertThat(c.getJSONObject("color").has("r")).isTrue();
                assertThat(c.isNull("stroke_color")
                                || c.getJSONObject("stroke_color").has("g"))
                        .isTrue();
                if (c.getString("char").equals("L")) {
                    found = true;
                    assertThat(c.getDouble("font_ascent")).isBetween(0.7999, 0.8001);
                    assertThat(c.getDouble("font_descent")).isBetween(-0.2001, -0.1999);
                    assertThat(c.getDouble("rendered_advance")).isPositive();
                }
            }
            assertThat(found).isTrue();
            assertThatThrownBy(() -> page.charsJson(ReadingOrder.COLUMN_AWARE)).isInstanceOf(PdfException.class);
        }
    }

    @Test
    void charsAreReadWithoutToUnicodeWhenAsked() {
        try (PdfDocument doc = PdfDocument.open(FIXTURE.resolveSibling("to_unicode_one_letter_off.pdf"))) {
            PdfPage page = doc.page(0);
            assertThat(text(page.chars())).isEqualTo("tbu");
            assertThat(text(page.chars(true))).isEqualTo("tbu");
            assertThat(text(page.chars(false))).isEqualTo("sat");
            assertThat(text(page.charsJson(ReadingOrder.CONTENT_STREAM))).isEqualTo("tbu");
            assertThat(text(page.charsJson(ReadingOrder.CONTENT_STREAM, false))).isEqualTo("sat");
        }
    }

    private static String text(List<TextChar> chars) {
        return chars.stream().map(TextChar::asString).collect(Collectors.joining());
    }

    private static String text(String json) {
        StringBuilder text = new StringBuilder();
        for (Object c : new JSONArray(json)) text.append(((JSONObject) c).getString("char"));
        return text.toString();
    }
}
