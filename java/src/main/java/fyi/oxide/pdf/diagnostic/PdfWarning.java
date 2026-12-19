package fyi.oxide.pdf.diagnostic;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import org.jspecify.annotations.NullMarked;
import org.jspecify.annotations.Nullable;

/**
 * One structured diagnostic raised while a document was parsed.
 *
 * <p>The JNI layer hands warnings across as a JSON array because JSON is the
 * right <em>wire</em> format — it is the frozen contract, and fields can be
 * added without touching a native signature. It is the wrong API format, so the
 * parse happens here rather than in every application.
 *
 * <p><strong>{@link #category()} is a {@link String} and deliberately not an
 * {@code enum}.</strong> The Rust {@code WarningCategory} it mirrors is
 * {@code #[non_exhaustive]} and gains variants in minor releases. A Java enum
 * would throw {@link IllegalArgumentException} from {@code valueOf} on the
 * first token it had never seen, turning a routine minor release into a crash
 * for every consumer. Compare against the {@code CATEGORY_*} constants when you
 * recognise a token, and pass anything else through.
 *
 * <p>A final class rather than a {@code record}: the binding targets Java 11,
 * where records do not exist. The accessors are the ones a record would
 * synthesise, so callers read it the same way (see {@code geometry.BBox}).
 *
 * @param category    the snake_case token, e.g. {@code "spec_violation"}; an
 *                    OPEN set, never matched exhaustively
 * @param page        the 0-based page index, or {@code null} for a
 *                    document-scoped warning (xref recovery, trailer parse).
 *                    {@code null} and {@code 0} are different answers, which is
 *                    why this is a boxed {@link Integer}
 * @param message     free-form text, matching the library's log output
 * @param specSection the ISO 32000-1 clause, e.g. {@code "7.3.8.1"}, or
 *                    {@code null} when the warning references none
 */
@NullMarked
public final class PdfWarning {

    private final String category;
    private final @Nullable Integer page;
    private final String message;
    private final @Nullable String specSection;

    /**
     * @param category    the snake_case token
     * @param page        the 0-based page index, or {@code null} when document-scoped
     * @param message     free-form text
     * @param specSection the ISO 32000-1 clause, or {@code null}
     */
    public PdfWarning(String category, @Nullable Integer page, String message, @Nullable String specSection) {
        this.category = category;
        this.page = page;
        this.message = message;
        this.specSection = specSection;
    }

    /** @return the snake_case category token */
    public String category() {
        return category;
    }

    /** @return the 0-based page index, or {@code null} for a document-scoped warning */
    public @Nullable Integer page() {
        return page;
    }

    /**
     * @return the 0-based page index, or {@link java.util.OptionalInt#empty()}
     *         for a document-scoped warning
     */
    public java.util.OptionalInt pageIndex() {
        return page == null ? java.util.OptionalInt.empty() : java.util.OptionalInt.of(page);
    }

    /** @return the free-form message */
    public String message() {
        return message;
    }

    /** @return the ISO 32000-1 clause, or {@code null} */
    public @Nullable String specSection() {
        return specSection;
    }

    /**
     * @return the ISO 32000-1 clause, or {@link java.util.Optional#empty()}
     *         when the warning references none
     */
    public java.util.Optional<String> specClause() {
        return java.util.Optional.ofNullable(specSection);
    }

    @Override
    public boolean equals(@Nullable Object o) {
        if (this == o) {
            return true;
        }
        if (!(o instanceof PdfWarning)) {
            return false;
        }
        PdfWarning w = (PdfWarning) o;
        return category.equals(w.category)
                && Objects.equals(page, w.page)
                && message.equals(w.message)
                && Objects.equals(specSection, w.specSection);
    }

    @Override
    public int hashCode() {
        return Objects.hash(category, page, message, specSection);
    }

    /** PDF spec violations during xref / stream / content-stream parsing. */
    public static final String CATEGORY_SPEC_VIOLATION = "spec_violation";
    /** Font has no {@code ToUnicode}; falling back to the AGL / CID chain. */
    public static final String CATEGORY_TO_UNICODE_MISSING = "to_unicode_missing";
    /** Xref table corrupt; reconstructed by scan. */
    public static final String CATEGORY_XREF_RECOVERY = "xref_recovery";
    /** Content stream exceeded the operator cap; truncated. */
    public static final String CATEGORY_OPERATOR_CAP_EXCEEDED = "operator_cap_exceeded";
    /** Type 3 font detected. */
    public static final String CATEGORY_TYPE3_FONT = "type3_font";
    /** Unexpected EOF while reading an object. */
    public static final String CATEGORY_EOF_PREMATURE = "eof_premature";
    /** Encryption / decryption related warning. */
    public static final String CATEGORY_ENCRYPTION = "encryption";
    /** Other font warnings. */
    public static final String CATEGORY_FONT = "font";

    /** True when the warning belongs to the document rather than to a page. */
    public boolean isDocumentScoped() {
        return page == null;
    }

    @Override
    public String toString() {
        return isDocumentScoped() ? "[" + category + "] " + message : "[" + category + "] p" + page + ": " + message;
    }

    /**
     * Parses the native layer's JSON array into records.
     *
     * <p>Every "nothing to report" shape is an empty list and not an exception:
     * a clean document is the common case, and a caller who learns to swallow an
     * exception here stops noticing the real ones.
     *
     * @param raw the JSON array; may be empty, {@code "[]"} or {@code "null"}
     * @return an unmodifiable list, never {@code null}
     * @throws JSONException if the payload is malformed or is not an array
     */
    public static List<PdfWarning> parseList(@Nullable String raw) {
        if (raw == null || raw.isBlank() || "[]".equals(raw) || "null".equals(raw)) {
            return List.of();
        }
        JSONArray arr = new JSONArray(raw);
        List<PdfWarning> out = new ArrayList<>(arr.length());
        for (int i = 0; i < arr.length(); i++) {
            JSONObject e = arr.getJSONObject(i);
            out.add(new PdfWarning(
                    e.optString("category", ""),
                    e.isNull("page") ? null : e.optIntegerObject("page", null),
                    e.optString("message", ""),
                    e.isNull("spec_section") ? null : e.optString("spec_section", null)));
        }
        return Collections.unmodifiableList(out);
    }
}
