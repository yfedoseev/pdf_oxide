// pdf_oxide — idiomatic C++17 RAII bindings over the C ABI.
//
// Header-only: every method is a thin inline wrapper around the C functions in
// <pdf_oxide_c/pdf_oxide.h>. Handles are owned (move-only); C strings/buffers
// returned by the core are copied into std::string and freed via free_string().
//
// API surface mirrors the other language bindings (Go/C#/Ruby). Coverage is
// asserted by tests/test_api_coverage.cpp (one test per public method).
#ifndef PDF_OXIDE_HPP
#define PDF_OXIDE_HPP

extern "C" {
#include <pdf_oxide_c/pdf_oxide.h>
}

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pdf_oxide {

/// Thrown on any non-success C-ABI error code. Build it right after the failing
/// call: for a nonzero code it reads the reason the core gave for that failure
/// on this thread. Code 0 marks a failure the binding detected itself, which
/// has no core reason.
class Error : public std::runtime_error {
  public:
    explicit Error(int32_t code, const std::string& op)
        : Error(code, op, code == 0 ? std::string() : last_reason()) {}
    int32_t code() const noexcept { return code_; }
    /// The core's explanation of the failure, or empty when it gave none.
    const std::string& reason() const noexcept { return reason_; }

  private:
    Error(int32_t code, const std::string& op, std::string reason)
        : std::runtime_error("pdf_oxide: " + op + " failed (error code " +
                             std::to_string(code) + ")" +
                             (reason.empty() ? std::string() : ": " + reason)),
          code_(code), reason_(std::move(reason)) {}

    static std::string last_reason() {
        char* reason = pdf_oxide_last_error_message();
        if (reason == nullptr)
            return std::string();
        std::string out(reason);
        free_string(reason);
        return out;
    }

    int32_t code_;
    std::string reason_;
};

namespace detail {

/// A string for a `const char*` parameter. The core reads one up to its first
/// NUL, so a string with a NUL inside is refused, not cut there.
inline const char* c_str(const std::string& s) {
    if (s.find('\0') != std::string::npos) {
        throw Error(0, "passing a string with a NUL inside");
    }
    return s.c_str();
}

/// Take ownership of a C string return, copy to std::string, free it.
/// Throws Error(code, op) when `s` is null (the C ABI's failure signal).
inline std::string take_string(char* s, int32_t code, const char* op) {
    if (s == nullptr) {
        throw Error(code, op);
    }
    std::string out(s);
    free_string(s);
    return out;
}

/// Take a C string return that may be absent: the C ABI signals "no value"
/// with a null return and code 0, and a failure with a null return and a
/// non-zero code. Absent gives `std::nullopt`; a failure throws.
inline std::optional<std::string> take_optional_string(char* s, int32_t code,
                                                       const char* op) {
    if (s == nullptr) {
        if (code != 0) {
            throw Error(code, op);
        }
        return std::nullopt;
    }
    std::string out(s);
    free_string(s);
    return out;
}

inline std::vector<std::uint8_t> take_bytes(std::uint8_t* p, std::size_t len,
                                            int32_t code, const char* op) {
    if (p == nullptr) {
        throw Error(code, op);
    }
    std::vector<std::uint8_t> out(p, p + len);
    // Raw byte buffers MUST be freed with free_bytes, not free_string
    // (free_string does strlen on a non-NUL-terminated buffer → overflow).
    free_bytes(p);
    return out;
}

} // namespace detail

/// PDF version (e.g. 1.7).
struct Version {
    std::uint8_t major;
    std::uint8_t minor;
};

/// An axis-aligned bounding box in page coordinates.
struct Bbox {
    float x;
    float y;
    float width;
    float height;
};

/// A single extracted glyph/character.
struct Char {
    std::uint32_t character; // Unicode codepoint
    Bbox bbox;
    std::string font_name;
    float font_size;
    /// True for a character the library inserted (the space at a `TJ` word
    /// gap), false for every character the content stream shows.
    bool synthetic = false;
    /// Distance from the baseline to the top of the glyph box, in points.
    float ascent = 0;
    /// Distance from the baseline to the bottom of the glyph box (negative).
    float descent = 0;
    /// Advance to the next glyph's origin with character and word spacing.
    float rendered_advance = 0;
    /// The text rendering matrix `[a b c d e f]`, or `nullopt`.
    std::optional<std::array<float, 6>> matrix;
    /// The character's place in the content stream.
    std::uint64_t sequence = 0;
    /// The font's own ascent in em (descriptor `/Ascent` / 1000, or a
    /// standard 14 font's metric), or `nullopt` when it declares none.
    std::optional<float> font_ascent;
    /// The font's own descent in em, or `nullopt` when it declares none.
    std::optional<float> font_descent;
    /// The fill colour as `{r, g, b}`, each in 0..1.
    std::array<float, 3> color{};
    /// The stroke colour as `{r, g, b}`, each in 0..1, or `nullopt` when the
    /// character does not record one.
    std::optional<std::array<float, 3>> stroke_color;
    /// The text rendering mode `Tr`, 0..7 (3 is invisible, 7 is clip only).
    std::uint8_t render_mode = 0;
    /// Whether the character paints: its render mode is neither 3
    /// (invisible) nor 7 (clip only).
    bool is_visible() const { return render_mode != 3 && render_mode != 7; }
};

/// The order of a page's characters and spans (the C ABI's
/// `PDF_READING_ORDER_*` values). Its base type is the C ABI's `int32_t`, the
/// type the reads take it as, not the smallest that holds its values.
enum class ReadingOrder : int32_t { // NOLINT(performance-enum-size)
    TopToBottom = PDF_READING_ORDER_TOP_TO_BOTTOM,
    ColumnAware = PDF_READING_ORDER_COLUMN_AWARE,
    Structure = PDF_READING_ORDER_STRUCTURE,
    ContentStream = PDF_READING_ORDER_CONTENT_STREAM,
};

/// A single extracted word.
struct Word {
    std::string text;
    Bbox bbox;
    std::string font_name;
    float font_size;
    bool bold;
    /// Content-stream emission order of the word's originating span. Words drawn
    /// consecutively share adjacent sequence values, distinguishing consecutive
    /// draws from merely-spatially-close ones, independent of reading order.
    std::int64_t sequence;
    /// Rotation of the word's glyph run in degrees, snapped to a quadrant
    /// (0 / 90 / 180 / -90). 90 means the text reads bottom-to-top on an
    /// unrotated page, so callers can transform coordinates into the reading
    /// frame.
    float rotation_degrees;
};

/// A single extracted text line.
struct TextLine {
    std::string text;
    Bbox bbox;
    int word_count;
};

/// A single extracted table. `cell(row, col)` returns the cell text.
struct Table {
    int row_count;
    int col_count;
    bool has_header;
    std::vector<std::string> cells; // row-major, row_count * col_count

    /// Text of the cell at (row, col).
    const std::string& cell(int row, int col) const {
        return cells.at(static_cast<std::size_t>(row) * col_count + col);
    }
};

/// A single embedded font.
struct Font {
    std::string name;
    std::string type;
    std::string encoding;
    bool embedded;
    bool subset;
};

/// A single embedded image.
struct Image {
    int width;
    int height;
    int bits_per_component;
    std::string format;
    std::string colorspace;
    std::vector<std::uint8_t> data;
    /// Where the image is drawn on the page, in PDF user space; empty when the
    /// image has no placement.
    std::optional<Bbox> bbox;
    /// Rotation on the page in degrees, from the placement matrix; 0 when the
    /// image is drawn upright.
    int rotation = 0;
    /// Transformation matrix [a b c d e f] in force when the image was painted.
    std::array<float, 6> matrix{};
};

/// An image a page paints, read without decoding it
/// (`Document::page_image_handles`).
struct ImageHandle {
    int width = 0;
    int height = 0;
    int bits_per_component = 0;
    std::string colorspace;
    /// Where the image is drawn on the page, in PDF user space.
    Bbox bbox{};
    /// Rotation on the page in degrees, from the matrix; 0 when upright.
    int rotation = 0;
    /// Transformation matrix [a b c d e f] the image is painted under.
    std::array<float, 6> matrix{};
    /// Whether the image is an inline image (BI ... EI).
    bool is_inline = false;
};

/// A single page annotation.
struct Annotation {
    std::string type;
    std::string subtype;
    /// `/Contents`; absent when the annotation has none.
    std::optional<std::string> content;
    /// `/T`; absent when the annotation has none.
    std::optional<std::string> author;
    Bbox rect;
    float border_width;
};

/// A single vector graphics path.
struct Path {
    Bbox bbox;
    /// Rendered extents of the path: the geometric bbox inflated by the stroke
    /// (half the line width straddles each side of the path). Identical to
    /// `bbox` for unstroked paths.
    Bbox rendered_bbox;
    float stroke_width;
    bool has_stroke;
    bool has_fill;
    int operation_count;
};

/// A single search hit.
struct SearchResult {
    std::string text;
    int page;
    /// The union of `span_boxes`.
    Bbox bbox;
    /// One box per text run the match touches, so one per line: highlight or
    /// redact these, not `bbox`, which also covers the text between lines.
    std::vector<Bbox> span_boxes;
    /// False when a run kept its whole box because its glyph positions were
    /// not recorded (or it is right-to-left, rotated, vertical or mirrored).
    bool bbox_from_glyphs = false;
};

/// A single laid-out page element (PHASE-7 page getters).
struct Element {
    std::string type;
    std::string text;
    Bbox rect;
    /// Page-space extents of the span: `rect` with any text-matrix rotation
    /// resolved into an axis-aligned page-space hull. Identical to `rect` for
    /// upright runs.
    Bbox page_rect;
    /// ISO 32000-1 §9.10.2 mapping-provenance label ("to_unicode"/"encoding"/
    /// "predefined_cmap"/"embedded_cmap"/"actual_text"/"fallback"), or empty
    /// when unknown. "fallback" means the text is a fabricated glyph-index echo,
    /// not read from the file.
    std::string provenance;
};

/// A single interactive AcroForm field (PHASE-8 forms).
struct FormField {
    std::string name;
    std::string value;
    std::string type;
    bool readonly;
    bool required;
};

/// One QuadPoints quadrilateral of a highlight/markup annotation (8 floats,
/// four (x,y) corners in page user-space).
struct QuadPoint {
    float x1, y1, x2, y2, x3, y3, x4, y4;
};

/// A rendered page image. Move-only; owns the native FfiRenderedImage handle and
/// frees it on destruction. Width/height/data are read eagerly on construction;
/// save(path) delegates to the still-live native handle.
class RenderedImage {
  public:
    /// Image width in pixels.
    int width() const noexcept { return width_; }
    /// Image height in pixels.
    int height() const noexcept { return height_; }
    /// Encoded image bytes (e.g. PNG/JPEG, per the requested format).
    const std::vector<std::uint8_t>& data() const noexcept { return data_; }

    /// Write the encoded image to `path` via the native handle.
    void save(const std::string& path) const {
        int32_t code = 0;
        if (pdf_save_rendered_image(ptr(), detail::c_str(path), &code) != 0) {
            throw Error(code, "RenderedImage::save");
        }
    }

    /// Free the native handle now (idempotent). RAII also frees at scope exit.
    void close() { handle_.reset(); }

  private:
    friend class Document;
    /// Take ownership of an FfiRenderedImage, eagerly read width/height/data
    /// (copying the byte buffer + freeing it with free_bytes), keep the handle
    /// live for save(). Frees the handle on any failure before rethrowing.
    explicit RenderedImage(FfiRenderedImage* h) : handle_(h) {
        try {
            int32_t code = 0;
            width_ = pdf_get_rendered_image_width(ptr(), &code);
            if (width_ < 0) {
                throw Error(code, "RenderedImage::width");
            }
            code = 0;
            height_ = pdf_get_rendered_image_height(ptr(), &code);
            if (height_ < 0) {
                throw Error(code, "RenderedImage::height");
            }
            code = 0;
            int32_t data_len = 0;
            std::uint8_t* p = pdf_get_rendered_image_data(ptr(), &data_len, &code);
            data_ = detail::take_bytes(
                p, static_cast<std::size_t>(data_len < 0 ? 0 : data_len), code,
                "RenderedImage::data");
        } catch (...) {
            handle_.reset();
            throw;
        }
    }
    struct Deleter {
        void operator()(FfiRenderedImage* h) const noexcept {
            if (h)
                pdf_rendered_image_free(h);
        }
    };
    FfiRenderedImage* ptr() const {
        if (!handle_)
            throw Error(0, "RenderedImage is closed");
        return handle_.get();
    }
    int width_ = 0;
    int height_ = 0;
    std::vector<std::uint8_t> data_;
    std::unique_ptr<FfiRenderedImage, Deleter> handle_;
};

/// An opened PDF for extraction/inspection. Move-only; frees on destruction.
///
/// Threading: every call is synchronous and blocks the calling thread. Read
/// calls (page count, text, markdown, html, search, render, ...) may run
/// concurrently on one Document from several threads; the first load of a page's
/// objects is serialized inside the library. The wrapper adds no locking, so the
/// calls that mutate the handle, and destroying or moving the Document, must not
/// overlap any other call on it. Distinct Documents are independent. See the
/// README, "Threads and concurrency".
class Document {
  public:
    /// Open a PDF from a filesystem path.
    static Document open(const std::string& path) {
        int32_t code = 0;
        PdfDocument* h = pdf_document_open(detail::c_str(path), &code);
        if (h == nullptr) {
            throw Error(code, "Document::open");
        }
        return Document(h);
    }

    /// Open a PDF from in-memory bytes.
    static Document open_from_bytes(const std::vector<std::uint8_t>& data) {
        int32_t code = 0;
        PdfDocument* h = pdf_document_open_from_bytes(data.data(), data.size(), &code);
        if (h == nullptr) {
            throw Error(code, "Document::open_from_bytes");
        }
        return Document(h);
    }

    /// Open a password-protected PDF.
    static Document open_with_password(const std::string& path,
                                       const std::string& password) {
        int32_t code = 0;
        PdfDocument* h = pdf_document_open_with_password(
            detail::c_str(path), detail::c_str(password), &code);
        if (h == nullptr) {
            throw Error(code, "Document::open_with_password");
        }
        return Document(h);
    }

    /// Number of pages.
    int page_count() const {
        int32_t code = 0;
        int32_t n = pdf_document_get_page_count(ptr(), &code);
        if (n < 0) {
            throw Error(code, "Document::page_count");
        }
        return n;
    }

    /// PDF version.
    Version version() const {
        Version v{0, 0};
        pdf_document_get_version(ptr(), &v.major, &v.minor);
        return v;
    }

    /// True if the document is encrypted.
    bool is_encrypted() const { return pdf_document_is_encrypted(ptr()); }

    /// True if the document carries a logical structure tree (tagged PDF).
    bool has_structure_tree() const { return pdf_document_has_structure_tree(ptr()); }

    /// Extract reading-order text for one page (0-based).
    std::string extract_text(int page_index) const {
        int32_t code = 0;
        return detail::take_string(pdf_document_extract_text(ptr(), page_index, &code),
                                   code, "Document::extract_text");
    }

    /// Plain text for one page.
    std::string to_plain_text(int page_index) const {
        int32_t code = 0;
        return detail::take_string(pdf_document_to_plain_text(ptr(), page_index, &code),
                                   code, "Document::to_plain_text");
    }

    /// Markdown for one page.
    std::string to_markdown(int page_index) const {
        int32_t code = 0;
        return detail::take_string(pdf_document_to_markdown(ptr(), page_index, &code),
                                   code, "Document::to_markdown");
    }

    /// HTML for one page.
    std::string to_html(int page_index) const {
        int32_t code = 0;
        return detail::take_string(pdf_document_to_html(ptr(), page_index, &code), code,
                                   "Document::to_html");
    }

    /// One read of `pdf_document_read_json` as JSON text (byte strings as
    /// base64).
    std::string read_json(const char* name, int page_index, const char* arg) const {
        int32_t code = 0;
        return detail::take_string(
            pdf_document_read_json(ptr(), name, page_index, arg, &code), code,
            "Document::read_json");
    }

    /// The document information with the XMP metadata's precedence applied. (JSON
    /// text).
    std::string effective_metadata_json() const {
        return read_json("effective_metadata", -1, nullptr);
    }
    /// The trailer /ID pair as two base64 strings, or null. (JSON text).
    std::string file_identifier_json() const {
        return read_json("file_identifier", -1, nullptr);
    }
    /// The optional content properties (/OCProperties), or null. (JSON text).
    std::string optional_content_json() const {
        return read_json("optional_content", -1, nullptr);
    }
    /// The catalog's additional actions (/AA) as [{event, action}]. (JSON text).
    std::string document_additional_actions_json() const {
        return read_json("document_actions", -1, nullptr);
    }
    /// The /Lock and /SV entries of each signature field. (JSON text).
    std::string signature_field_constraints_json() const {
        return read_json("signature_field_constraints", -1, nullptr);
    }
    /// The developer extensions the catalog declares (/Extensions). (JSON text).
    std::string extensions_json() const { return read_json("extensions", -1, nullptr); }
    /// The items of a portable collection. (JSON text).
    std::string collection_items_json() const {
        return read_json("collection_items", -1, nullptr);
    }
    /// The alternate presentations (slide shows). (JSON text).
    std::string alternate_presentations_json() const {
        return read_json("alternate_presentations", -1, nullptr);
    }
    /// The related-files arrays (/RF) of the embedded files. (JSON text).
    std::string related_files_json() const {
        return read_json("related_files", -1, nullptr);
    }
    /// The document-level JavaScript as [{name, script}]. (JSON text).
    std::string document_javascript_json() const {
        return read_json("document_javascript", -1, nullptr);
    }
    /// The web capture information, or null. (JSON text).
    std::string web_capture_json() const {
        return read_json("web_capture", -1, nullptr);
    }
    /// The entries of one name tree, by its key (Dests, AP, JavaScript, Pages,
    /// Templates, IDS, URLS, EmbeddedFiles, AlternatePresentations, Renditions). (JSON
    /// text).
    std::string name_tree_json(const std::string& tree) const {
        return read_json("name_tree", -1, detail::c_str(tree));
    }
    /// The structure element with this /ID, or null. (JSON text).
    std::string structure_element_by_id_json(const std::string& id) const {
        return read_json("structure_element", -1, detail::c_str(id));
    }
    /// The associated files (/AF) of a page, or of the document when no page is given.
    /// (JSON text; -1 for the document).
    std::string associated_files_json(int page_index = -1) const {
        return read_json("associated_files", page_index, nullptr);
    }
    /// The page-piece data (/PieceInfo) of a page, or of the document when no page is
    /// given. (JSON text; -1 for the document).
    std::string piece_info_json(int page_index = -1) const {
        return read_json("piece_info", page_index, nullptr);
    }
    /// The page's own XMP metadata, or null. (JSON text).
    std::string page_xmp_metadata_json(int page_index) const {
        return read_json("xmp_metadata", page_index, nullptr);
    }
    /// The page's thumbnail as {width, height, png}, or null. (JSON text).
    std::string page_thumbnail_json(int page_index) const {
        return read_json("thumbnail", page_index, nullptr);
    }
    /// The page's transition (/Trans), or null. (JSON text).
    std::string page_transition_json(int page_index) const {
        return read_json("transition", page_index, nullptr);
    }
    /// The page's user unit (/UserUnit, 1 when absent). (JSON text).
    std::string page_user_unit_json(int page_index) const {
        return read_json("user_unit", page_index, nullptr);
    }
    /// The page's tab order (/Tabs), or null. (JSON text).
    std::string page_tab_order_json(int page_index) const {
        return read_json("tab_order", page_index, nullptr);
    }
    /// The page's display duration in seconds (/Dur), or null. (JSON text).
    std::string page_display_duration_json(int page_index) const {
        return read_json("display_duration", page_index, nullptr);
    }
    /// The page's modification date (/LastModified), or null. (JSON text).
    std::string page_last_modified_json(int page_index) const {
        return read_json("last_modified", page_index, nullptr);
    }
    /// The font descriptors of the page's fonts. (JSON text).
    std::string page_font_descriptors_json(int page_index) const {
        return read_json("font_descriptors", page_index, nullptr);
    }
    /// The page's viewports (/VP) and their measures. (JSON text).
    std::string page_viewports_json(int page_index) const {
        return read_json("viewports", page_index, nullptr);
    }
    /// The page's separation information, or null. (JSON text).
    std::string separation_info_json(int page_index) const {
        return read_json("separation_info", page_index, nullptr);
    }
    /// The page's box colour information, or null. (JSON text).
    std::string page_box_color_info_json(int page_index) const {
        return read_json("box_color_info", page_index, nullptr);
    }
    /// The page's additional actions (/AA) as [{event, action}]. (JSON text).
    std::string page_additional_actions_json(int page_index) const {
        return read_json("page_actions", page_index, nullptr);
    }
    /// The page's 3D annotations. (JSON text).
    std::string three_d_json(int page_index) const {
        return read_json("three_d", page_index, nullptr);
    }
    /// The page's rich media annotations. (JSON text).
    std::string rich_media_json(int page_index) const {
        return read_json("rich_media", page_index, nullptr);
    }

    /// Markdown for one page with `options_json`, a JSON object of
    /// `ConversionOptions` fields by their Rust names (e.g.
    /// `{"include_artifacts": false}`); an unknown key throws.
    std::string to_markdown(int page_index, const std::string& options_json) const {
        int32_t code = 0;
        return detail::take_string(
            pdf_document_to_markdown_with_options(ptr(), page_index,
                                                  detail::c_str(options_json), &code),
            code, "Document::to_markdown");
    }
    /// HTML for one page with `options_json`.
    std::string to_html(int page_index, const std::string& options_json) const {
        int32_t code = 0;
        return detail::take_string(
            pdf_document_to_html_with_options(ptr(), page_index,
                                              detail::c_str(options_json), &code),
            code, "Document::to_html");
    }
    /// Plain text for one page with `options_json`.
    std::string to_plain_text(int page_index, const std::string& options_json) const {
        int32_t code = 0;
        return detail::take_string(
            pdf_document_to_plain_text_with_options(ptr(), page_index,
                                                    detail::c_str(options_json), &code),
            code, "Document::to_plain_text");
    }
    /// Markdown for the whole document with `options_json`.
    std::string to_markdown_all(const std::string& options_json) const {
        int32_t code = 0;
        return detail::take_string(pdf_document_to_markdown_all_with_options(
                                       ptr(), detail::c_str(options_json), &code),
                                   code, "Document::to_markdown_all");
    }
    /// HTML for the whole document with `options_json`.
    std::string to_html_all(const std::string& options_json) const {
        int32_t code = 0;
        return detail::take_string(pdf_document_to_html_all_with_options(
                                       ptr(), detail::c_str(options_json), &code),
                                   code, "Document::to_html_all");
    }
    /// Plain text for the whole document with `options_json`.
    std::string to_plain_text_all(const std::string& options_json) const {
        int32_t code = 0;
        return detail::take_string(pdf_document_to_plain_text_all_with_options(
                                       ptr(), detail::c_str(options_json), &code),
                                   code, "Document::to_plain_text_all");
    }

    /// The text spans of one page in `order` as the C ABI's elements JSON
    /// (`text`, its boxes and `sequence`); `ContentStream` gives one span per
    /// text run, unmerged, in drawing order.
    std::string spans_json(int page_index,
                           ReadingOrder order = ReadingOrder::TopToBottom) const {
        int32_t code = 0;
        FfiElementList* list = pdf_page_get_elements_with_reading_order(
            ptr(), page_index, static_cast<int32_t>(order), &code);
        if (list == nullptr)
            throw Error(code, "Document::spans_json");
        code = 0;
        char* json = pdf_oxide_elements_to_json(list, &code);
        pdf_oxide_elements_free(list);
        return detail::take_string(json, code, "Document::spans_json");
    }

    /// Markdown for the whole document.
    std::string to_markdown_all() const {
        int32_t code = 0;
        return detail::take_string(pdf_document_to_markdown_all(ptr(), &code), code,
                                   "Document::to_markdown_all");
    }

    /// HTML for the whole document.
    std::string to_html_all() const {
        int32_t code = 0;
        return detail::take_string(pdf_document_to_html_all(ptr(), &code), code,
                                   "Document::to_html_all");
    }

    /// Plain text for the whole document.
    std::string to_plain_text_all() const {
        int32_t code = 0;
        return detail::take_string(pdf_document_to_plain_text_all(ptr(), &code), code,
                                   "Document::to_plain_text_all");
    }

    /// Authenticate against an encrypted document with `password`.
    /// Returns true on success, false for a wrong password (no error). Throws
    /// Error only when the C ABI signals a real failure via the error code.
    bool authenticate(const std::string& password) const {
        int32_t code = 0;
        bool ok = pdf_document_authenticate(ptr(), detail::c_str(password), &code);
        if (!ok && code != 0) {
            throw Error(code, "Document::authenticate");
        }
        return ok;
    }

    /// A lightweight, 0-based page view bound to this Document. The returned
    /// Page must not outlive the Document it was obtained from, and a Document
    /// that is moved from invalidates the Pages taken from it. A Page cannot be
    /// taken from a temporary Document (`Document::open(path).page(0)` does not
    /// compile): the temporary would be gone before the Page is used.
    class Page;
    Page page(int index) const&;
    Page page(int index) && = delete;

    // ── PHASE-6 validation (defined out-of-line after the result types) ──────
    /// Validate PDF/A conformance at `level` (0=A1b 1=A1a 2=A2b 3=A2a 4=A2u
    /// 5=A3b 6=A3a 7=A3u).
    class PdfAResults validate_pdf_a(int level) const;
    /// Validate PDF/UA accessibility at `level`.
    class UaResults validate_pdf_ua(int level) const;
    /// Validate PDF/X conformance at `level`.
    class PdfXResults validate_pdf_x(int level) const;
    /// The document security store, or `std::nullopt` when the document has
    /// none (a failure to read it throws).
    std::optional<class Dss> get_dss() const;

    /// Structured content as a JSON string.
    std::string extract_structured_json(int page_index) const {
        int32_t code = 0;
        return detail::take_string(
            pdf_document_extract_structured_to_json(ptr(), page_index, &code), code,
            "Document::extract_structured_json");
    }

    /// Extract individual characters for one page (0-based), in `order`:
    /// `TopToBottom` (default) or `ContentStream` (sorted by `sequence`); any
    /// other order throws.
    ///
    /// With `use_to_unicode` false every font is read as one that has no
    /// `/ToUnicode`: by its encoding and by the tables of its own program. It
    /// is for a file whose `/ToUnicode` is known to be wrong; where the map is
    /// right, the text read without it is poorer.
    std::vector<Char> extract_chars(int page_index,
                                    ReadingOrder order = ReadingOrder::TopToBottom,
                                    bool use_to_unicode = true) const {
        int32_t code = 0;
        FfiCharList* list = pdf_document_extract_chars_with_options(
            ptr(), page_index, static_cast<int32_t>(order), use_to_unicode, &code);
        if (list == nullptr) {
            throw Error(code, "Document::extract_chars");
        }
        return collect_chars(list, "Document::extract_chars");
    }

    /// Extract words for one page (0-based).
    std::vector<Word> extract_words(int page_index) const {
        int32_t code = 0;
        FfiWordList* list = pdf_document_extract_words(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, "Document::extract_words");
        }
        return collect_words(list, "Document::extract_words");
    }

    /// Extract text lines for one page (0-based).
    std::vector<TextLine> extract_text_lines(int page_index) const {
        int32_t code = 0;
        FfiTextLineList* list =
            pdf_document_extract_text_lines(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, "Document::extract_text_lines");
        }
        return collect_lines(list, "Document::extract_text_lines");
    }

    /// Extract tables for one page (0-based).
    std::vector<Table> extract_tables(int page_index) const {
        int32_t code = 0;
        FfiTableList* list = pdf_document_extract_tables(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, "Document::extract_tables");
        }
        return collect_tables(list, "Document::extract_tables");
    }

    /// Extract embedded fonts for one page (0-based).
    std::vector<Font> embedded_fonts(int page_index) const {
        int32_t code = 0;
        FfiFontList* list = pdf_document_get_embedded_fonts(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, "Document::embedded_fonts");
        }
        std::vector<Font> out;
        int32_t n = pdf_oxide_font_count(list);
        out.reserve(n < 0 ? 0 : static_cast<std::size_t>(n));
        try {
            for (int32_t i = 0; i < n; ++i) {
                Font f;
                code = 0;
                f.name = detail::take_string(pdf_oxide_font_get_name(list, i, &code),
                                             code, "Document::embedded_fonts");
                f.type = detail::take_string(pdf_oxide_font_get_type(list, i, &code),
                                             code, "Document::embedded_fonts");
                f.encoding =
                    detail::take_string(pdf_oxide_font_get_encoding(list, i, &code),
                                        code, "Document::embedded_fonts");
                f.embedded = pdf_oxide_font_is_embedded(list, i, &code) != 0;
                f.subset = pdf_oxide_font_is_subset(list, i, &code) != 0;
                out.push_back(std::move(f));
            }
        } catch (...) {
            pdf_oxide_font_list_free(list);
            throw;
        }
        pdf_oxide_font_list_free(list);
        return out;
    }

    /// Extract embedded images for one page (0-based).
    std::vector<Image> embedded_images(int page_index) const {
        int32_t code = 0;
        FfiImageList* list = pdf_document_get_embedded_images(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, "Document::embedded_images");
        }
        std::vector<Image> out;
        int32_t n = pdf_oxide_image_count(list);
        out.reserve(n < 0 ? 0 : static_cast<std::size_t>(n));
        try {
            for (int32_t i = 0; i < n; ++i) {
                Image img;
                code = 0;
                img.width = pdf_oxide_image_get_width(list, i, &code);
                img.height = pdf_oxide_image_get_height(list, i, &code);
                img.bits_per_component =
                    pdf_oxide_image_get_bits_per_component(list, i, &code);
                img.format =
                    detail::take_string(pdf_oxide_image_get_format(list, i, &code),
                                        code, "Document::embedded_images");
                img.colorspace =
                    detail::take_string(pdf_oxide_image_get_colorspace(list, i, &code),
                                        code, "Document::embedded_images");
                int32_t data_len = 0;
                std::uint8_t* p = pdf_oxide_image_get_data(list, i, &data_len, &code);
                img.data = detail::take_bytes(
                    p, static_cast<std::size_t>(data_len < 0 ? 0 : data_len), code,
                    "Document::embedded_images");
                read_image_placement(list, i, img, "Document::embedded_images");
                out.push_back(std::move(img));
            }
        } catch (...) {
            pdf_oxide_image_list_free(list);
            throw;
        }
        pdf_oxide_image_list_free(list);
        return out;
    }

    /// The images one page (0-based) paints, in paint order, read without
    /// decoding any of them: the size, colour space and depth each image
    /// dictionary declares and where the page paints it. An Indexed image
    /// reports the colour space "Indexed".
    std::vector<ImageHandle> page_image_handles(int page_index) const {
        const char* op = "Document::page_image_handles";
        int32_t code = 0;
        FfiImageHandleList* list =
            pdf_document_get_image_handles(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, op);
        }
        std::vector<ImageHandle> out;
        int32_t n = pdf_oxide_image_handle_count(list);
        out.reserve(n < 0 ? 0 : static_cast<std::size_t>(n));
        auto check = [&](int32_t c) {
            if (c != 0) {
                throw Error(c, op);
            }
        };
        try {
            for (int32_t i = 0; i < n; ++i) {
                ImageHandle h;
                h.width = pdf_oxide_image_handle_get_width(list, i, &code);
                check(code);
                h.height = pdf_oxide_image_handle_get_height(list, i, &code);
                check(code);
                h.bits_per_component =
                    pdf_oxide_image_handle_get_bits_per_component(list, i, &code);
                check(code);
                h.colorspace = detail::take_string(
                    pdf_oxide_image_handle_get_colorspace(list, i, &code), code, op);
                pdf_oxide_image_handle_get_bbox(list, i, &h.bbox.x, &h.bbox.y,
                                                &h.bbox.width, &h.bbox.height, &code);
                check(code);
                h.rotation = pdf_oxide_image_handle_get_rotation(list, i, &code);
                check(code);
                pdf_oxide_image_handle_get_matrix(list, i, h.matrix.data(), &code);
                check(code);
                h.is_inline = pdf_oxide_image_handle_is_inline(list, i, &code);
                check(code);
                out.push_back(std::move(h));
            }
        } catch (...) {
            pdf_oxide_image_handle_list_free(list);
            throw;
        }
        pdf_oxide_image_handle_list_free(list);
        return out;
    }

    /// Extract annotations for one page (0-based).
    std::vector<Annotation> page_annotations(int page_index) const {
        int32_t code = 0;
        FfiAnnotationList* list =
            pdf_document_get_page_annotations(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, "Document::page_annotations");
        }
        std::vector<Annotation> out;
        int32_t n = pdf_oxide_annotation_count(list);
        out.reserve(n < 0 ? 0 : static_cast<std::size_t>(n));
        try {
            for (int32_t i = 0; i < n; ++i) {
                Annotation a;
                code = 0;
                a.type =
                    detail::take_string(pdf_oxide_annotation_get_type(list, i, &code),
                                        code, "Document::page_annotations");
                a.subtype = detail::take_string(
                    pdf_oxide_annotation_get_subtype(list, i, &code), code,
                    "Document::page_annotations");
                code = 0;
                a.content = detail::take_optional_string(
                    pdf_oxide_annotation_get_content(list, i, &code), code,
                    "Document::page_annotations");
                code = 0;
                a.author = detail::take_optional_string(
                    pdf_oxide_annotation_get_author(list, i, &code), code,
                    "Document::page_annotations");
                Bbox b{0, 0, 0, 0};
                pdf_oxide_annotation_get_rect(list, i, &b.x, &b.y, &b.width, &b.height,
                                              &code);
                a.rect = b;
                a.border_width = pdf_oxide_annotation_get_border_width(list, i, &code);
                out.push_back(std::move(a));
            }
        } catch (...) {
            pdf_oxide_annotation_list_free(list);
            throw;
        }
        pdf_oxide_annotation_list_free(list);
        return out;
    }

    /// Extract vector graphics paths for one page (0-based).
    std::vector<Path> extract_paths(int page_index) const {
        int32_t code = 0;
        FfiPathList* list = pdf_document_extract_paths(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, "Document::extract_paths");
        }
        std::vector<Path> out;
        int32_t n = pdf_oxide_path_count(list);
        out.reserve(n < 0 ? 0 : static_cast<std::size_t>(n));
        try {
            for (int32_t i = 0; i < n; ++i) {
                Path p;
                code = 0;
                Bbox b{0, 0, 0, 0};
                pdf_oxide_path_get_bbox(list, i, &b.x, &b.y, &b.width, &b.height,
                                        &code);
                p.bbox = b;
                Bbox rb{0, 0, 0, 0};
                pdf_oxide_path_get_rendered_bbox(list, i, &rb.x, &rb.y, &rb.width,
                                                 &rb.height, &code);
                p.rendered_bbox = rb;
                p.stroke_width = pdf_oxide_path_get_stroke_width(list, i, &code);
                p.has_stroke = pdf_oxide_path_has_stroke(list, i, &code);
                p.has_fill = pdf_oxide_path_has_fill(list, i, &code);
                p.operation_count = pdf_oxide_path_get_operation_count(list, i, &code);
                out.push_back(p);
            }
        } catch (...) {
            pdf_oxide_path_list_free(list);
            throw;
        }
        pdf_oxide_path_list_free(list);
        return out;
    }

    /// Search a single page (0-based) for `term`.
    std::vector<SearchResult> search(int page_index, const std::string& term,
                                     bool case_sensitive) const {
        int32_t code = 0;
        FfiSearchResults* list = pdf_document_search_page(
            ptr(), page_index, detail::c_str(term), case_sensitive, &code);
        if (list == nullptr) {
            throw Error(code, "Document::search");
        }
        return collect_search_results(list, "Document::search");
    }

    /// Search the whole document for `term`.
    std::vector<SearchResult> search_all(const std::string& term,
                                         bool case_sensitive) const {
        int32_t code = 0;
        FfiSearchResults* list =
            pdf_document_search_all(ptr(), detail::c_str(term), case_sensitive, &code);
        if (list == nullptr) {
            throw Error(code, "Document::search_all");
        }
        return collect_search_results(list, "Document::search_all");
    }

    /// Build the search index for every page up front, instead of the lazy
    /// per-page build search()/search_all() otherwise do on first use.
    void prepare_search() const {
        int32_t code = 0;
        pdf_document_prepare_search(ptr(), &code);
        if (code != 0) {
            throw Error(code, "Document::prepare_search");
        }
    }

    /// Drop the cached search index, if any, freeing its memory.
    /// search()/search_all() rebuild it lazily on next use.
    void clear_search_index() const {
        int32_t code = 0;
        pdf_document_clear_search_index(ptr(), &code);
        if (code != 0) {
            throw Error(code, "Document::clear_search_index");
        }
    }

    /// Render a page (0-based) to an image. `format` is 0=PNG (default), 1=JPEG.
    RenderedImage render_page(int page_index, int format = 0) const {
        int32_t code = 0;
        FfiRenderedImage* h = pdf_render_page(ptr(), page_index, format, &code);
        if (h == nullptr) {
            throw Error(code, "Document::render_page");
        }
        return RenderedImage(h);
    }

    /// Render a page (0-based) at a zoom factor. `format` is 0=PNG (default).
    RenderedImage render_page_zoom(int page_index, float zoom, int format = 0) const {
        int32_t code = 0;
        FfiRenderedImage* h =
            pdf_render_page_zoom(ptr(), page_index, zoom, format, &code);
        if (h == nullptr) {
            throw Error(code, "Document::render_page_zoom");
        }
        return RenderedImage(h);
    }

    /// Render a page (0-based) as a thumbnail fitting within `size` px.
    /// `format` is 0=PNG (default).
    RenderedImage render_page_thumbnail(int page_index, int size,
                                        int format = 0) const {
        int32_t code = 0;
        FfiRenderedImage* h =
            pdf_render_page_thumbnail(ptr(), page_index, size, format, &code);
        if (h == nullptr) {
            throw Error(code, "Document::render_page_thumbnail");
        }
        return RenderedImage(h);
    }

    // ── PHASE-7 render variants (all return a RenderedImage) ────────────────

    /// Render a page (0-based) with the full RenderOptions surface. `dpi` is the
    /// rasterization DPI, `format` 0=PNG 1=JPEG. Background channels are 0..1;
    /// set `transparent_background` true to drop the fill. `render_annotations`
    /// bakes annotations; `jpeg_quality` 0..100 applies to JPEG output.
    RenderedImage render_page_with_options(int page_index, int dpi, int format,
                                           float bg_r, float bg_g, float bg_b,
                                           float bg_a, bool transparent_background,
                                           bool render_annotations,
                                           int jpeg_quality) const {
        int32_t code = 0;
        FfiRenderedImage* h = pdf_render_page_with_options(
            ptr(), page_index, dpi, format, bg_r, bg_g, bg_b, bg_a,
            transparent_background ? 1 : 0, render_annotations ? 1 : 0, jpeg_quality,
            &code);
        if (h == nullptr) {
            throw Error(code, "Document::render_page_with_options");
        }
        return RenderedImage(h);
    }

    /// As render_page_with_options, plus OCG layer filtering: each name in
    /// `excluded_layers` is the `/Name` of an Optional Content Group to suppress.
    RenderedImage render_page_with_options_ex(
        int page_index, int dpi, int format, float bg_r, float bg_g, float bg_b,
        float bg_a, bool transparent_background, bool render_annotations,
        int jpeg_quality, const std::vector<std::string>& excluded_layers) const {
        std::vector<const char*> layers;
        layers.reserve(excluded_layers.size());
        for (const auto& s : excluded_layers) {
            layers.push_back(detail::c_str(s));
        }
        int32_t code = 0;
        FfiRenderedImage* h = pdf_render_page_with_options_ex(
            ptr(), page_index, dpi, format, bg_r, bg_g, bg_b, bg_a,
            transparent_background ? 1 : 0, render_annotations ? 1 : 0, jpeg_quality,
            layers.empty() ? nullptr : layers.data(), layers.size(), &code);
        if (h == nullptr) {
            throw Error(code, "Document::render_page_with_options_ex");
        }
        return RenderedImage(h);
    }

    /// Render a rectangular region of a page (crop_* in PDF user-space points,
    /// origin bottom-left). `format` 0=PNG 1=JPEG.
    RenderedImage render_page_region(int page_index, float crop_x, float crop_y,
                                     float crop_width, float crop_height,
                                     int format = 0) const {
        int32_t code = 0;
        FfiRenderedImage* h = pdf_render_page_region(
            ptr(), page_index, crop_x, crop_y, crop_width, crop_height, format, &code);
        if (h == nullptr) {
            throw Error(code, "Document::render_page_region");
        }
        return RenderedImage(h);
    }

    /// Render a page to fit inside `w`×`h` pixels, preserving aspect ratio.
    RenderedImage render_page_fit(int page_index, int w, int h, int format = 0) const {
        int32_t code = 0;
        FfiRenderedImage* img =
            pdf_render_page_fit(ptr(), page_index, w, h, format, &code);
        if (img == nullptr) {
            throw Error(code, "Document::render_page_fit");
        }
        return RenderedImage(img);
    }

    /// Render a page to a raw premultiplied RGBA8888 pixel buffer. The output
    /// width/height are written into `out_width`/`out_height`; the pixel bytes
    /// are available via the returned RenderedImage's data().
    RenderedImage render_page_raw(int page_index, int dpi, int& out_width,
                                  int& out_height) const {
        int32_t code = 0;
        int32_t w = 0, h = 0;
        FfiRenderedImage* img =
            pdf_render_page_raw(ptr(), page_index, dpi, &w, &h, &code);
        if (img == nullptr) {
            throw Error(code, "Document::render_page_raw");
        }
        out_width = w;
        out_height = h;
        return RenderedImage(img);
    }

    /// Estimate the time (ms) to render a page. Returns the raw estimate.
    int estimate_render_time(int page_index) const {
        int32_t code = 0;
        int32_t t = pdf_estimate_render_time(ptr(), page_index, &code);
        if (t < 0 || code != 0) {
            throw Error(code, "Document::estimate_render_time");
        }
        return t;
    }

    // ── PHASE-7 page getters (0-based page) ─────────────────────────────────

    /// Page width in points.
    float page_get_width(int page_index) const {
        int32_t code = 0;
        float w = pdf_page_get_width(ptr(), page_index, &code);
        if (code != 0) {
            throw Error(code, "Document::page_get_width");
        }
        return w;
    }

    /// Page height in points.
    float page_get_height(int page_index) const {
        int32_t code = 0;
        float h = pdf_page_get_height(ptr(), page_index, &code);
        if (code != 0) {
            throw Error(code, "Document::page_get_height");
        }
        return h;
    }

    /// The page's /MediaBox (ISO 32000-1 §14.11.2).
    Bbox page_get_media_box(int page_index) const {
        int32_t code = 0;
        Bbox box{};
        pdf_page_get_media_box(ptr(), page_index, &box.x, &box.y, &box.width,
                               &box.height, &code);
        if (code != 0) {
            throw Error(code, "Document::page_get_media_box");
        }
        return box;
    }

    /// The page's /CropBox (default: the media box), clipped to the media box.
    Bbox page_get_crop_box(int page_index) const {
        int32_t code = 0;
        Bbox box{};
        pdf_page_get_crop_box(ptr(), page_index, &box.x, &box.y, &box.width,
                              &box.height, &code);
        if (code != 0) {
            throw Error(code, "Document::page_get_crop_box");
        }
        return box;
    }

    /// The page's /ArtBox (default: the crop box), clipped to the media box.
    Bbox page_get_art_box(int page_index) const {
        int32_t code = 0;
        Bbox box{};
        pdf_page_get_art_box(ptr(), page_index, &box.x, &box.y, &box.width, &box.height,
                             &code);
        if (code != 0) {
            throw Error(code, "Document::page_get_art_box");
        }
        return box;
    }

    /// The page's /BleedBox (default: the crop box), clipped to the media box.
    Bbox page_get_bleed_box(int page_index) const {
        int32_t code = 0;
        Bbox box{};
        pdf_page_get_bleed_box(ptr(), page_index, &box.x, &box.y, &box.width,
                               &box.height, &code);
        if (code != 0) {
            throw Error(code, "Document::page_get_bleed_box");
        }
        return box;
    }

    /// The page's /TrimBox (default: the crop box), clipped to the media box.
    Bbox page_get_trim_box(int page_index) const {
        int32_t code = 0;
        Bbox box{};
        pdf_page_get_trim_box(ptr(), page_index, &box.x, &box.y, &box.width,
                              &box.height, &code);
        if (code != 0) {
            throw Error(code, "Document::page_get_trim_box");
        }
        return box;
    }

    /// Page rotation in degrees.
    int page_get_rotation(int page_index) const {
        int32_t code = 0;
        int32_t r = pdf_page_get_rotation(ptr(), page_index, &code);
        if (r < 0 || code != 0) {
            throw Error(code, "Document::page_get_rotation");
        }
        return r;
    }

    /// Laid-out elements for one page (0-based).
    std::vector<Element> page_get_elements(int page_index) const {
        int32_t code = 0;
        FfiElementList* list = pdf_page_get_elements(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, "Document::page_get_elements");
        }
        std::vector<Element> out;
        int32_t n = pdf_oxide_element_count(list);
        out.reserve(n < 0 ? 0 : static_cast<std::size_t>(n));
        try {
            for (int32_t i = 0; i < n; ++i) {
                Element e;
                code = 0;
                e.type = detail::take_string(pdf_oxide_element_get_type(list, i, &code),
                                             code, "Document::page_get_elements");
                code = 0;
                e.text = detail::take_string(pdf_oxide_element_get_text(list, i, &code),
                                             code, "Document::page_get_elements");
                code = 0;
                if (char* p = pdf_oxide_element_get_provenance(list, i, &code)) {
                    e.provenance =
                        detail::take_string(p, code, "Document::page_get_elements");
                }
                Bbox b{0, 0, 0, 0};
                pdf_oxide_element_get_rect(list, i, &b.x, &b.y, &b.width, &b.height,
                                           &code);
                e.rect = b;
                Bbox pb{0, 0, 0, 0};
                pdf_oxide_element_get_page_rect(list, i, &pb.x, &pb.y, &pb.width,
                                                &pb.height, &code);
                e.page_rect = pb;
                out.push_back(std::move(e));
            }
        } catch (...) {
            pdf_oxide_elements_free(list);
            throw;
        }
        pdf_oxide_elements_free(list);
        return out;
    }

    // ── PHASE-7 OCR (engine declared after Document) ────────────────────────

    /// True if the page is scanned/hybrid and benefits from OCR.
    bool ocr_page_needs_ocr(int page_index) const {
        int32_t code = 0;
        bool needs = pdf_ocr_page_needs_ocr(ptr(), page_index, &code);
        if (!needs && code != 0) {
            throw Error(code, "Document::ocr_page_needs_ocr");
        }
        return needs;
    }

    /// Extract text for a page via OCR. `engine` may be nullptr (native text
    /// extraction only). Declared inline after OcrEngine to borrow its handle.
    std::string ocr_extract_text(int page_index, const class OcrEngine* engine) const;

    // ── PHASE-8: in-rect extraction ──────────────────────────────────────────

    /// Reading-order text inside the rectangle (x,y,w,h) on `page_index`.
    std::string extract_text_in_rect(int page_index, float x, float y, float w,
                                     float h) const {
        int32_t code = 0;
        return detail::take_string(
            pdf_document_extract_text_in_rect(ptr(), page_index, x, y, w, h, &code),
            code, "Document::extract_text_in_rect");
    }

    /// Words inside the rectangle (x,y,w,h) on `page_index`.
    std::vector<Word> extract_words_in_rect(int page_index, float x, float y, float w,
                                            float h) const {
        int32_t code = 0;
        FfiWordList* list =
            pdf_document_extract_words_in_rect(ptr(), page_index, x, y, w, h, &code);
        if (list == nullptr) {
            throw Error(code, "Document::extract_words_in_rect");
        }
        return collect_words(list, "Document::extract_words_in_rect");
    }

    /// Text lines inside the rectangle (x,y,w,h) on `page_index`.
    std::vector<TextLine> extract_lines_in_rect(int page_index, float x, float y,
                                                float w, float h) const {
        int32_t code = 0;
        FfiTextLineList* list =
            pdf_document_extract_lines_in_rect(ptr(), page_index, x, y, w, h, &code);
        if (list == nullptr) {
            throw Error(code, "Document::extract_lines_in_rect");
        }
        return collect_lines(list, "Document::extract_lines_in_rect");
    }

    /// Tables inside the rectangle (x,y,w,h) on `page_index`.
    std::vector<Table> extract_tables_in_rect(int page_index, float x, float y, float w,
                                              float h) const {
        int32_t code = 0;
        FfiTableList* list =
            pdf_document_extract_tables_in_rect(ptr(), page_index, x, y, w, h, &code);
        if (list == nullptr) {
            throw Error(code, "Document::extract_tables_in_rect");
        }
        return collect_tables(list, "Document::extract_tables_in_rect");
    }

    /// Images inside the rectangle (x,y,w,h) on `page_index`.
    std::vector<Image> extract_images_in_rect(int page_index, float x, float y, float w,
                                              float h) const {
        int32_t code = 0;
        FfiImageList* list =
            pdf_document_extract_images_in_rect(ptr(), page_index, x, y, w, h, &code);
        if (list == nullptr) {
            throw Error(code, "Document::extract_images_in_rect");
        }
        return collect_images(list, "Document::extract_images_in_rect");
    }

    // ── PHASE-8: auto / classification extraction ────────────────────────────

    /// Auto-mode text (native + image OCR superset) for one page (0-based).
    std::string extract_text_auto(int page_index) const {
        int32_t code = 0;
        return detail::take_string(
            pdf_document_extract_text_auto(ptr(), page_index, &code), code,
            "Document::extract_text_auto");
    }

    /// Reading-order text for the whole document.
    std::string extract_all_text() const {
        int32_t code = 0;
        return detail::take_string(pdf_document_extract_all_text(ptr(), &code), code,
                                   "Document::extract_all_text");
    }

    /// Auto-mode extraction for one page with JSON options (empty = defaults).
    std::string extract_page_auto(int page_index,
                                  const std::string& options_json = "") const {
        int32_t code = 0;
        return detail::take_string(
            pdf_document_extract_page_auto(
                ptr(), page_index,
                options_json.empty() ? nullptr : detail::c_str(options_json), &code),
            code, "Document::extract_page_auto");
    }

    /// Classify a single page (JSON description of detected content type).
    std::string classify_page(int page_index) const {
        int32_t code = 0;
        return detail::take_string(pdf_document_classify_page(ptr(), page_index, &code),
                                   code, "Document::classify_page");
    }

    /// Classify the whole document (JSON description).
    std::string classify_document() const {
        int32_t code = 0;
        return detail::take_string(pdf_document_classify_document(ptr(), &code), code,
                                   "Document::classify_document");
    }

    /// The document's structured diagnostics as the raw C ABI JSON array ("[]"
    /// when there are none). Non-destructive.
    ///
    /// For records rather than a string, include `pdf_oxide/warnings.hpp` and
    /// call `pdf_oxide::structured_warnings(doc)`. That header is kept separate
    /// because it pulls in a ~920 KB JSON parser, and this binding is
    /// header-only — every translation unit including THIS header would
    /// otherwise pay for it whether or not it reads warnings.
    std::string structured_warnings_json() const {
        int32_t code = 0;
        return detail::take_string(pdf_document_structured_warnings(ptr(), &code), code,
                                   "Document::structured_warnings_json");
    }

    /// As `structured_warnings_json`, but drains: the returned entries are
    /// removed.
    std::string take_structured_warnings_json() const {
        int32_t code = 0;
        return detail::take_string(pdf_document_take_structured_warnings(ptr(), &code),
                                   code, "Document::take_structured_warnings_json");
    }

    // ── PHASE-8: header / footer / artifact removal ──────────────────────────

    /// Erase the detected header region on `page_index`. Returns the C status.
    int erase_header(int page_index) const {
        int32_t code = 0;
        int32_t r = pdf_document_erase_header(ptr(), page_index, &code);
        if (code != 0) {
            throw Error(code, "Document::erase_header");
        }
        return r;
    }
    /// Erase the detected footer region on `page_index`. Returns the C status.
    int erase_footer(int page_index) const {
        int32_t code = 0;
        int32_t r = pdf_document_erase_footer(ptr(), page_index, &code);
        if (code != 0) {
            throw Error(code, "Document::erase_footer");
        }
        return r;
    }
    /// Erase detected artifacts on `page_index`. Returns the C status.
    int erase_artifacts(int page_index) const {
        int32_t code = 0;
        int32_t r = pdf_document_erase_artifacts(ptr(), page_index, &code);
        if (code != 0) {
            throw Error(code, "Document::erase_artifacts");
        }
        return r;
    }
    /// Remove repeated headers across the document at `threshold` frequency.
    int remove_headers(float threshold) const {
        int32_t code = 0;
        int32_t r = pdf_document_remove_headers(ptr(), threshold, &code);
        if (code != 0) {
            throw Error(code, "Document::remove_headers");
        }
        return r;
    }
    /// Remove repeated footers across the document at `threshold` frequency.
    int remove_footers(float threshold) const {
        int32_t code = 0;
        int32_t r = pdf_document_remove_footers(ptr(), threshold, &code);
        if (code != 0) {
            throw Error(code, "Document::remove_footers");
        }
        return r;
    }
    /// Remove repeated artifacts across the document at `threshold` frequency.
    int remove_artifacts(float threshold) const {
        int32_t code = 0;
        int32_t r = pdf_document_remove_artifacts(ptr(), threshold, &code);
        if (code != 0) {
            throw Error(code, "Document::remove_artifacts");
        }
        return r;
    }

    // ── PHASE-8: AcroForm fields ─────────────────────────────────────────────

    /// All interactive form fields in the document (empty list when none).
    std::vector<FormField> get_form_fields() const {
        int32_t code = 0;
        FfiFormFieldList* list = pdf_document_get_form_fields(ptr(), &code);
        if (list == nullptr) {
            throw Error(code, "Document::get_form_fields");
        }
        std::vector<FormField> out;
        int32_t n = pdf_oxide_form_field_count(list);
        out.reserve(n < 0 ? 0 : static_cast<std::size_t>(n));
        try {
            for (int32_t i = 0; i < n; ++i) {
                FormField fld;
                code = 0;
                fld.name =
                    detail::take_string(pdf_oxide_form_field_get_name(list, i, &code),
                                        code, "Document::get_form_fields");
                fld.value =
                    detail::take_string(pdf_oxide_form_field_get_value(list, i, &code),
                                        code, "Document::get_form_fields");
                fld.type =
                    detail::take_string(pdf_oxide_form_field_get_type(list, i, &code),
                                        code, "Document::get_form_fields");
                fld.readonly = pdf_oxide_form_field_is_readonly(list, i, &code);
                fld.required = pdf_oxide_form_field_is_required(list, i, &code);
                out.push_back(std::move(fld));
            }
        } catch (...) {
            pdf_oxide_form_field_list_free(list);
            throw;
        }
        pdf_oxide_form_field_list_free(list);
        return out;
    }

    /// Export the current AcroForm field values. `format_type` selects the wire
    /// format (e.g. 0=FDF, 1=XFDF, 2=JSON per the core).
    std::vector<std::uint8_t> export_form_data_to_bytes(int format_type) const {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        std::uint8_t* p =
            pdf_document_export_form_data_to_bytes(ptr(), format_type, &out_len, &code);
        return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                                  "Document::export_form_data_to_bytes");
    }

    // ── PHASE-8: document structure / metadata ───────────────────────────────

    /// The document outline (bookmarks) as JSON.
    std::string get_outline() const {
        int32_t code = 0;
        return detail::take_string(pdf_document_get_outline(ptr(), &code), code,
                                   "Document::get_outline");
    }
    /// The label of every page as JSON, in page order: `[{"page":0,"label":"i"}, ...]`.
    std::string get_page_labels() const {
        int32_t code = 0;
        return detail::take_string(pdf_document_get_page_labels(ptr(), &code), code,
                                   "Document::get_page_labels");
    }
    /// The raw XMP metadata packet (XML string).
    std::string get_xmp_metadata() const {
        int32_t code = 0;
        return detail::take_string(pdf_document_get_xmp_metadata(ptr(), &code), code,
                                   "Document::get_xmp_metadata");
    }
    /// The document information dictionary (/Info) as the raw C ABI JSON
    /// object; absent entries are `null`.
    ///
    /// For a struct rather than a string, include `pdf_oxide/document_info.hpp`
    /// and call `pdf_oxide::document_info(doc)` (kept separate for the same
    /// reason as `warnings.hpp`: it pulls in the JSON parser).
    std::string document_info_json() const {
        int32_t code = 0;
        return detail::take_string(pdf_document_get_info_json(ptr(), &code), code,
                                   "Document::document_info_json");
    }
    /// The catalog's viewer settings (ISO 32000-1 §7.7.2 Table 28, §12.2
    /// Table 150) as the C ABI JSON object: `page_mode`, `page_layout`,
    /// `preferences`, `uri_base`, `needs_rendering`, `requirements`,
    /// `permissions`, `legal` and `collection`. An entry the document leaves
    /// out reads as its default.
    std::string viewer_settings_json() const {
        int32_t code = 0;
        return detail::take_string(pdf_document_get_viewer_settings(ptr(), &code), code,
                                   "Document::viewer_settings_json");
    }
    /// What the document does when opened (the catalog's /OpenAction) as the
    /// C ABI JSON object (`kind` `destination` or `action`), or `nullopt`
    /// when it has none.
    std::optional<std::string> open_action_json() const {
        int32_t code = 0;
        std::string json =
            detail::take_string(pdf_document_get_open_action(ptr(), &code), code,
                                "Document::open_action_json");
        if (json == "null")
            return std::nullopt;
        return json;
    }
    /// The original source bytes the document was opened from.
    std::vector<std::uint8_t> get_source_bytes() const {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        std::uint8_t* p = pdf_document_get_source_bytes(ptr(), &out_len, &code);
        return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                                  "Document::get_source_bytes");
    }
    /// True if the document carries an XFA form.
    bool has_xfa() const { return pdf_document_has_xfa(ptr()); }

    /// Plan a split of the document by top-level bookmarks. `options_json` may be
    /// empty for defaults. Returns the plan as JSON.
    std::string plan_split_by_bookmarks(const std::string& options_json = "") const {
        int32_t code = 0;
        return detail::take_string(
            pdf_document_plan_split_by_bookmarks(
                ptr(), options_json.empty() ? nullptr : detail::c_str(options_json),
                &code),
            code, "Document::plan_split_by_bookmarks");
    }

    // ── PHASE-8: signatures (document-level) ─────────────────────────────────

    /// Sign the document in place with `cert`. Returns the C status. Defined
    /// out-of-line below (needs the Certificate class).
    // Signing replaces the document: no other call on it may run at the
    // same time (it is not `const` for that reason).
    int sign(const class Certificate& cert, const std::string& reason = "",
             const std::string& location = "");

    /// Number of signatures present in the document.
    int get_signature_count() const {
        int32_t code = 0;
        int32_t n = pdf_document_get_signature_count(ptr(), &code);
        if (n < 0 || code != 0) {
            throw Error(code, "Document::get_signature_count");
        }
        return n;
    }

    /// The `index`-th signature as a SignatureInfo (takes ownership of the
    /// returned handle). Defined out-of-line below (needs SignatureInfo).
    class SignatureInfo get_signature(int index) const;

    /// Verify every signature in the document. Returns the C status code.
    int verify_all_signatures() const {
        int32_t code = 0;
        int32_t r = pdf_document_verify_all_signatures(ptr(), &code);
        if (code != 0) {
            throw Error(code, "Document::verify_all_signatures");
        }
        return r;
    }

    /// True (1) if the document carries a signature timestamp.
    int has_timestamp() const {
        int32_t code = 0;
        int32_t r = pdf_document_has_timestamp(ptr(), &code);
        if (code != 0) {
            throw Error(code, "Document::has_timestamp");
        }
        return r;
    }

    // ── PHASE-8: annotation extras / to-JSON accessors ───────────────────────
    //
    // These fetch the page's FfiAnnotationList, query the new per-annotation
    // accessors, then free it (mirroring page_annotations). Each returns the
    // value for annotation `ann_index` on `page_index`.

    /// 0xAARRGGBB color of annotation `ann_index` on `page_index`.
    std::uint32_t annotation_get_color(int page_index, int ann_index) const {
        return with_annotations<std::uint32_t>(
            page_index, "Document::annotation_get_color",
            [&](FfiAnnotationList* l, int32_t* c) {
                return pdf_oxide_annotation_get_color(l, ann_index, c);
            });
    }
    /// Creation date (epoch seconds) of annotation `ann_index`.
    std::int64_t annotation_get_creation_date(int page_index, int ann_index) const {
        return with_annotations<std::int64_t>(
            page_index, "Document::annotation_get_creation_date",
            [&](FfiAnnotationList* l, int32_t* c) {
                return pdf_oxide_annotation_get_creation_date(l, ann_index, c);
            });
    }
    /// Modification date (epoch seconds) of annotation `ann_index`.
    std::int64_t annotation_get_modification_date(int page_index, int ann_index) const {
        return with_annotations<std::int64_t>(
            page_index, "Document::annotation_get_modification_date",
            [&](FfiAnnotationList* l, int32_t* c) {
                return pdf_oxide_annotation_get_modification_date(l, ann_index, c);
            });
    }
    /// True if annotation `ann_index` is hidden.
    bool annotation_is_hidden(int page_index, int ann_index) const {
        return with_annotations<bool>(page_index, "Document::annotation_is_hidden",
                                      [&](FfiAnnotationList* l, int32_t* c) {
                                          return pdf_oxide_annotation_is_hidden(
                                              l, ann_index, c);
                                      });
    }
    /// True if annotation `ann_index` is marked deleted.
    bool annotation_is_marked_deleted(int page_index, int ann_index) const {
        return with_annotations<bool>(
            page_index, "Document::annotation_is_marked_deleted",
            [&](FfiAnnotationList* l, int32_t* c) {
                return pdf_oxide_annotation_is_marked_deleted(l, ann_index, c);
            });
    }
    /// True if annotation `ann_index` is printable.
    bool annotation_is_printable(int page_index, int ann_index) const {
        return with_annotations<bool>(page_index, "Document::annotation_is_printable",
                                      [&](FfiAnnotationList* l, int32_t* c) {
                                          return pdf_oxide_annotation_is_printable(
                                              l, ann_index, c);
                                      });
    }
    /// True if annotation `ann_index` is read-only.
    bool annotation_is_read_only(int page_index, int ann_index) const {
        return with_annotations<bool>(page_index, "Document::annotation_is_read_only",
                                      [&](FfiAnnotationList* l, int32_t* c) {
                                          return pdf_oxide_annotation_is_read_only(
                                              l, ann_index, c);
                                      });
    }
    /// QuadPoints count of highlight/markup annotation `ann_index`.
    int highlight_annotation_get_quad_points_count(int page_index,
                                                   int ann_index) const {
        return with_annotations<int>(
            page_index, "Document::highlight_annotation_get_quad_points_count",
            [&](FfiAnnotationList* l, int32_t* c) {
                return pdf_oxide_highlight_annotation_get_quad_points_count(
                    l, ann_index, c);
            });
    }
    /// The `quad_index`-th QuadPoint of highlight annotation `ann_index`.
    QuadPoint highlight_annotation_get_quad_point(int page_index, int ann_index,
                                                  int quad_index) const {
        return with_annotations<QuadPoint>(
            page_index, "Document::highlight_annotation_get_quad_point",
            [&](FfiAnnotationList* l, int32_t* c) {
                QuadPoint q{0, 0, 0, 0, 0, 0, 0, 0};
                pdf_oxide_highlight_annotation_get_quad_point(
                    l, ann_index, quad_index, &q.x1, &q.y1, &q.x2, &q.y2, &q.x3, &q.y3,
                    &q.x4, &q.y4, c);
                return q;
            });
    }
    /// The destination URI of link annotation `ann_index`; `std::nullopt` when
    /// it has none.
    std::optional<std::string> link_annotation_get_uri(int page_index,
                                                       int ann_index) const {
        int32_t code = 0;
        FfiAnnotationList* list =
            pdf_document_get_page_annotations(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, "Document::link_annotation_get_uri");
        }
        try {
            code = 0;
            std::optional<std::string> out = detail::take_optional_string(
                pdf_oxide_link_annotation_get_uri(list, ann_index, &code), code,
                "Document::link_annotation_get_uri");
            pdf_oxide_annotation_list_free(list);
            return out;
        } catch (...) {
            pdf_oxide_annotation_list_free(list);
            throw;
        }
    }
    /// The icon name of text/note annotation `ann_index`; `std::nullopt` when
    /// it has none.
    std::optional<std::string> text_annotation_get_icon_name(int page_index,
                                                             int ann_index) const {
        int32_t code = 0;
        FfiAnnotationList* list =
            pdf_document_get_page_annotations(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, "Document::text_annotation_get_icon_name");
        }
        try {
            code = 0;
            std::optional<std::string> out = detail::take_optional_string(
                pdf_oxide_text_annotation_get_icon_name(list, ann_index, &code), code,
                "Document::text_annotation_get_icon_name");
            pdf_oxide_annotation_list_free(list);
            return out;
        } catch (...) {
            pdf_oxide_annotation_list_free(list);
            throw;
        }
    }
    /// All annotations on `page_index` serialized as JSON.
    std::string annotations_to_json(int page_index) const {
        int32_t code = 0;
        FfiAnnotationList* list =
            pdf_document_get_page_annotations(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, "Document::annotations_to_json");
        }
        try {
            std::string out =
                detail::take_string(pdf_oxide_annotations_to_json(list, &code), code,
                                    "Document::annotations_to_json");
            pdf_oxide_annotation_list_free(list);
            return out;
        } catch (...) {
            pdf_oxide_annotation_list_free(list);
            throw;
        }
    }
    /// Laid-out page elements on `page_index` serialized as JSON.
    std::string elements_to_json(int page_index) const {
        int32_t code = 0;
        FfiElementList* list = pdf_page_get_elements(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, "Document::elements_to_json");
        }
        try {
            std::string out =
                detail::take_string(pdf_oxide_elements_to_json(list, &code), code,
                                    "Document::elements_to_json");
            pdf_oxide_elements_free(list);
            return out;
        } catch (...) {
            pdf_oxide_elements_free(list);
            throw;
        }
    }
    /// Embedded fonts on `page_index` serialized as JSON.
    std::string fonts_to_json(int page_index) const {
        int32_t code = 0;
        FfiFontList* list = pdf_document_get_embedded_fonts(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, "Document::fonts_to_json");
        }
        try {
            std::string out = detail::take_string(pdf_oxide_fonts_to_json(list, &code),
                                                  code, "Document::fonts_to_json");
            pdf_oxide_font_list_free(list);
            return out;
        } catch (...) {
            pdf_oxide_font_list_free(list);
            throw;
        }
    }
    /// The font size of embedded font `font_index` on `page_index`.
    float font_get_size(int page_index, int font_index) const {
        int32_t code = 0;
        FfiFontList* list = pdf_document_get_embedded_fonts(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, "Document::font_get_size");
        }
        float sz = pdf_oxide_font_get_size(list, font_index, &code);
        int32_t saved = code;
        pdf_oxide_font_list_free(list);
        if (saved != 0) {
            throw Error(saved, "Document::font_get_size");
        }
        return sz;
    }
    /// Search results for `term` on `page_index` serialized as JSON.
    std::string search_results_to_json(int page_index, const std::string& term,
                                       bool case_sensitive) const {
        int32_t code = 0;
        FfiSearchResults* list = pdf_document_search_page(
            ptr(), page_index, detail::c_str(term), case_sensitive, &code);
        if (list == nullptr) {
            throw Error(code, "Document::search_results_to_json");
        }
        try {
            std::string out =
                detail::take_string(pdf_oxide_search_results_to_json(list, &code), code,
                                    "Document::search_results_to_json");
            pdf_oxide_search_result_free(list);
            return out;
        } catch (...) {
            pdf_oxide_search_result_free(list);
            throw;
        }
    }

    // ── PHASE-8: office export / PDF-A conversion ────────────────────────────

    /// Convert the document to a DOCX (Office Open XML) byte buffer.
    std::vector<std::uint8_t> to_docx() const {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        std::uint8_t* p = pdf_document_to_docx(ptr(), &out_len, &code);
        return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                                  "Document::to_docx");
    }
    /// Convert the document to a PPTX byte buffer.
    std::vector<std::uint8_t> to_pptx() const {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        std::uint8_t* p = pdf_document_to_pptx(ptr(), &out_len, &code);
        return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                                  "Document::to_pptx");
    }
    /// Convert the document to an XLSX byte buffer.
    std::vector<std::uint8_t> to_xlsx() const {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        std::uint8_t* p = pdf_document_to_xlsx(ptr(), &out_len, &code);
        return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                                  "Document::to_xlsx");
    }

    /// Convert the document to PDF/A in place at `level`. Returns true on
    /// success. It replaces the document: no other call on it may run at the
    /// same time (it is not `const` for that reason).
    bool convert_to_pdf_a(int level) {
        int32_t code = 0;
        bool ok = pdf_convert_to_pdf_a(ptr(), level, &code);
        if (!ok && code != 0) {
            throw Error(code, "Document::convert_to_pdf_a");
        }
        return ok;
    }

    // ── PHASE-8: office import (static constructors) ─────────────────────────

    /// Open a Document from DOCX bytes.
    static Document open_from_docx_bytes(const std::vector<std::uint8_t>& data) {
        int32_t code = 0;
        PdfDocument* h =
            pdf_document_open_from_docx_bytes(data.data(), data.size(), &code);
        if (h == nullptr) {
            throw Error(code, "Document::open_from_docx_bytes");
        }
        return Document(h);
    }
    /// Open a Document from PPTX bytes.
    static Document open_from_pptx_bytes(const std::vector<std::uint8_t>& data) {
        int32_t code = 0;
        PdfDocument* h =
            pdf_document_open_from_pptx_bytes(data.data(), data.size(), &code);
        if (h == nullptr) {
            throw Error(code, "Document::open_from_pptx_bytes");
        }
        return Document(h);
    }
    /// Open a Document from XLSX bytes.
    static Document open_from_xlsx_bytes(const std::vector<std::uint8_t>& data) {
        int32_t code = 0;
        PdfDocument* h =
            pdf_document_open_from_xlsx_bytes(data.data(), data.size(), &code);
        if (h == nullptr) {
            throw Error(code, "Document::open_from_xlsx_bytes");
        }
        return Document(h);
    }

    /// Free the native handle now (idempotent). RAII also frees at scope exit;
    /// this is the explicit close for API symmetry with the other bindings.
    void close() { handle_.reset(); }

  private:
    struct Deleter {
        void operator()(PdfDocument* h) const noexcept {
            if (h)
                pdf_document_free(h);
        }
    };
    explicit Document(PdfDocument* h) : handle_(h) {}
    /// Marshal an FfiSearchResults handle into SearchResult values, then free it
    /// with pdf_oxide_search_result_free (NB: not a *_list_free).
    static std::vector<SearchResult> collect_search_results(FfiSearchResults* list,
                                                            const char* op) {
        std::vector<SearchResult> out;
        int32_t code = 0;
        int32_t n = pdf_oxide_search_result_count(list);
        out.reserve(n < 0 ? 0 : static_cast<std::size_t>(n));
        try {
            for (int32_t i = 0; i < n; ++i) {
                SearchResult r;
                code = 0;
                r.text = detail::take_string(
                    pdf_oxide_search_result_get_text(list, i, &code), code, op);
                r.page = pdf_oxide_search_result_get_page(list, i, &code);
                Bbox b{0, 0, 0, 0};
                pdf_oxide_search_result_get_bbox(list, i, &b.x, &b.y, &b.width,
                                                 &b.height, &code);
                r.bbox = b;
                int32_t boxes =
                    pdf_oxide_search_result_get_span_box_count(list, i, &code);
                if (code != 0) {
                    throw Error(code, op);
                }
                for (int32_t k = 0; k < boxes; ++k) {
                    Bbox s{0, 0, 0, 0};
                    pdf_oxide_search_result_get_span_box(list, i, k, &s.x, &s.y,
                                                         &s.width, &s.height, &code);
                    if (code != 0) {
                        throw Error(code, op);
                    }
                    r.span_boxes.push_back(s);
                }
                r.bbox_from_glyphs =
                    pdf_oxide_search_result_get_bbox_from_glyphs(list, i, &code);
                if (code != 0) {
                    throw Error(code, op);
                }
                out.push_back(std::move(r));
            }
        } catch (...) {
            pdf_oxide_search_result_free(list);
            throw;
        }
        pdf_oxide_search_result_free(list);
        return out;
    }

    // ── shared list marshallers (consume + free the passed handle) ──────────
    // Each reads its whole list in one call (`pdf_oxide_*_list_records`): an
    // array of plain structs whose strings are borrowed from the list
    // (pointer and length, no NUL) until it is freed.

    /// A borrowed string; an absent one (a table cell past the end of its
    /// row) reads as empty, in every binding.
    static std::string borrowed_string(PdfOxideStr s, const char* /*op*/) {
        if (s.ptr == nullptr) {
            return std::string();
        }
        return std::string(s.ptr, s.len);
    }
    /// Throws the error a `*_list_records` call reported in `code`, and
    /// clamps its count `n`.
    static void check_records(int32_t& n, int32_t code, const char* op) {
        if (code != 0) {
            throw Error(code, op);
        }
        if (n < 0)
            n = 0;
    }
    static std::vector<Char> collect_chars(FfiCharList* list, const char* op) {
        std::vector<Char> out;
        try {
            int32_t n = 0, code = 0;
            const PdfOxideCharRecord* recs =
                pdf_oxide_char_list_records(list, &n, &code);
            check_records(n, code, op);
            out.reserve(static_cast<std::size_t>(n));
            for (int32_t i = 0; i < n; ++i) {
                const PdfOxideCharRecord& r = recs[i];
                Char c;
                c.character = r.character;
                c.bbox = Bbox{r.x, r.y, r.width, r.height};
                c.font_name = borrowed_string(r.font_name, op);
                c.font_size = r.font_size;
                c.synthetic = r.synthetic != 0;
                c.ascent = r.ascent;
                c.descent = r.descent;
                c.rendered_advance = r.rendered_advance;
                c.sequence = r.sequence;
                if (r.has_matrix) {
                    std::array<float, 6> m{};
                    std::copy(std::begin(r.matrix), std::end(r.matrix), m.begin());
                    c.matrix = m;
                }
                if (r.has_font_ascent)
                    c.font_ascent = r.font_ascent;
                if (r.has_font_descent)
                    c.font_descent = r.font_descent;
                std::copy(std::begin(r.color), std::end(r.color), c.color.begin());
                if (r.has_stroke_color) {
                    std::array<float, 3> k{};
                    std::copy(std::begin(r.stroke_color), std::end(r.stroke_color),
                              k.begin());
                    c.stroke_color = k;
                }
                c.render_mode = r.render_mode;
                out.push_back(std::move(c));
            }
        } catch (...) {
            pdf_oxide_char_list_free(list);
            throw;
        }
        pdf_oxide_char_list_free(list);
        return out;
    }
    static std::vector<Word> collect_words(FfiWordList* list, const char* op) {
        std::vector<Word> out;
        try {
            int32_t n = 0, code = 0;
            const PdfOxideWordRecord* recs =
                pdf_oxide_word_list_records(list, &n, &code);
            check_records(n, code, op);
            out.reserve(static_cast<std::size_t>(n));
            for (int32_t i = 0; i < n; ++i) {
                const PdfOxideWordRecord& r = recs[i];
                Word w;
                w.text = borrowed_string(r.text, op);
                w.bbox = Bbox{r.x, r.y, r.width, r.height};
                w.font_name = borrowed_string(r.font_name, op);
                w.font_size = r.font_size;
                w.bold = r.is_bold != 0;
                w.sequence = r.sequence;
                w.rotation_degrees = r.rotation_degrees;
                out.push_back(std::move(w));
            }
        } catch (...) {
            pdf_oxide_word_list_free(list);
            throw;
        }
        pdf_oxide_word_list_free(list);
        return out;
    }
    static std::vector<TextLine> collect_lines(FfiTextLineList* list, const char* op) {
        std::vector<TextLine> out;
        try {
            int32_t n = 0, code = 0;
            const PdfOxideLineRecord* recs =
                pdf_oxide_line_list_records(list, &n, &code);
            check_records(n, code, op);
            out.reserve(static_cast<std::size_t>(n));
            for (int32_t i = 0; i < n; ++i) {
                const PdfOxideLineRecord& r = recs[i];
                TextLine l;
                l.text = borrowed_string(r.text, op);
                l.bbox = Bbox{r.x, r.y, r.width, r.height};
                l.word_count = r.word_count;
                out.push_back(std::move(l));
            }
        } catch (...) {
            pdf_oxide_line_list_free(list);
            throw;
        }
        pdf_oxide_line_list_free(list);
        return out;
    }
    static std::vector<Table> collect_tables(FfiTableList* list, const char* op) {
        std::vector<Table> out;
        try {
            int32_t n = 0, code = 0;
            const PdfOxideTableRecord* recs =
                pdf_oxide_table_list_records(list, &n, &code);
            check_records(n, code, op);
            out.reserve(static_cast<std::size_t>(n));
            for (int32_t i = 0; i < n; ++i) {
                const PdfOxideTableRecord& r = recs[i];
                Table t;
                t.row_count = r.row_count;
                t.col_count = r.col_count;
                t.has_header = r.has_header != 0;
                std::size_t cells =
                    static_cast<std::size_t>(r.row_count < 0 ? 0 : r.row_count) *
                    static_cast<std::size_t>(r.col_count < 0 ? 0 : r.col_count);
                t.cells.reserve(cells);
                for (std::size_t k = 0; k < cells; ++k) {
                    t.cells.push_back(borrowed_string(r.cells[k], op));
                }
                out.push_back(std::move(t));
            }
        } catch (...) {
            pdf_oxide_table_list_free(list);
            throw;
        }
        pdf_oxide_table_list_free(list);
        return out;
    }
    /// Fill `img`'s placement (bbox, rotation, matrix); throws Error on a
    /// non-zero code. A false bbox return with code 0 means no placement.
    static void read_image_placement(FfiImageList* list, int32_t i, Image& img,
                                     const char* op) {
        int32_t code = 0;
        Bbox box{};
        if (pdf_oxide_image_get_bbox(list, i, &box.x, &box.y, &box.width, &box.height,
                                     &code)) {
            img.bbox = box;
        }
        if (code != 0) {
            throw Error(code, op);
        }
        img.rotation = pdf_oxide_image_get_rotation(list, i, &code);
        if (code != 0) {
            throw Error(code, op);
        }
        pdf_oxide_image_get_matrix(list, i, img.matrix.data(), &code);
        if (code != 0) {
            throw Error(code, op);
        }
    }
    static std::vector<Image> collect_images(FfiImageList* list, const char* op) {
        std::vector<Image> out;
        int32_t code = 0;
        int32_t n = pdf_oxide_image_count(list);
        out.reserve(n < 0 ? 0 : static_cast<std::size_t>(n));
        try {
            for (int32_t i = 0; i < n; ++i) {
                Image img;
                code = 0;
                img.width = pdf_oxide_image_get_width(list, i, &code);
                img.height = pdf_oxide_image_get_height(list, i, &code);
                img.bits_per_component =
                    pdf_oxide_image_get_bits_per_component(list, i, &code);
                img.format = detail::take_string(
                    pdf_oxide_image_get_format(list, i, &code), code, op);
                img.colorspace = detail::take_string(
                    pdf_oxide_image_get_colorspace(list, i, &code), code, op);
                int32_t data_len = 0;
                std::uint8_t* p = pdf_oxide_image_get_data(list, i, &data_len, &code);
                img.data = detail::take_bytes(
                    p, static_cast<std::size_t>(data_len < 0 ? 0 : data_len), code, op);
                read_image_placement(list, i, img, op);
                out.push_back(std::move(img));
            }
        } catch (...) {
            pdf_oxide_image_list_free(list);
            throw;
        }
        pdf_oxide_image_list_free(list);
        return out;
    }

    /// Fetch the page's FfiAnnotationList, run `fn(list, &code)`, free the list,
    /// and rethrow as Error on a non-zero code. Used by the annotation-extras
    /// accessors so their list lifetime/cleanup is identical everywhere.
    template <typename T, typename Fn>
    T with_annotations(int page_index, const char* op, Fn&& fn) const {
        int32_t code = 0;
        FfiAnnotationList* list =
            pdf_document_get_page_annotations(ptr(), page_index, &code);
        if (list == nullptr) {
            throw Error(code, op);
        }
        code = 0;
        T value;
        try {
            value = fn(list, &code);
        } catch (...) {
            pdf_oxide_annotation_list_free(list);
            throw;
        }
        int32_t saved = code;
        pdf_oxide_annotation_list_free(list);
        if (saved != 0) {
            throw Error(saved, op);
        }
        return value;
    }

    PdfDocument* ptr() const {
        if (!handle_)
            throw Error(0, "Document is closed");
        return handle_.get();
    }
    std::unique_ptr<PdfDocument, Deleter> handle_;
};

/// A 0-based page view bound to a Document. Holds a non-owning reference to the
/// Document, which MUST outlive the Page. Each accessor delegates to the
/// corresponding per-page Document method with the stored index.
class Document::Page {
  public:
    /// Reading-order text for this page.
    std::string text() const { return doc_->extract_text(index_); }
    /// Markdown for this page.
    std::string markdown() const { return doc_->to_markdown(index_); }
    /// HTML for this page.
    std::string html() const { return doc_->to_html(index_); }
    /// Plain text for this page.
    std::string plain_text() const { return doc_->to_plain_text(index_); }

    /// 0-based page index.
    int index() const noexcept { return index_; }

  private:
    friend class Document;
    Page(const Document* doc, int index) : doc_(doc), index_(index) {}
    const Document* doc_;
    int index_;
};

inline Document::Page Document::page(int index) const& {
    return Document::Page(this, index);
}

/// A PDF produced by a builder (from markdown/html/text). Move-only.
class Pdf {
  public:
    /// Build a PDF from Markdown.
    static Pdf from_markdown(const std::string& markdown) {
        int32_t code = 0;
        ::Pdf* h = pdf_from_markdown(detail::c_str(markdown), &code);
        if (h == nullptr) {
            throw Error(code, "Pdf::from_markdown");
        }
        return Pdf(h);
    }

    /// Build a PDF from HTML.
    static Pdf from_html(const std::string& html) {
        int32_t code = 0;
        ::Pdf* h = pdf_from_html(detail::c_str(html), &code);
        if (h == nullptr) {
            throw Error(code, "Pdf::from_html");
        }
        return Pdf(h);
    }

    /// Build a PDF from plain text.
    static Pdf from_text(const std::string& text) {
        int32_t code = 0;
        ::Pdf* h = pdf_from_text(detail::c_str(text), &code);
        if (h == nullptr) {
            throw Error(code, "Pdf::from_text");
        }
        return Pdf(h);
    }

    // ── PHASE-7 constructors ─────────────────────────────────────────────

    /// Build a single-page PDF wrapping the image at `path`.
    static Pdf from_image(const std::string& path) {
        int32_t code = 0;
        ::Pdf* h = pdf_from_image(detail::c_str(path), &code);
        if (h == nullptr) {
            throw Error(code, "Pdf::from_image");
        }
        return Pdf(h);
    }

    /// Build a single-page PDF wrapping in-memory image `data`.
    static Pdf from_image_bytes(const std::vector<std::uint8_t>& data) {
        // The C interface takes a 32-bit length: a longer input is refused.
        if (data.size() > static_cast<std::size_t>(INT32_MAX)) {
            throw Error(1, "Pdf::from_image_bytes");
        }
        int32_t code = 0;
        ::Pdf* h =
            pdf_from_image_bytes(data.data(), static_cast<int32_t>(data.size()), &code);
        if (h == nullptr) {
            throw Error(code, "Pdf::from_image_bytes");
        }
        return Pdf(h);
    }

    /// Build a PDF from HTML + CSS with one optional embedded font (empty
    /// `font_bytes` for none).
    static Pdf from_html_css(const std::string& html, const std::string& css,
                             const std::vector<std::uint8_t>& font_bytes = {}) {
        int32_t code = 0;
        ::Pdf* h =
            pdf_from_html_css(detail::c_str(html), detail::c_str(css),
                              font_bytes.empty() ? nullptr : font_bytes.data(),
                              static_cast<std::uintptr_t>(font_bytes.size()), &code);
        if (h == nullptr) {
            throw Error(code, "Pdf::from_html_css");
        }
        return Pdf(h);
    }

    /// Build a PDF from HTML + CSS with a multi-font cascade. `families` and
    /// `fonts` are parallel arrays of the same length.
    static Pdf
    from_html_css_with_fonts(const std::string& html, const std::string& css,
                             const std::vector<std::string>& families,
                             const std::vector<std::vector<std::uint8_t>>& fonts) {
        std::vector<const char*> fam_ptrs;
        std::vector<const std::uint8_t*> font_ptrs;
        std::vector<std::uintptr_t> font_lens;
        fam_ptrs.reserve(families.size());
        font_ptrs.reserve(fonts.size());
        font_lens.reserve(fonts.size());
        for (const auto& f : families) {
            fam_ptrs.push_back(detail::c_str(f));
        }
        for (const auto& b : fonts) {
            font_ptrs.push_back(b.data());
            font_lens.push_back(static_cast<std::uintptr_t>(b.size()));
        }
        int32_t code = 0;
        ::Pdf* h = pdf_from_html_css_with_fonts(
            detail::c_str(html), detail::c_str(css),
            fam_ptrs.empty() ? nullptr : fam_ptrs.data(),
            font_ptrs.empty() ? nullptr : font_ptrs.data(),
            font_lens.empty() ? nullptr : font_lens.data(),
            static_cast<std::uintptr_t>(fam_ptrs.size()), &code);
        if (h == nullptr) {
            throw Error(code, "Pdf::from_html_css_with_fonts");
        }
        return Pdf(h);
    }

    /// Write the PDF to a path.
    void save(const std::string& path) const {
        int32_t code = 0;
        if (pdf_save(ptr(), detail::c_str(path), &code) != 0) {
            throw Error(code, "Pdf::save");
        }
    }

    /// Serialize the PDF to bytes.
    std::vector<std::uint8_t> to_bytes() const {
        int32_t code = 0;
        int32_t len = 0;
        std::uint8_t* p = pdf_save_to_bytes(ptr(), &len, &code);
        return detail::take_bytes(p, static_cast<std::size_t>(len < 0 ? 0 : len), code,
                                  "Pdf::to_bytes");
    }

    /// Number of pages in the built PDF (legacy Pdf-handle accessor).
    int page_count() const {
        int32_t code = 0;
        int32_t n = pdf_get_page_count(ptr(), &code);
        if (n < 0 || code != 0) {
            throw Error(code, "Pdf::page_count");
        }
        return n;
    }

    /// Free the native handle now (idempotent). RAII also frees at scope exit.
    void close() { handle_.reset(); }

  private:
    struct Deleter {
        void operator()(::Pdf* h) const noexcept {
            if (h)
                pdf_free(h);
        }
    };
    explicit Pdf(::Pdf* h) : handle_(h) {}
    ::Pdf* ptr() const {
        if (!handle_)
            throw Error(0, "Pdf is closed");
        return handle_.get();
    }
    std::unique_ptr<::Pdf, Deleter> handle_;
};

/// A single rectangle to erase, in page user-space coordinates.
struct EraseRect {
    double x;
    double y;
    double width;
    double height;
};

/// An open PDF for in-place editing (rotate/crop/redact/flatten/merge/save).
///
/// Threading: not shareable. Every call mutates the native handle, so calls on
/// one DocumentEditor must be serialized by the caller; distinct editors are
/// independent. See the README, "Threads and concurrency".
/// Move-only; owns the native DocumentEditor handle and frees it on destruction.
/// int32 status returns are treated as 0 = success; a non-zero status (or a set
/// error_code) raises Error. The is_* query functions are exposed as bool
/// (1 = true).
class DocumentEditor {
  public:
    /// Open a PDF for editing from a filesystem path.
    static DocumentEditor open(const std::string& path) {
        int32_t code = 0;
        ::DocumentEditor* h = document_editor_open(detail::c_str(path), &code);
        if (h == nullptr) {
            throw Error(code, "DocumentEditor::open");
        }
        return DocumentEditor(h);
    }

    /// Open a PDF for editing from in-memory bytes.
    static DocumentEditor open_from_bytes(const std::vector<std::uint8_t>& data) {
        int32_t code = 0;
        ::DocumentEditor* h =
            document_editor_open_from_bytes(data.data(), data.size(), &code);
        if (h == nullptr) {
            throw Error(code, "DocumentEditor::open_from_bytes");
        }
        return DocumentEditor(h);
    }

    /// Number of pages.
    int page_count() const {
        int32_t code = 0;
        int32_t n = document_editor_get_page_count(ptr(), &code);
        if (n < 0) {
            throw Error(code, "DocumentEditor::page_count");
        }
        return n;
    }

    /// PDF version.
    Version version() const {
        Version v{0, 0};
        document_editor_get_version(ptr(), &v.major, &v.minor);
        return v;
    }

    /// True if the editor has pending modifications.
    bool is_modified() const { return document_editor_is_modified(ptr()); }

    /// The source path the editor was opened from (empty if from bytes).
    std::string get_source_path() const {
        int32_t code = 0;
        return detail::take_string(document_editor_get_source_path(ptr(), &code), code,
                                   "DocumentEditor::get_source_path");
    }

    /// Producer (`/Info.Producer`); `std::nullopt` when the document has none.
    std::optional<std::string> get_producer() const {
        int32_t code = 0;
        return detail::take_optional_string(document_editor_get_producer(ptr(), &code),
                                            code, "DocumentEditor::get_producer");
    }

    /// Set the producer (`/Info.Producer`).
    void set_producer(const std::string& value) {
        int32_t code = 0;
        if (document_editor_set_producer(ptr(), detail::c_str(value), &code) != 0) {
            throw Error(code, "DocumentEditor::set_producer");
        }
    }

    /// Creation date (`/Info.CreationDate`, raw PDF date string);
    /// `std::nullopt` when the document has none.
    std::optional<std::string> get_creation_date() const {
        int32_t code = 0;
        return detail::take_optional_string(
            document_editor_get_creation_date(ptr(), &code), code,
            "DocumentEditor::get_creation_date");
    }

    /// Set the creation date (raw PDF date string, e.g. `D:20260421120000Z`).
    void set_creation_date(const std::string& date_str) {
        int32_t code = 0;
        if (document_editor_set_creation_date(ptr(), detail::c_str(date_str), &code) !=
            0) {
            throw Error(code, "DocumentEditor::set_creation_date");
        }
    }

    /// Delete the page at `page_index` (0-based).
    void delete_page(int page_index) {
        int32_t code = 0;
        if (document_editor_delete_page(ptr(), page_index, &code) != 0) {
            throw Error(code, "DocumentEditor::delete_page");
        }
    }

    /// Move the page at `from` (0-based) to `to`.
    void move_page(int from, int to) {
        int32_t code = 0;
        if (document_editor_move_page(ptr(), from, to, &code) != 0) {
            throw Error(code, "DocumentEditor::move_page");
        }
    }

    /// Rotate one page by `degrees` (additive, not absolute).
    void rotate_page_by(int page_index, int degrees) {
        int32_t code = 0;
        if (document_editor_rotate_page_by(
                ptr(), static_cast<std::uintptr_t>(page_index), degrees, &code) != 0) {
            throw Error(code, "DocumentEditor::rotate_page_by");
        }
    }

    /// Rotate all pages by `degrees` (additive).
    void rotate_all_pages(int degrees) {
        int32_t code = 0;
        if (document_editor_rotate_all_pages(ptr(), degrees, &code) != 0) {
            throw Error(code, "DocumentEditor::rotate_all_pages");
        }
    }

    /// Set the absolute rotation (degrees) of one page.
    void set_page_rotation(int page_index, int degrees) {
        int32_t code = 0;
        if (document_editor_set_page_rotation(ptr(), page_index, degrees, &code) != 0) {
            throw Error(code, "DocumentEditor::set_page_rotation");
        }
    }

    /// Get the absolute rotation (degrees) of one page.
    int get_page_rotation(int page_index) const {
        int32_t code = 0;
        int32_t deg = document_editor_get_page_rotation(ptr(), page_index, &code);
        if (deg < 0 || code != 0) {
            throw Error(code, "DocumentEditor::get_page_rotation");
        }
        return deg;
    }

    /// Crop margins (in points) off every page.
    void crop_margins(float left, float right, float top, float bottom) {
        int32_t code = 0;
        if (document_editor_crop_margins(ptr(), left, right, top, bottom, &code) != 0) {
            throw Error(code, "DocumentEditor::crop_margins");
        }
    }

    /// Get the CropBox of a page (0,0,0,0 if unset).
    Bbox get_page_crop_box(int page_index) const {
        int32_t code = 0;
        double x = 0, y = 0, w = 0, h = 0;
        if (document_editor_get_page_crop_box(ptr(),
                                              static_cast<std::uintptr_t>(page_index),
                                              &x, &y, &w, &h, &code) != 0) {
            throw Error(code, "DocumentEditor::get_page_crop_box");
        }
        return Bbox{static_cast<float>(x), static_cast<float>(y), static_cast<float>(w),
                    static_cast<float>(h)};
    }

    /// Set the CropBox of a page.
    void set_page_crop_box(int page_index, double x, double y, double w, double h) {
        int32_t code = 0;
        if (document_editor_set_page_crop_box(ptr(),
                                              static_cast<std::uintptr_t>(page_index),
                                              x, y, w, h, &code) != 0) {
            throw Error(code, "DocumentEditor::set_page_crop_box");
        }
    }

    /// Get the MediaBox of a page.
    Bbox get_page_media_box(int page_index) const {
        int32_t code = 0;
        double x = 0, y = 0, w = 0, h = 0;
        if (document_editor_get_page_media_box(ptr(),
                                               static_cast<std::uintptr_t>(page_index),
                                               &x, &y, &w, &h, &code) != 0) {
            throw Error(code, "DocumentEditor::get_page_media_box");
        }
        return Bbox{static_cast<float>(x), static_cast<float>(y), static_cast<float>(w),
                    static_cast<float>(h)};
    }

    /// Set the MediaBox of a page.
    void set_page_media_box(int page_index, double x, double y, double w, double h) {
        int32_t code = 0;
        if (document_editor_set_page_media_box(ptr(),
                                               static_cast<std::uintptr_t>(page_index),
                                               x, y, w, h, &code) != 0) {
            throw Error(code, "DocumentEditor::set_page_media_box");
        }
    }

    /// Mark a page's (0-based) redactions to be applied on save: what they
    /// cover is removed from the file.
    void apply_page_redactions(int page_index) {
        int32_t code = 0;
        if (document_editor_apply_page_redactions(
                ptr(), static_cast<std::uintptr_t>(page_index), &code) != 0) {
            throw Error(code, "DocumentEditor::apply_page_redactions");
        }
    }

    /// Mark every page's redactions to be applied on save.
    void apply_all_redactions() {
        int32_t code = 0;
        if (document_editor_apply_all_redactions(ptr(), &code) != 0) {
            throw Error(code, "DocumentEditor::apply_all_redactions");
        }
    }

    /// Erase a single rectangular region on a page (page user-space).
    void erase_region(int page_index, float x, float y, float w, float h) {
        int32_t code = 0;
        if (document_editor_erase_region(ptr(), page_index, x, y, w, h, &code) != 0) {
            throw Error(code, "DocumentEditor::erase_region");
        }
    }

    /// Erase multiple rectangular regions on a page (page user-space).
    void erase_regions(int page_index, const std::vector<EraseRect>& rects) {
        int32_t code = 0;
        std::vector<double> flat;
        flat.reserve(rects.size() * 4);
        for (const auto& r : rects) {
            flat.push_back(r.x);
            flat.push_back(r.y);
            flat.push_back(r.width);
            flat.push_back(r.height);
        }
        if (document_editor_erase_regions(ptr(),
                                          static_cast<std::uintptr_t>(page_index),
                                          flat.data(), rects.size(), &code) != 0) {
            throw Error(code, "DocumentEditor::erase_regions");
        }
    }

    /// Clear all pending erase-region entries for a page.
    void clear_erase_regions(int page_index) {
        int32_t code = 0;
        if (document_editor_clear_erase_regions(
                ptr(), static_cast<std::uintptr_t>(page_index), &code) != 0) {
            throw Error(code, "DocumentEditor::clear_erase_regions");
        }
    }

    /// True if the page is marked for redaction.
    bool is_page_marked_for_redaction(int page_index) const {
        int32_t r = document_editor_is_page_marked_for_redaction(
            ptr(), static_cast<std::uintptr_t>(page_index));
        if (r < 0) {
            throw Error(r, "DocumentEditor::is_page_marked_for_redaction");
        }
        return r == 1;
    }

    /// Remove the redaction mark from a page.
    void unmark_page_for_redaction(int page_index) {
        int32_t code = 0;
        if (document_editor_unmark_page_for_redaction(
                ptr(), static_cast<std::uintptr_t>(page_index), &code) != 0) {
            throw Error(code, "DocumentEditor::unmark_page_for_redaction");
        }
    }

    /// Flatten all forms in the document (bake values into page content).
    void flatten_forms() {
        int32_t code = 0;
        if (document_editor_flatten_forms(ptr(), &code) != 0) {
            throw Error(code, "DocumentEditor::flatten_forms");
        }
    }

    /// Flatten forms on a specific page (0-based).
    void flatten_forms_on_page(int page_index) {
        int32_t code = 0;
        if (document_editor_flatten_forms_on_page(ptr(), page_index, &code) != 0) {
            throw Error(code, "DocumentEditor::flatten_forms_on_page");
        }
    }

    /// Flatten annotations on a single page (0-based).
    void flatten_annotations(int page_index) {
        int32_t code = 0;
        if (document_editor_flatten_annotations(ptr(), page_index, &code) != 0) {
            throw Error(code, "DocumentEditor::flatten_annotations");
        }
    }

    /// Flatten all annotations across the document.
    void flatten_all_annotations() {
        int32_t code = 0;
        if (document_editor_flatten_all_annotations(ptr(), &code) != 0) {
            throw Error(code, "DocumentEditor::flatten_all_annotations");
        }
    }

    /// Number of warnings collected during the last form-flattening save.
    int flatten_warnings_count() const {
        int32_t n = document_editor_flatten_warnings_count(ptr());
        return n < 0 ? 0 : n;
    }

    /// The `index`-th flatten warning message.
    std::string flatten_warning(int index) const {
        int32_t code = 0;
        return detail::take_string(document_editor_flatten_warning(ptr(), index, &code),
                                   code, "DocumentEditor::flatten_warning");
    }

    /// True if the page is marked for annotation-flatten.
    bool is_page_marked_for_flatten(int page_index) const {
        int32_t r = document_editor_is_page_marked_for_flatten(
            ptr(), static_cast<std::uintptr_t>(page_index));
        if (r < 0) {
            throw Error(r, "DocumentEditor::is_page_marked_for_flatten");
        }
        return r == 1;
    }

    /// Remove the flatten mark from a page.
    void unmark_page_for_flatten(int page_index) {
        int32_t code = 0;
        if (document_editor_unmark_page_for_flatten(
                ptr(), static_cast<std::uintptr_t>(page_index), &code) != 0) {
            throw Error(code, "DocumentEditor::unmark_page_for_flatten");
        }
    }

    /// Set a form field value (UTF-8) by field name.
    void set_form_field_value(const std::string& name, const std::string& value) {
        int32_t code = 0;
        if (document_editor_set_form_field_value(ptr(), detail::c_str(name),
                                                 detail::c_str(value), &code) != 0) {
            throw Error(code, "DocumentEditor::set_form_field_value");
        }
    }

    /// Merge pages from a source PDF on disk into this document.
    void merge_from(const std::string& source_path) {
        int32_t code = 0;
        if (document_editor_merge_from(ptr(), detail::c_str(source_path), &code) != 0) {
            throw Error(code, "DocumentEditor::merge_from");
        }
    }

    /// Merge pages from an in-memory PDF into this document.
    void merge_from_bytes(const std::vector<std::uint8_t>& data) {
        int32_t code = 0;
        if (document_editor_merge_from_bytes(ptr(), data.data(), data.size(), &code) !=
            0) {
            throw Error(code, "DocumentEditor::merge_from_bytes");
        }
    }

    /// Convert the document to PDF/A in-place.
    /// level: 0=A1b 1=A1a 2=A2b 3=A2a 4=A2u 5=A3b 6=A3a 7=A3u.
    void convert_to_pdf_a(int level) {
        int32_t code = 0;
        if (document_editor_convert_to_pdf_a(ptr(), level, &code) != 0) {
            throw Error(code, "DocumentEditor::convert_to_pdf_a");
        }
    }

    /// Embed a file attachment into the document.
    void embed_file(const std::string& name, const std::vector<std::uint8_t>& data) {
        int32_t code = 0;
        if (document_editor_embed_file(ptr(), detail::c_str(name), data.data(),
                                       data.size(), &code) != 0) {
            throw Error(code, "DocumentEditor::embed_file");
        }
    }

    /// Extract a subset of pages (0-based indices) to a new in-memory PDF.
    std::vector<std::uint8_t>
    extract_pages_to_bytes(const std::vector<int32_t>& pages) const {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        std::uint8_t* p = document_editor_extract_pages_to_bytes(
            ptr(), pages.data(), pages.size(), &out_len, &code);
        return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                                  "DocumentEditor::extract_pages_to_bytes");
    }

    /// Save the edited document to a path.
    void save(const std::string& path) const {
        int32_t code = 0;
        if (document_editor_save(ptr(), detail::c_str(path), &code) != 0) {
            throw Error(code, "DocumentEditor::save");
        }
    }

    /// Save the edited document to bytes.
    std::vector<std::uint8_t> save_to_bytes() const {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        std::uint8_t* p = document_editor_save_to_bytes(ptr(), &out_len, &code);
        return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                                  "DocumentEditor::save_to_bytes");
    }

    /// Save to bytes with compression / garbage-collect / linearize options.
    std::vector<std::uint8_t> save_to_bytes_with_options(bool compress,
                                                         bool garbage_collect,
                                                         bool linearize) const {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        std::uint8_t* p = document_editor_save_to_bytes_with_options(
            ptr(), compress, garbage_collect, linearize, &out_len, &code);
        return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                                  "DocumentEditor::save_to_bytes_with_options");
    }

    /// Save the edited document AES-256 encrypted to a path.
    void save_encrypted(const std::string& path, const std::string& user_password,
                        const std::string& owner_password) const {
        int32_t code = 0;
        if (document_editor_save_encrypted(ptr(), detail::c_str(path),
                                           detail::c_str(user_password),
                                           detail::c_str(owner_password), &code) != 0) {
            throw Error(code, "DocumentEditor::save_encrypted");
        }
    }

    /// Save the edited document AES-256 encrypted to bytes.
    std::vector<std::uint8_t>
    save_encrypted_to_bytes(const std::string& user_password,
                            const std::string& owner_password) const {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        std::uint8_t* p = document_editor_save_encrypted_to_bytes(
            ptr(), detail::c_str(user_password), detail::c_str(owner_password),
            &out_len, &code);
        return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                                  "DocumentEditor::save_encrypted_to_bytes");
    }

    // ── PHASE-7 redaction (geometric, ISO 32000-1 §12.5.6.23) ───────────────

    /// Queue a redaction region on `page` (0-based). Coordinates and the overlay
    /// fill colour (r,g,b in 0..1) are page user-space / DeviceRGB.
    void redaction_add(int page, double x1, double y1, double x2, double y2, double r,
                       double g, double b) {
        int32_t code = 0;
        if (pdf_redaction_add(ptr(), static_cast<std::uintptr_t>(page), x1, y1, x2, y2,
                              r, g, b, &code) != 0) {
            throw Error(code, "DocumentEditor::redaction_add");
        }
    }

    /// Number of queued redaction regions for `page` (0-based).
    int redaction_count(int page) const {
        int32_t code = 0;
        int32_t n =
            pdf_redaction_count(ptr(), static_cast<std::uintptr_t>(page), &code);
        if (n < 0) {
            throw Error(code, "DocumentEditor::redaction_count");
        }
        return n;
    }

    /// Destructively apply all queued redactions. `scrub_metadata` also runs the
    /// document-scrub pass; (r,g,b) is the overlay fill colour (0..1). Returns
    /// the number of glyphs physically removed.
    int redaction_apply(bool scrub_metadata, double r, double g, double b) {
        int32_t code = 0;
        int32_t removed = pdf_redaction_apply(ptr(), scrub_metadata, r, g, b, &code);
        if (removed < 0) {
            throw Error(code, "DocumentEditor::redaction_apply");
        }
        return removed;
    }

    /// Sanitize the document without geometric redaction (strip /Info, XMP,
    /// document JavaScript, embedded files). Returns the number of constructs
    /// removed.
    int redaction_scrub_metadata() {
        int32_t code = 0;
        int32_t removed = pdf_redaction_scrub_metadata(ptr(), &code);
        if (removed < 0) {
            throw Error(code, "DocumentEditor::redaction_scrub_metadata");
        }
        return removed;
    }

    /// Stamp a generated barcode/QR onto `page` (0-based) at (x,y,width,height)
    /// in page user-space points. Declared inline after Barcode is defined.
    void add_barcode_to_page(int page_index, const class Barcode& barcode, float x,
                             float y, float width, float height);

    /// Import AcroForm field values from FDF `data` bytes. Returns the C status.
    int import_fdf_bytes(const std::vector<std::uint8_t>& data) const {
        int32_t code = 0;
        int32_t r = pdf_editor_import_fdf_bytes(
            ptr(), data.empty() ? nullptr : data.data(),
            static_cast<std::uintptr_t>(data.size()), &code);
        if (code != 0) {
            throw Error(code, "DocumentEditor::import_fdf_bytes");
        }
        return r;
    }

    /// Import AcroForm field values from XFDF `data` bytes. Returns the C status.
    int import_xfdf_bytes(const std::vector<std::uint8_t>& data) const {
        int32_t code = 0;
        int32_t r = pdf_editor_import_xfdf_bytes(
            ptr(), data.empty() ? nullptr : data.data(),
            static_cast<std::uintptr_t>(data.size()), &code);
        if (code != 0) {
            throw Error(code, "DocumentEditor::import_xfdf_bytes");
        }
        return r;
    }

    /// Free the native handle now (idempotent). RAII also frees at scope exit.
    void close() { handle_.reset(); }

  private:
    struct Deleter {
        void operator()(::DocumentEditor* h) const noexcept {
            if (h)
                document_editor_free(h);
        }
    };
    explicit DocumentEditor(::DocumentEditor* h) : handle_(h) {}
    ::DocumentEditor* ptr() const {
        if (!handle_)
            throw Error(0, "DocumentEditor is closed");
        return handle_.get();
    }
    std::unique_ptr<::DocumentEditor, Deleter> handle_;
};

// ── PDF CREATION builder API ─────────────────────────────────────────────────
//
// Three owned native handles mirroring the existing pattern (string-take +
// free_string, byte-take + free_bytes, closed-handle guard, RAII free on
// destruction):
//   EmbeddedFont    — a loaded TTF/OTF font (pdf_embedded_font_*). Consumed by a
//                     successful DocumentBuilder::register_embedded_font, after
//                     which the wrapper nulls its handle so it is NOT freed twice.
//   PageBuilder     — a page under construction (pdf_page_builder_*). Each op is
//                     fluent (returns *this). done() commits + consumes the
//                     handle; close()/dtor drop it via pdf_page_builder_free.
//   DocumentBuilder — the top-level builder (pdf_document_builder_*). Spawns
//                     PageBuilders, registers fonts, and builds/saves bytes.

/// A loaded TTF/OTF font for embedding. Move-only; owns the native EmbeddedFont
/// handle and frees it on destruction — UNLESS a successful
/// DocumentBuilder::register_embedded_font has consumed it (the wrapper handle
/// is nulled then, so the builder's ownership is not double-freed).
class EmbeddedFont {
  public:
    /// Load a TTF/OTF font from a filesystem path.
    static EmbeddedFont from_file(const std::string& path) {
        int32_t code = 0;
        ::EmbeddedFont* h = pdf_embedded_font_from_file(detail::c_str(path), &code);
        if (h == nullptr) {
            throw Error(code, "EmbeddedFont::from_file");
        }
        return EmbeddedFont(h);
    }

    /// Load a font from a byte buffer. `name` may be empty to use the
    /// PostScript name from the font face.
    static EmbeddedFont from_bytes(const std::vector<std::uint8_t>& data,
                                   const std::string& name = "") {
        int32_t code = 0;
        ::EmbeddedFont* h = pdf_embedded_font_from_bytes(
            data.data(), data.size(), name.empty() ? nullptr : detail::c_str(name),
            &code);
        if (h == nullptr) {
            throw Error(code, "EmbeddedFont::from_bytes");
        }
        return EmbeddedFont(h);
    }

    /// Free the native handle now (idempotent). RAII also frees at scope exit.
    void close() { handle_.reset(); }

  private:
    friend class DocumentBuilder;
    struct Deleter {
        void operator()(::EmbeddedFont* h) const noexcept {
            if (h)
                pdf_embedded_font_free(h);
        }
    };
    explicit EmbeddedFont(::EmbeddedFont* h) : handle_(h) {}
    ::EmbeddedFont* ptr() const {
        if (!handle_)
            throw Error(0, "EmbeddedFont is closed");
        return handle_.get();
    }
    /// Relinquish ownership of the native handle to the caller (the builder).
    /// After this the wrapper is empty and will not free the handle.
    ::EmbeddedFont* release() { return handle_.release(); }
    std::unique_ptr<::EmbeddedFont, Deleter> handle_;
};

/// A page under construction. Move-only; owns the native FfiPageBuilder handle.
/// Every layout op is fluent (returns *this). done() commits the buffered ops to
/// the parent DocumentBuilder and consumes the handle; after done() the wrapper
/// is empty. close()/dtor drop an uncommitted handle via pdf_page_builder_free.
class PageBuilder {
  public:
    // ── text + layout ────────────────────────────────────────────────────
    PageBuilder& font(const std::string& name, float size) {
        return op1(pdf_page_builder_font(ptr(), detail::c_str(name), size, &c()),
                   "font");
    }
    PageBuilder& at(float x, float y) {
        return op1(pdf_page_builder_at(ptr(), x, y, &c()), "at");
    }
    PageBuilder& text(const std::string& t) {
        return op1(pdf_page_builder_text(ptr(), detail::c_str(t), &c()), "text");
    }
    PageBuilder& heading(int level, const std::string& t) {
        return op1(pdf_page_builder_heading(ptr(), static_cast<std::uint8_t>(level),
                                            detail::c_str(t), &c()),
                   "heading");
    }
    PageBuilder& paragraph(const std::string& t) {
        return op1(pdf_page_builder_paragraph(ptr(), detail::c_str(t), &c()),
                   "paragraph");
    }
    PageBuilder& space(float points) {
        return op1(pdf_page_builder_space(ptr(), points, &c()), "space");
    }
    PageBuilder& horizontal_rule() {
        return op1(pdf_page_builder_horizontal_rule(ptr(), &c()), "horizontal_rule");
    }
    PageBuilder& columns(std::uint32_t column_count, float gap_pt,
                         const std::string& t) {
        return op1(pdf_page_builder_columns(ptr(), column_count, gap_pt,
                                            detail::c_str(t), &c()),
                   "columns");
    }
    PageBuilder& footnote(const std::string& ref_mark, const std::string& note_text) {
        return op1(pdf_page_builder_footnote(ptr(), detail::c_str(ref_mark),
                                             detail::c_str(note_text), &c()),
                   "footnote");
    }
    PageBuilder& inline_text(const std::string& t) {
        return op1(pdf_page_builder_inline(ptr(), detail::c_str(t), &c()),
                   "inline_text");
    }
    PageBuilder& inline_bold(const std::string& t) {
        return op1(pdf_page_builder_inline_bold(ptr(), detail::c_str(t), &c()),
                   "inline_bold");
    }
    PageBuilder& inline_italic(const std::string& t) {
        return op1(pdf_page_builder_inline_italic(ptr(), detail::c_str(t), &c()),
                   "inline_italic");
    }
    PageBuilder& inline_color(float r, float g, float b, const std::string& t) {
        return op1(
            pdf_page_builder_inline_color(ptr(), r, g, b, detail::c_str(t), &c()),
            "inline_color");
    }
    PageBuilder& newline() {
        return op1(pdf_page_builder_newline(ptr(), &c()), "newline");
    }

    // ── links ────────────────────────────────────────────────────────────
    PageBuilder& link_url(const std::string& url) {
        return op1(pdf_page_builder_link_url(ptr(), detail::c_str(url), &c()),
                   "link_url");
    }
    PageBuilder& link_page(int page_index) {
        return op1(pdf_page_builder_link_page(
                       ptr(), static_cast<std::uintptr_t>(page_index), &c()),
                   "link_page");
    }
    PageBuilder& link_named(const std::string& destination) {
        return op1(pdf_page_builder_link_named(ptr(), detail::c_str(destination), &c()),
                   "link_named");
    }
    PageBuilder& link_javascript(const std::string& script) {
        return op1(pdf_page_builder_link_javascript(ptr(), detail::c_str(script), &c()),
                   "link_javascript");
    }

    // ── page + field JS actions ──────────────────────────────────────────
    PageBuilder& on_open(const std::string& script) {
        return op1(pdf_page_builder_on_open(ptr(), detail::c_str(script), &c()),
                   "on_open");
    }
    PageBuilder& on_close(const std::string& script) {
        return op1(pdf_page_builder_on_close(ptr(), detail::c_str(script), &c()),
                   "on_close");
    }
    PageBuilder& field_keystroke(const std::string& script) {
        return op1(pdf_page_builder_field_keystroke(ptr(), detail::c_str(script), &c()),
                   "field_keystroke");
    }
    PageBuilder& field_format(const std::string& script) {
        return op1(pdf_page_builder_field_format(ptr(), detail::c_str(script), &c()),
                   "field_format");
    }
    PageBuilder& field_validate(const std::string& script) {
        return op1(pdf_page_builder_field_validate(ptr(), detail::c_str(script), &c()),
                   "field_validate");
    }
    PageBuilder& field_calculate(const std::string& script) {
        return op1(pdf_page_builder_field_calculate(ptr(), detail::c_str(script), &c()),
                   "field_calculate");
    }

    // ── text-mark annotations (RGB 0..1) ─────────────────────────────────
    PageBuilder& highlight(float r, float g, float b) {
        return op1(pdf_page_builder_highlight(ptr(), r, g, b, &c()), "highlight");
    }
    PageBuilder& underline(float r, float g, float b) {
        return op1(pdf_page_builder_underline(ptr(), r, g, b, &c()), "underline");
    }
    PageBuilder& strikeout(float r, float g, float b) {
        return op1(pdf_page_builder_strikeout(ptr(), r, g, b, &c()), "strikeout");
    }
    PageBuilder& squiggly(float r, float g, float b) {
        return op1(pdf_page_builder_squiggly(ptr(), r, g, b, &c()), "squiggly");
    }

    // ── note / watermark / stamp annotations ─────────────────────────────
    PageBuilder& sticky_note(const std::string& t) {
        return op1(pdf_page_builder_sticky_note(ptr(), detail::c_str(t), &c()),
                   "sticky_note");
    }
    PageBuilder& sticky_note_at(float x, float y, const std::string& t) {
        return op1(pdf_page_builder_sticky_note_at(ptr(), x, y, detail::c_str(t), &c()),
                   "sticky_note_at");
    }
    PageBuilder& watermark(const std::string& t) {
        return op1(pdf_page_builder_watermark(ptr(), detail::c_str(t), &c()),
                   "watermark");
    }
    PageBuilder& watermark_confidential() {
        return op1(pdf_page_builder_watermark_confidential(ptr(), &c()),
                   "watermark_confidential");
    }
    PageBuilder& watermark_draft() {
        return op1(pdf_page_builder_watermark_draft(ptr(), &c()), "watermark_draft");
    }
    PageBuilder& stamp(const std::string& type_name) {
        return op1(pdf_page_builder_stamp(ptr(), detail::c_str(type_name), &c()),
                   "stamp");
    }
    PageBuilder& freetext(float x, float y, float w, float h, const std::string& t) {
        return op1(pdf_page_builder_freetext(ptr(), x, y, w, h, detail::c_str(t), &c()),
                   "freetext");
    }

    // ── form fields ──────────────────────────────────────────────────────
    PageBuilder& text_field(const std::string& name, float x, float y, float w, float h,
                            const std::string& default_value = "") {
        return op1(pdf_page_builder_text_field(
                       ptr(), detail::c_str(name), x, y, w, h,
                       default_value.empty() ? nullptr : detail::c_str(default_value),
                       &c()),
                   "text_field");
    }
    PageBuilder& checkbox(const std::string& name, float x, float y, float w, float h,
                          bool checked) {
        return op1(pdf_page_builder_checkbox(ptr(), detail::c_str(name), x, y, w, h,
                                             checked ? 1 : 0, &c()),
                   "checkbox");
    }
    PageBuilder& combo_box(const std::string& name, float x, float y, float w, float h,
                           const std::vector<std::string>& options,
                           const std::string& selected = "") {
        std::vector<const char*> opts;
        opts.reserve(options.size());
        for (const auto& o : options) {
            opts.push_back(detail::c_str(o));
        }
        return op1(pdf_page_builder_combo_box(
                       ptr(), detail::c_str(name), x, y, w, h, opts.data(), opts.size(),
                       selected.empty() ? nullptr : detail::c_str(selected), &c()),
                   "combo_box");
    }
    PageBuilder& radio_group(const std::string& name,
                             const std::vector<std::string>& values,
                             const std::vector<float>& xs, const std::vector<float>& ys,
                             const std::vector<float>& ws, const std::vector<float>& hs,
                             const std::string& selected = "") {
        std::vector<const char*> vals;
        vals.reserve(values.size());
        for (const auto& v : values) {
            vals.push_back(detail::c_str(v));
        }
        return op1(pdf_page_builder_radio_group(
                       ptr(), detail::c_str(name), vals.data(), xs.data(), ys.data(),
                       ws.data(), hs.data(), values.size(),
                       selected.empty() ? nullptr : detail::c_str(selected), &c()),
                   "radio_group");
    }
    PageBuilder& push_button(const std::string& name, float x, float y, float w,
                             float h, const std::string& caption) {
        return op1(pdf_page_builder_push_button(ptr(), detail::c_str(name), x, y, w, h,
                                                detail::c_str(caption), &c()),
                   "push_button");
    }
    PageBuilder& signature_field(const std::string& name, float x, float y, float w,
                                 float h) {
        return op1(pdf_page_builder_signature_field(ptr(), detail::c_str(name), x, y, w,
                                                    h, &c()),
                   "signature_field");
    }

    // ── barcodes ─────────────────────────────────────────────────────────
    PageBuilder& barcode_1d(int barcode_type, const std::string& data, float x, float y,
                            float w, float h) {
        return op1(pdf_page_builder_barcode_1d(ptr(), barcode_type, detail::c_str(data),
                                               x, y, w, h, &c()),
                   "barcode_1d");
    }
    PageBuilder& barcode_qr(const std::string& data, float x, float y, float size) {
        return op1(
            pdf_page_builder_barcode_qr(ptr(), detail::c_str(data), x, y, size, &c()),
            "barcode_qr");
    }

    // ── images ───────────────────────────────────────────────────────────
    PageBuilder& image(const std::vector<std::uint8_t>& bytes, float x, float y,
                       float w, float h) {
        return op1(
            pdf_page_builder_image(ptr(), bytes.data(), bytes.size(), x, y, w, h, &c()),
            "image");
    }
    PageBuilder& image_with_alt(const std::vector<std::uint8_t>& bytes, float x,
                                float y, float w, float h,
                                const std::string& alt_text) {
        return op1(pdf_page_builder_image_with_alt(ptr(), bytes.data(), bytes.size(), x,
                                                   y, w, h, detail::c_str(alt_text),
                                                   &c()),
                   "image_with_alt");
    }
    PageBuilder& image_artifact(const std::vector<std::uint8_t>& bytes, float x,
                                float y, float w, float h) {
        return op1(pdf_page_builder_image_artifact(ptr(), bytes.data(), bytes.size(), x,
                                                   y, w, h, &c()),
                   "image_artifact");
    }

    // ── vector graphics ──────────────────────────────────────────────────
    PageBuilder& rect(float x, float y, float w, float h) {
        return op1(pdf_page_builder_rect(ptr(), x, y, w, h, &c()), "rect");
    }
    PageBuilder& filled_rect(float x, float y, float w, float h, float r, float g,
                             float b) {
        return op1(pdf_page_builder_filled_rect(ptr(), x, y, w, h, r, g, b, &c()),
                   "filled_rect");
    }
    PageBuilder& line(float x1, float y1, float x2, float y2) {
        return op1(pdf_page_builder_line(ptr(), x1, y1, x2, y2, &c()), "line");
    }
    PageBuilder& stroke_rect(float x, float y, float w, float h, float width, float r,
                             float g, float b) {
        return op1(
            pdf_page_builder_stroke_rect(ptr(), x, y, w, h, width, r, g, b, &c()),
            "stroke_rect");
    }
    PageBuilder& stroke_line(float x1, float y1, float x2, float y2, float width,
                             float r, float g, float b) {
        return op1(
            pdf_page_builder_stroke_line(ptr(), x1, y1, x2, y2, width, r, g, b, &c()),
            "stroke_line");
    }
    PageBuilder& stroke_rect_dashed(float x, float y, float w, float h, float width,
                                    float r, float g, float b,
                                    const std::vector<float>& dash_array, float phase) {
        return op1(pdf_page_builder_stroke_rect_dashed(
                       ptr(), x, y, w, h, width, r, g, b,
                       dash_array.empty() ? nullptr : dash_array.data(),
                       dash_array.size(), phase, &c()),
                   "stroke_rect_dashed");
    }
    PageBuilder& stroke_line_dashed(float x1, float y1, float x2, float y2, float width,
                                    float r, float g, float b,
                                    const std::vector<float>& dash_array, float phase) {
        return op1(pdf_page_builder_stroke_line_dashed(
                       ptr(), x1, y1, x2, y2, width, r, g, b,
                       dash_array.empty() ? nullptr : dash_array.data(),
                       dash_array.size(), phase, &c()),
                   "stroke_line_dashed");
    }
    PageBuilder& text_in_rect(float x, float y, float w, float h, const std::string& t,
                              int align) {
        return op1(pdf_page_builder_text_in_rect(ptr(), x, y, w, h, detail::c_str(t),
                                                 align, &c()),
                   "text_in_rect");
    }
    PageBuilder& new_page_same_size() {
        return op1(pdf_page_builder_new_page_same_size(ptr(), &c()),
                   "new_page_same_size");
    }

    // ── buffered table ───────────────────────────────────────────────────
    /// Buffer a table. `widths`/`aligns` are length n_columns; `cells` is
    /// row-major (n_rows × n_columns). `has_header` promotes the first row.
    PageBuilder& table(std::size_t n_columns, const std::vector<float>& widths,
                       const std::vector<int32_t>& aligns, std::size_t n_rows,
                       const std::vector<std::string>& cells, bool has_header) {
        std::vector<const char*> cell_ptrs;
        cell_ptrs.reserve(cells.size());
        for (const auto& s : cells) {
            cell_ptrs.push_back(detail::c_str(s));
        }
        return op1(pdf_page_builder_table(ptr(), n_columns, widths.data(),
                                          aligns.data(), n_rows, cell_ptrs.data(),
                                          has_header ? 1 : 0, &c()),
                   "table");
    }

    // ── streaming table ──────────────────────────────────────────────────
    PageBuilder& streaming_table_begin(std::size_t n_columns,
                                       const std::vector<std::string>& headers,
                                       const std::vector<float>& widths,
                                       const std::vector<int32_t>& aligns,
                                       bool repeat_header) {
        std::vector<const char*> hdrs;
        hdrs.reserve(headers.size());
        for (const auto& s : headers) {
            hdrs.push_back(detail::c_str(s));
        }
        return op1(pdf_page_builder_streaming_table_begin(ptr(), n_columns, hdrs.data(),
                                                          widths.data(), aligns.data(),
                                                          repeat_header ? 1 : 0, &c()),
                   "streaming_table_begin");
    }
    PageBuilder& streaming_table_begin_v2(
        std::size_t n_columns, const std::vector<std::string>& headers,
        const std::vector<float>& widths, const std::vector<int32_t>& aligns,
        bool repeat_header, int mode, std::size_t sample_rows, float min_col_width_pt,
        float max_col_width_pt, std::size_t max_rowspan) {
        std::vector<const char*> hdrs;
        hdrs.reserve(headers.size());
        for (const auto& s : headers) {
            hdrs.push_back(detail::c_str(s));
        }
        return op1(pdf_page_builder_streaming_table_begin_v2(
                       ptr(), n_columns, hdrs.data(), widths.data(), aligns.data(),
                       repeat_header ? 1 : 0, mode, sample_rows, min_col_width_pt,
                       max_col_width_pt, max_rowspan, &c()),
                   "streaming_table_begin_v2");
    }
    PageBuilder& streaming_table_set_batch_size(std::size_t batch_size) {
        return op1(
            pdf_page_builder_streaming_table_set_batch_size(ptr(), batch_size, &c()),
            "streaming_table_set_batch_size");
    }
    std::size_t streaming_table_pending_row_count() {
        return static_cast<std::size_t>(
            pdf_page_builder_streaming_table_pending_row_count(ptr()));
    }
    std::size_t streaming_table_batch_count() {
        return static_cast<std::size_t>(
            pdf_page_builder_streaming_table_batch_count(ptr()));
    }
    PageBuilder& streaming_table_flush() {
        return op1(pdf_page_builder_streaming_table_flush(ptr(), &c()),
                   "streaming_table_flush");
    }
    PageBuilder& streaming_table_push_row(const std::vector<std::string>& cells) {
        std::vector<const char*> cell_ptrs;
        cell_ptrs.reserve(cells.size());
        for (const auto& s : cells) {
            cell_ptrs.push_back(detail::c_str(s));
        }
        return op1(pdf_page_builder_streaming_table_push_row(ptr(), cell_ptrs.size(),
                                                             cell_ptrs.data(), &c()),
                   "streaming_table_push_row");
    }
    PageBuilder&
    streaming_table_push_row_v2(const std::vector<std::string>& cells,
                                const std::vector<std::uintptr_t>& rowspans) {
        std::vector<const char*> cell_ptrs;
        cell_ptrs.reserve(cells.size());
        for (const auto& s : cells) {
            cell_ptrs.push_back(detail::c_str(s));
        }
        return op1(pdf_page_builder_streaming_table_push_row_v2(
                       ptr(), cell_ptrs.size(), cell_ptrs.data(),
                       rowspans.empty() ? nullptr : rowspans.data(), &c()),
                   "streaming_table_push_row_v2");
    }
    PageBuilder& streaming_table_finish() {
        return op1(pdf_page_builder_streaming_table_finish(ptr(), &c()),
                   "streaming_table_finish");
    }

    /// Commit this page's buffered ops to its parent builder. **Consumes** the
    /// handle — after a successful call the wrapper is empty (no further ops).
    void done() {
        int32_t code = 0;
        if (pdf_page_builder_done(ptr(), &code) != 0) {
            throw Error(code, "PageBuilder::done");
        }
        // The C side consumed the handle; release so the dtor does not free it.
        auto* released = handle_.release();
        static_cast<void>(released);
    }

    /// Drop an uncommitted page handle now (idempotent). RAII also frees at
    /// scope exit via pdf_page_builder_free.
    void close() { handle_.reset(); }

  private:
    friend class DocumentBuilder;
    struct Deleter {
        void operator()(::FfiPageBuilder* h) const noexcept {
            if (h)
                pdf_page_builder_free(h);
        }
    };
    explicit PageBuilder(::FfiPageBuilder* h) : handle_(h) {}
    ::FfiPageBuilder* ptr() const {
        if (!handle_)
            throw Error(0, "PageBuilder is closed");
        return handle_.get();
    }
    /// Per-call error_code scratch.
    int32_t& c() {
        code_ = 0;
        return code_;
    }
    /// Raise on a non-zero status; otherwise return *this for fluent chaining.
    PageBuilder& op1(int32_t status, const char* op) {
        if (status != 0) {
            throw Error(code_, op);
        }
        return *this;
    }
    int32_t code_ = 0;
    std::unique_ptr<::FfiPageBuilder, Deleter> handle_;
};

/// The top-level PDF builder. Move-only; owns the native FfiDocumentBuilder
/// handle and frees it on destruction. Spawns PageBuilders, registers fonts, and
/// builds/saves the document to bytes or disk.
class DocumentBuilder {
  public:
    /// Create a new, empty document builder.
    static DocumentBuilder create() {
        int32_t code = 0;
        ::FfiDocumentBuilder* h = pdf_document_builder_create(&code);
        if (h == nullptr) {
            throw Error(code, "DocumentBuilder::create");
        }
        return DocumentBuilder(h);
    }

    // ── metadata ─────────────────────────────────────────────────────────
    DocumentBuilder& set_title(const std::string& title) {
        return op1(pdf_document_builder_set_title(ptr(), detail::c_str(title), &c()),
                   "set_title");
    }
    DocumentBuilder& set_author(const std::string& author) {
        return op1(pdf_document_builder_set_author(ptr(), detail::c_str(author), &c()),
                   "set_author");
    }
    DocumentBuilder& set_subject(const std::string& subject) {
        return op1(
            pdf_document_builder_set_subject(ptr(), detail::c_str(subject), &c()),
            "set_subject");
    }
    DocumentBuilder& set_keywords(const std::string& keywords) {
        return op1(
            pdf_document_builder_set_keywords(ptr(), detail::c_str(keywords), &c()),
            "set_keywords");
    }
    DocumentBuilder& set_creator(const std::string& creator) {
        return op1(
            pdf_document_builder_set_creator(ptr(), detail::c_str(creator), &c()),
            "set_creator");
    }
    DocumentBuilder& on_open(const std::string& script) {
        return op1(pdf_document_builder_on_open(ptr(), detail::c_str(script), &c()),
                   "on_open");
    }
    DocumentBuilder& tagged_pdf_ua1() {
        return op1(pdf_document_builder_tagged_pdf_ua1(ptr(), &c()), "tagged_pdf_ua1");
    }
    DocumentBuilder& language(const std::string& lang) {
        return op1(pdf_document_builder_language(ptr(), detail::c_str(lang), &c()),
                   "language");
    }
    /// Register a named destination: `name` goes to page `page_index`
    /// (0-based). A `PageBuilder::link_named` link must name a registered
    /// destination, or `build()` fails rather than write a dead link.
    DocumentBuilder& named_destination(const std::string& name,
                                       std::size_t page_index) {
        return op1(pdf_document_builder_named_destination(ptr(), detail::c_str(name),
                                                          page_index, &c()),
                   "named_destination");
    }
    DocumentBuilder& role_map(const std::string& custom, const std::string& standard) {
        return op1(pdf_document_builder_role_map(ptr(), detail::c_str(custom),
                                                 detail::c_str(standard), &c()),
                   "role_map");
    }

    /// Register a TTF/OTF font under `name`. On SUCCESS this **consumes** the
    /// EmbeddedFont (its native handle is released to the builder so it will not
    /// be freed twice). On error the font is left intact for retry/free.
    DocumentBuilder& register_embedded_font(const std::string& name,
                                            EmbeddedFont& font) {
        int32_t code = 0;
        int32_t status = pdf_document_builder_register_embedded_font(
            ptr(), detail::c_str(name), font.ptr(), &code);
        if (status != 0) {
            throw Error(code, "register_embedded_font");
        }
        // The builder took ownership; relinquish so EmbeddedFont's dtor is a no-op.
        (void)font.release();
        return *this;
    }

    // ── page factories ───────────────────────────────────────────────────
    /// Start an A4 page. Only one page may be open per builder at a time.
    PageBuilder a4_page() {
        int32_t code = 0;
        ::FfiPageBuilder* h = pdf_document_builder_a4_page(ptr(), &code);
        if (h == nullptr) {
            throw Error(code, "DocumentBuilder::a4_page");
        }
        return PageBuilder(h);
    }
    /// Start a US Letter page.
    PageBuilder letter_page() {
        int32_t code = 0;
        ::FfiPageBuilder* h = pdf_document_builder_letter_page(ptr(), &code);
        if (h == nullptr) {
            throw Error(code, "DocumentBuilder::letter_page");
        }
        return PageBuilder(h);
    }
    /// Start a page with custom dimensions in PDF points (72 pt = 1 inch).
    PageBuilder page(float width, float height) {
        int32_t code = 0;
        ::FfiPageBuilder* h = pdf_document_builder_page(ptr(), width, height, &code);
        if (h == nullptr) {
            throw Error(code, "DocumentBuilder::page");
        }
        return PageBuilder(h);
    }

    // ── output ───────────────────────────────────────────────────────────
    /// Build the PDF and return the bytes. Consumes the builder STATE (the
    /// wrapper handle stays alive and is freed by the dtor).
    std::vector<std::uint8_t> build() {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        std::uint8_t* p = pdf_document_builder_build(ptr(), &out_len, &code);
        return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                                  "DocumentBuilder::build");
    }
    /// Build and save the PDF to `path`.
    void save(const std::string& path) {
        int32_t code = 0;
        if (pdf_document_builder_save(ptr(), detail::c_str(path), &code) != 0) {
            throw Error(code, "DocumentBuilder::save");
        }
    }
    /// Build and save AES-256 encrypted to `path`.
    void save_encrypted(const std::string& path, const std::string& user_password,
                        const std::string& owner_password) {
        int32_t code = 0;
        if (pdf_document_builder_save_encrypted(
                ptr(), detail::c_str(path), detail::c_str(user_password),
                detail::c_str(owner_password), &code) != 0) {
            throw Error(code, "DocumentBuilder::save_encrypted");
        }
    }
    /// Build encrypted bytes (AES-256).
    std::vector<std::uint8_t> to_bytes_encrypted(const std::string& user_password,
                                                 const std::string& owner_password) {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        std::uint8_t* p = pdf_document_builder_to_bytes_encrypted(
            ptr(), detail::c_str(user_password), detail::c_str(owner_password),
            &out_len, &code);
        return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                                  "DocumentBuilder::to_bytes_encrypted");
    }

    /// Free the native handle now (idempotent). RAII also frees at scope exit.
    void close() { handle_.reset(); }

  private:
    struct Deleter {
        void operator()(::FfiDocumentBuilder* h) const noexcept {
            if (h)
                pdf_document_builder_free(h);
        }
    };
    explicit DocumentBuilder(::FfiDocumentBuilder* h) : handle_(h) {}
    ::FfiDocumentBuilder* ptr() const {
        if (!handle_)
            throw Error(0, "DocumentBuilder is closed");
        return handle_.get();
    }
    int32_t& c() {
        code_ = 0;
        return code_;
    }
    DocumentBuilder& op1(int32_t status, const char* op) {
        if (status != 0) {
            throw Error(code_, op);
        }
        return *this;
    }
    int32_t code_ = 0;
    std::unique_ptr<::FfiDocumentBuilder, Deleter> handle_;
};

// ── PHASE-6 digital signatures / PKI / timestamps / TSA / validation ─────────
//
// Mirrors the established pattern: owned opaque handles wrapped move-only and
// freed via their pdf_*_free on close()/dtor; string returns copied + freed
// with free_string (detail::take_string); owned byte buffers copied + freed
// with free_bytes (detail::take_bytes); a closed-handle guard on every ptr().
//
// NB: the C ABI for this phase keys failure off a NULL handle / NULL char* /
// negative or sentinel int return with *error_code set, exactly like earlier
// phases. The bool-returning accessors raise only when *error_code != 0.

/// PAdES B-LT revocation material for signBytesPades — three parallel sets of
/// DER blobs (certificates, CRLs, OCSP responses). Empty sets are fine.
struct RevocationMaterial {
    std::vector<std::vector<std::uint8_t>> certs;
    std::vector<std::vector<std::uint8_t>> crls;
    std::vector<std::vector<std::uint8_t>> ocsps;
};

namespace detail {

/// Build the (ptr-array, len-array) pair the C ABI expects for one set of byte
/// blobs. The returned vectors' storage backs the pointers, so both MUST stay
/// alive for the duration of the C call.
struct ByteArrayArray {
    std::vector<const std::uint8_t*> ptrs;
    std::vector<std::uintptr_t> lens;
    explicit ByteArrayArray(const std::vector<std::vector<std::uint8_t>>& blobs) {
        ptrs.reserve(blobs.size());
        lens.reserve(blobs.size());
        for (const auto& b : blobs) {
            ptrs.push_back(b.data());
            lens.push_back(static_cast<std::uintptr_t>(b.size()));
        }
    }
    const std::uint8_t* const* data() const { return ptrs.data(); }
    const std::uintptr_t* lengths() const { return lens.data(); }
    std::uintptr_t count() const { return static_cast<std::uintptr_t>(ptrs.size()); }
};

} // namespace detail

/// A loaded signing certificate / credential pair (opaque Certificate handle).
/// Move-only; frees via pdf_certificate_free on close()/dtor.
class Certificate {
  public:
    /// Load a PKCS#12 certificate (+ key) from DER/PFX bytes, optionally
    /// unlocking it with `password`.
    static Certificate load_from_bytes(const std::vector<std::uint8_t>& data,
                                       const std::string& password = "") {
        // The C interface takes a 32-bit length: a longer input is refused.
        if (data.size() > static_cast<std::size_t>(INT32_MAX)) {
            throw Error(1, "Certificate::load_from_bytes");
        }
        int32_t code = 0;
        void* h = pdf_certificate_load_from_bytes(
            data.data(), static_cast<int32_t>(data.size()),
            password.empty() ? nullptr : detail::c_str(password), &code);
        if (h == nullptr) {
            throw Error(code, "Certificate::load_from_bytes");
        }
        return Certificate(h);
    }

    /// Load signing credentials from PEM-encoded certificate + private key.
    static Certificate load_from_pem(const std::string& cert_pem,
                                     const std::string& key_pem) {
        int32_t code = 0;
        void* h = pdf_certificate_load_from_pem(detail::c_str(cert_pem),
                                                detail::c_str(key_pem), &code);
        if (h == nullptr) {
            throw Error(code, "Certificate::load_from_pem");
        }
        return Certificate(h);
    }

    /// Certificate subject (distinguished name).
    std::string subject() const {
        int32_t code = 0;
        return detail::take_string(pdf_certificate_get_subject(ptr(), &code), code,
                                   "Certificate::subject");
    }

    /// Certificate issuer (distinguished name).
    std::string issuer() const {
        int32_t code = 0;
        return detail::take_string(pdf_certificate_get_issuer(ptr(), &code), code,
                                   "Certificate::issuer");
    }

    /// Certificate serial number (decimal/hex string).
    std::string serial() const {
        int32_t code = 0;
        return detail::take_string(pdf_certificate_get_serial(ptr(), &code), code,
                                   "Certificate::serial");
    }

    /// Validity window as Unix epoch seconds (not_before, not_after).
    std::pair<std::int64_t, std::int64_t> validity() const {
        int32_t code = 0;
        std::int64_t not_before = 0, not_after = 0;
        pdf_certificate_get_validity(ptr(), &not_before, &not_after, &code);
        if (code != 0) {
            throw Error(code, "Certificate::validity");
        }
        return {not_before, not_after};
    }

    /// True if the certificate is currently within its validity window.
    bool is_valid() const {
        int32_t code = 0;
        int32_t r = pdf_certificate_is_valid(ptr(), &code);
        if (code != 0) {
            throw Error(code, "Certificate::is_valid");
        }
        return r == 1;
    }

    /// Free the native handle now (idempotent). RAII also frees at scope exit.
    void close() { handle_.reset(); }

    /// Borrow the raw native handle (non-owning) for the signing free functions.
    /// The Certificate retains ownership.
    const void* handle_get() const { return ptr(); }

  private:
    friend class SignatureInfo;
    struct Deleter {
        void operator()(void* h) const noexcept {
            if (h)
                pdf_certificate_free(h);
        }
    };
    explicit Certificate(void* h) : handle_(h) {}
    void* ptr() const {
        if (!handle_)
            throw Error(0, "Certificate is closed");
        return handle_.get();
    }
    std::unique_ptr<void, Deleter> handle_;
};

/// A parsed RFC 3161 timestamp token (opaque Timestamp handle). Move-only;
/// frees via pdf_timestamp_free on close()/dtor.
class Timestamp {
  public:
    /// Parse a DER-encoded TimeStampToken (or bare TSTInfo).
    static Timestamp parse(const std::vector<std::uint8_t>& bytes) {
        int32_t code = 0;
        void* h = pdf_timestamp_parse(bytes.data(),
                                      static_cast<std::uintptr_t>(bytes.size()), &code);
        if (h == nullptr) {
            throw Error(code, "Timestamp::parse");
        }
        return Timestamp(h);
    }

    /// The raw DER token bytes. The C ABI returns a borrowed const buffer that
    /// is owned by the handle, so we COPY it and do NOT free it.
    std::vector<std::uint8_t> token() const {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        const std::uint8_t* p = pdf_timestamp_get_token(ptr(), &out_len, &code);
        if (p == nullptr) {
            throw Error(code, "Timestamp::token");
        }
        return std::vector<std::uint8_t>(p, p + out_len);
    }

    /// The message imprint (hashed value). Borrowed const buffer → COPY, no free.
    std::vector<std::uint8_t> message_imprint() const {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        const std::uint8_t* p =
            pdf_timestamp_get_message_imprint(ptr(), &out_len, &code);
        if (p == nullptr) {
            throw Error(code, "Timestamp::message_imprint");
        }
        return std::vector<std::uint8_t>(p, p + out_len);
    }

    /// Timestamp time as Unix epoch seconds.
    std::int64_t time() const {
        int32_t code = 0;
        std::int64_t t = pdf_timestamp_get_time(ptr(), &code);
        if (code != 0) {
            throw Error(code, "Timestamp::time");
        }
        return t;
    }

    /// Timestamp serial number.
    std::string serial() const {
        int32_t code = 0;
        return detail::take_string(pdf_timestamp_get_serial(ptr(), &code), code,
                                   "Timestamp::serial");
    }

    /// Issuing TSA name.
    std::string tsa_name() const {
        int32_t code = 0;
        return detail::take_string(pdf_timestamp_get_tsa_name(ptr(), &code), code,
                                   "Timestamp::tsa_name");
    }

    /// TSA policy OID.
    std::string policy_oid() const {
        int32_t code = 0;
        return detail::take_string(pdf_timestamp_get_policy_oid(ptr(), &code), code,
                                   "Timestamp::policy_oid");
    }

    /// Hash algorithm code used for the message imprint.
    int hash_algorithm() const {
        int32_t code = 0;
        int32_t a = pdf_timestamp_get_hash_algorithm(ptr(), &code);
        if (a < 0) {
            throw Error(code, "Timestamp::hash_algorithm");
        }
        return a;
    }

    /// Verify the timestamp token: the TSA's signature and the token's
    /// messageDigest. Returns false when a check fails (a tampered token or the
    /// wrong key); throws when no verdict can be reached (a bare TSTInfo with no
    /// CMS wrapper, a token whose signed content is not a TSTInfo, or a signer
    /// algorithm the library cannot judge).
    bool verify() const {
        int32_t code = 0;
        bool ok = pdf_timestamp_verify(ptr(), &code);
        if (!ok && code != 0) {
            throw Error(code, "Timestamp::verify");
        }
        return ok;
    }

    /// Free the native handle now (idempotent). RAII also frees at scope exit.
    void close() { handle_.reset(); }

  private:
    friend class SignatureInfo;
    friend class TsaClient;
    struct Deleter {
        void operator()(void* h) const noexcept {
            if (h)
                pdf_timestamp_free(h);
        }
    };
    explicit Timestamp(void* h) : handle_(h) {}
    void* ptr() const {
        if (!handle_)
            throw Error(0, "Timestamp is closed");
        return handle_.get();
    }
    void* raw() const { return ptr(); }
    std::unique_ptr<void, Deleter> handle_;
};

/// A parsed PDF signature (FfiSignatureInfo handle). Move-only; frees via
/// pdf_signature_free on close()/dtor.
class SignatureInfo {
  public:
    /// Wrap an FfiSignatureInfo handle obtained from the C ABI (takes ownership).
    static SignatureInfo from_handle(FfiSignatureInfo* h) {
        if (h == nullptr) {
            throw Error(0, "SignatureInfo::from_handle");
        }
        return SignatureInfo(h);
    }

    /// Signer common name; `std::nullopt` when the signature has none.
    std::optional<std::string> signer_name() const {
        int32_t code = 0;
        return detail::take_optional_string(pdf_signature_get_signer_name(ptr(), &code),
                                            code, "SignatureInfo::signer_name");
    }

    /// Stated signing reason; `std::nullopt` when the signature has none.
    std::optional<std::string> signing_reason() const {
        int32_t code = 0;
        return detail::take_optional_string(
            pdf_signature_get_signing_reason(ptr(), &code), code,
            "SignatureInfo::signing_reason");
    }

    /// Stated signing location; `std::nullopt` when the signature has none.
    std::optional<std::string> signing_location() const {
        int32_t code = 0;
        return detail::take_optional_string(
            pdf_signature_get_signing_location(ptr(), &code), code,
            "SignatureInfo::signing_location");
    }

    /// Signing time as Unix epoch seconds.
    std::int64_t signing_time() const {
        int32_t code = 0;
        std::int64_t t = pdf_signature_get_signing_time(ptr(), &code);
        if (code != 0) {
            throw Error(code, "SignatureInfo::signing_time");
        }
        return t;
    }

    /// The signer's certificate.
    Certificate certificate() const {
        int32_t code = 0;
        void* h = pdf_signature_get_certificate(ptr(), &code);
        if (h == nullptr) {
            throw Error(code, "SignatureInfo::certificate");
        }
        return Certificate(h);
    }

    /// Classified PAdES level (B-B/B-T; B-LT needs the DSS).
    int pades_level() const {
        int32_t code = 0;
        int32_t lvl = pdf_signature_get_pades_level(ptr(), &code);
        if (lvl < 0) {
            throw Error(code, "SignatureInfo::pades_level");
        }
        return lvl;
    }

    /// True if the signature carries a timestamp.
    bool has_timestamp() const {
        int32_t code = 0;
        bool r = pdf_signature_has_timestamp(ptr(), &code);
        if (!r && code != 0) {
            throw Error(code, "SignatureInfo::has_timestamp");
        }
        return r;
    }

    /// The signature's timestamp.
    Timestamp timestamp() const {
        int32_t code = 0;
        void* h = pdf_signature_get_timestamp(ptr(), &code);
        if (h == nullptr) {
            throw Error(code, "SignatureInfo::timestamp");
        }
        return Timestamp(h);
    }

    /// Attach a timestamp to this signature. Returns true on success.
    bool add_timestamp(const Timestamp& ts) {
        int32_t code = 0;
        bool ok = pdf_signature_add_timestamp(ptr(), ts.raw(), &code);
        if (!ok && code != 0) {
            throw Error(code, "SignatureInfo::add_timestamp");
        }
        return ok;
    }

    /// Run the signer-attributes crypto check: 1 = valid, 0 = invalid. Throws
    /// Error when no verdict can be reached (a CMS blob that does not parse, an
    /// algorithm the library cannot judge, or a build without signatures).
    int verify() const {
        int32_t code = 0;
        int verdict = pdf_signature_verify(ptr(), &code);
        if (code != 0) {
            throw Error(code, "SignatureInfo::verify");
        }
        return verdict;
    }

    /// End-to-end detached verification against the full PDF bytes: 1 = valid,
    /// 2 = valid for the signed revision but the file was updated after it,
    /// 0 = invalid. Throws Error when no verdict can be reached, as verify() does.
    int verify_detached(const std::vector<std::uint8_t>& pdf_data) const {
        int32_t code = 0;
        int verdict = pdf_signature_verify_detached(
            ptr(), pdf_data.data(), static_cast<std::uintptr_t>(pdf_data.size()),
            &code);
        if (code != 0) {
            throw Error(code, "SignatureInfo::verify_detached");
        }
        return verdict;
    }

    /// Free the native handle now (idempotent). RAII also frees at scope exit.
    void close() { handle_.reset(); }

  private:
    struct Deleter {
        void operator()(FfiSignatureInfo* h) const noexcept {
            if (h)
                pdf_signature_free(h);
        }
    };
    explicit SignatureInfo(FfiSignatureInfo* h) : handle_(h) {}
    FfiSignatureInfo* ptr() const {
        if (!handle_)
            throw Error(0, "SignatureInfo is closed");
        return handle_.get();
    }
    std::unique_ptr<FfiSignatureInfo, Deleter> handle_;
};

/// An RFC 3161 TSA client (opaque handle). Move-only; frees via
/// pdf_tsa_client_free on close()/dtor.
class TsaClient {
  public:
    /// Create a TSA client for `url`. `username`/`password` may be empty for
    /// anonymous TSAs.
    static TsaClient create(const std::string& url, const std::string& username = "",
                            const std::string& password = "", int timeout = 30,
                            int hash_algo = 0, bool use_nonce = true,
                            bool cert_req = true) {
        int32_t code = 0;
        void* h = pdf_tsa_client_create(
            detail::c_str(url), username.empty() ? nullptr : detail::c_str(username),
            password.empty() ? nullptr : detail::c_str(password), timeout, hash_algo,
            use_nonce, cert_req, &code);
        if (h == nullptr) {
            throw Error(code, "TsaClient::create");
        }
        return TsaClient(h);
    }

    /// Request a timestamp over `data` (the TSA hashes it).
    Timestamp request_timestamp(const std::vector<std::uint8_t>& data) const {
        int32_t code = 0;
        void* h = pdf_tsa_request_timestamp(
            ptr(), data.data(), static_cast<std::uintptr_t>(data.size()), &code);
        if (h == nullptr) {
            throw Error(code, "TsaClient::request_timestamp");
        }
        return Timestamp(h);
    }

    /// Request a timestamp over a precomputed `hash` (with `hash_algo`).
    Timestamp request_timestamp_hash(const std::vector<std::uint8_t>& hash,
                                     int hash_algo) const {
        int32_t code = 0;
        void* h = pdf_tsa_request_timestamp_hash(
            ptr(), hash.data(), static_cast<std::uintptr_t>(hash.size()), hash_algo,
            &code);
        if (h == nullptr) {
            throw Error(code, "TsaClient::request_timestamp_hash");
        }
        return Timestamp(h);
    }

    /// Free the native handle now (idempotent). RAII also frees at scope exit.
    void close() { handle_.reset(); }

  private:
    struct Deleter {
        void operator()(void* h) const noexcept {
            if (h)
                pdf_tsa_client_free(h);
        }
    };
    explicit TsaClient(void* h) : handle_(h) {}
    void* ptr() const {
        if (!handle_)
            throw Error(0, "TsaClient is closed");
        return handle_.get();
    }
    std::unique_ptr<void, Deleter> handle_;
};

/// A Document Security Store (opaque DSS handle). Move-only; frees via
/// pdf_dss_free on close()/dtor.
class Dss {
  public:
    /// Wrap a DSS handle obtained from the C ABI (takes ownership).
    static Dss from_handle(void* h) {
        if (h == nullptr) {
            throw Error(0, "Dss::from_handle");
        }
        return Dss(h);
    }

    /// Number of certificates in the DSS.
    int cert_count() const {
        int32_t n = pdf_dss_cert_count(ptr());
        return n < 0 ? 0 : n;
    }
    /// Number of CRLs in the DSS.
    int crl_count() const {
        int32_t n = pdf_dss_crl_count(ptr());
        return n < 0 ? 0 : n;
    }
    /// Number of OCSP responses in the DSS.
    int ocsp_count() const {
        int32_t n = pdf_dss_ocsp_count(ptr());
        return n < 0 ? 0 : n;
    }
    /// Number of VRI (validation-related info) entries in the DSS.
    int vri_count() const {
        int32_t n = pdf_dss_vri_count(ptr());
        return n < 0 ? 0 : n;
    }

    /// DER bytes of the `index`-th certificate.
    std::vector<std::uint8_t> get_cert(int index) const {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        std::uint8_t* p = pdf_dss_get_cert(ptr(), index, &out_len, &code);
        return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                                  "Dss::get_cert");
    }
    /// DER bytes of the `index`-th CRL.
    std::vector<std::uint8_t> get_crl(int index) const {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        std::uint8_t* p = pdf_dss_get_crl(ptr(), index, &out_len, &code);
        return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                                  "Dss::get_crl");
    }
    /// DER bytes of the `index`-th OCSP response.
    std::vector<std::uint8_t> get_ocsp(int index) const {
        int32_t code = 0;
        std::uintptr_t out_len = 0;
        std::uint8_t* p = pdf_dss_get_ocsp(ptr(), index, &out_len, &code);
        return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                                  "Dss::get_ocsp");
    }

    /// Free the native handle now (idempotent). RAII also frees at scope exit.
    void close() { handle_.reset(); }

  private:
    struct Deleter {
        void operator()(void* h) const noexcept {
            if (h)
                pdf_dss_free(h);
        }
    };
    explicit Dss(void* h) : handle_(h) {}
    void* ptr() const {
        if (!handle_)
            throw Error(0, "Dss is closed");
        return handle_.get();
    }
    std::unique_ptr<void, Deleter> handle_;
};

/// PDF/A conformance result (FfiPdfAResults handle). Move-only; frees via
/// pdf_pdf_a_results_free on close()/dtor.
class PdfAResults {
  public:
    static PdfAResults from_handle(FfiPdfAResults* h) {
        if (h == nullptr) {
            throw Error(0, "PdfAResults::from_handle");
        }
        return PdfAResults(h);
    }
    /// True if the document is PDF/A compliant at the requested level.
    bool is_compliant() const {
        int32_t code = 0;
        bool r = pdf_pdf_a_is_compliant(ptr(), &code);
        if (!r && code != 0) {
            throw Error(code, "PdfAResults::is_compliant");
        }
        return r;
    }
    /// Conformance error messages.
    std::vector<std::string> errors() const {
        std::vector<std::string> out;
        int32_t n = pdf_pdf_a_error_count(ptr());
        for (int32_t i = 0; i < n; ++i) {
            int32_t code = 0;
            out.push_back(detail::take_string(pdf_pdf_a_get_error(ptr(), i, &code),
                                              code, "PdfAResults::errors"));
        }
        return out;
    }
    /// Number of conformance warnings.
    int warning_count() const {
        int32_t n = pdf_pdf_a_warning_count(ptr());
        return n < 0 ? 0 : n;
    }

    void close() { handle_.reset(); }

  private:
    struct Deleter {
        void operator()(FfiPdfAResults* h) const noexcept {
            if (h)
                pdf_pdf_a_results_free(h);
        }
    };
    explicit PdfAResults(FfiPdfAResults* h) : handle_(h) {}
    FfiPdfAResults* ptr() const {
        if (!handle_)
            throw Error(0, "PdfAResults is closed");
        return handle_.get();
    }
    std::unique_ptr<FfiPdfAResults, Deleter> handle_;
};

/// PDF/UA accessibility statistics returned by UaResults::stats().
struct UaStats {
    int structure;
    int images;
    int tables;
    int forms;
    int annotations;
    int pages;
};

/// PDF/UA accessibility result (FfiUaResults handle). Move-only; frees via
/// pdf_pdf_ua_results_free on close()/dtor.
class UaResults {
  public:
    static UaResults from_handle(FfiUaResults* h) {
        if (h == nullptr) {
            throw Error(0, "UaResults::from_handle");
        }
        return UaResults(h);
    }
    /// True if the document is accessible at the requested level.
    bool is_accessible() const {
        int32_t code = 0;
        bool r = pdf_pdf_ua_is_accessible(ptr(), &code);
        if (!r && code != 0) {
            throw Error(code, "UaResults::is_accessible");
        }
        return r;
    }
    /// Accessibility error messages.
    std::vector<std::string> errors() const {
        std::vector<std::string> out;
        int32_t n = pdf_pdf_ua_error_count(ptr());
        for (int32_t i = 0; i < n; ++i) {
            int32_t code = 0;
            out.push_back(detail::take_string(pdf_pdf_ua_get_error(ptr(), i, &code),
                                              code, "UaResults::errors"));
        }
        return out;
    }
    /// Accessibility warning messages.
    std::vector<std::string> warnings() const {
        std::vector<std::string> out;
        int32_t n = pdf_pdf_ua_warning_count(ptr());
        for (int32_t i = 0; i < n; ++i) {
            int32_t code = 0;
            out.push_back(detail::take_string(pdf_pdf_ua_get_warning(ptr(), i, &code),
                                              code, "UaResults::warnings"));
        }
        return out;
    }
    /// Accessibility element counts.
    UaStats stats() const {
        int32_t code = 0;
        int32_t s = 0, im = 0, t = 0, f = 0, a = 0, p = 0;
        if (!pdf_pdf_ua_get_stats(ptr(), &s, &im, &t, &f, &a, &p, &code)) {
            throw Error(code, "UaResults::stats");
        }
        return UaStats{s, im, t, f, a, p};
    }

    void close() { handle_.reset(); }

  private:
    struct Deleter {
        void operator()(FfiUaResults* h) const noexcept {
            if (h)
                pdf_pdf_ua_results_free(h);
        }
    };
    explicit UaResults(FfiUaResults* h) : handle_(h) {}
    FfiUaResults* ptr() const {
        if (!handle_)
            throw Error(0, "UaResults is closed");
        return handle_.get();
    }
    std::unique_ptr<FfiUaResults, Deleter> handle_;
};

/// PDF/X conformance result (FfiPdfXResults handle). Move-only; frees via
/// pdf_pdf_x_results_free on close()/dtor.
class PdfXResults {
  public:
    static PdfXResults from_handle(FfiPdfXResults* h) {
        if (h == nullptr) {
            throw Error(0, "PdfXResults::from_handle");
        }
        return PdfXResults(h);
    }
    /// True if the document is PDF/X compliant at the requested level.
    bool is_compliant() const {
        int32_t code = 0;
        bool r = pdf_pdf_x_is_compliant(ptr(), &code);
        if (!r && code != 0) {
            throw Error(code, "PdfXResults::is_compliant");
        }
        return r;
    }
    /// Conformance error messages.
    std::vector<std::string> errors() const {
        std::vector<std::string> out;
        int32_t n = pdf_pdf_x_error_count(ptr());
        for (int32_t i = 0; i < n; ++i) {
            int32_t code = 0;
            out.push_back(detail::take_string(pdf_pdf_x_get_error(ptr(), i, &code),
                                              code, "PdfXResults::errors"));
        }
        return out;
    }
    /// Conformance warnings.
    std::vector<std::string> warnings() const {
        std::vector<std::string> out;
        int32_t n = pdf_pdf_x_warning_count(ptr());
        for (int32_t i = 0; i < n; ++i) {
            int32_t code = 0;
            out.push_back(detail::take_string(pdf_pdf_x_get_warning(ptr(), i, &code),
                                              code, "PdfXResults::warnings"));
        }
        return out;
    }
    /// The rules the validator did not check: their absence from errors() is
    /// no pass.
    std::vector<std::string> unchecked_rules() const {
        std::vector<std::string> out;
        int32_t n = pdf_pdf_x_unchecked_rule_count(ptr());
        for (int32_t i = 0; i < n; ++i) {
            int32_t code = 0;
            out.push_back(
                detail::take_string(pdf_pdf_x_get_unchecked_rule(ptr(), i, &code), code,
                                    "PdfXResults::unchecked_rules"));
        }
        return out;
    }

    void close() { handle_.reset(); }

  private:
    struct Deleter {
        void operator()(FfiPdfXResults* h) const noexcept {
            if (h)
                pdf_pdf_x_results_free(h);
        }
    };
    explicit PdfXResults(FfiPdfXResults* h) : handle_(h) {}
    FfiPdfXResults* ptr() const {
        if (!handle_)
            throw Error(0, "PdfXResults is closed");
        return handle_.get();
    }
    std::unique_ptr<FfiPdfXResults, Deleter> handle_;
};

// ── Document-level PHASE-6 validation (out-of-line; need the result types) ───

inline PdfAResults Document::validate_pdf_a(int level) const {
    int32_t code = 0;
    FfiPdfAResults* h =
        pdf_validate_pdf_a_level(ptr(), static_cast<int32_t>(level), &code);
    if (h == nullptr) {
        throw Error(code, "Document::validate_pdf_a");
    }
    return PdfAResults::from_handle(h);
}

inline UaResults Document::validate_pdf_ua(int level) const {
    int32_t code = 0;
    FfiUaResults* h = pdf_validate_pdf_ua(ptr(), static_cast<int32_t>(level), &code);
    if (h == nullptr) {
        throw Error(code, "Document::validate_pdf_ua");
    }
    return UaResults::from_handle(h);
}

inline PdfXResults Document::validate_pdf_x(int level) const {
    int32_t code = 0;
    FfiPdfXResults* h =
        pdf_validate_pdf_x_level(ptr(), static_cast<int32_t>(level), &code);
    if (h == nullptr) {
        throw Error(code, "Document::validate_pdf_x");
    }
    return PdfXResults::from_handle(h);
}

inline std::optional<Dss> Document::get_dss() const {
    int32_t code = 0;
    void* h = pdf_document_get_dss(ptr(), &code);
    if (h == nullptr) {
        if (code != 0) {
            throw Error(code, "Document::get_dss");
        }
        return std::nullopt;
    }
    return Dss::from_handle(h);
}

inline int Document::sign(const Certificate& cert, const std::string& reason,
                          const std::string& location) {
    int32_t code = 0;
    int32_t r = pdf_document_sign(
        ptr(), cert.handle_get(), reason.empty() ? nullptr : detail::c_str(reason),
        location.empty() ? nullptr : detail::c_str(location), &code);
    if (code != 0) {
        throw Error(code, "Document::sign");
    }
    return r;
}

inline SignatureInfo Document::get_signature(int index) const {
    int32_t code = 0;
    void* h = pdf_document_get_signature(ptr(), index, &code);
    if (h == nullptr) {
        throw Error(code, "Document::get_signature");
    }
    return SignatureInfo::from_handle(static_cast<FfiSignatureInfo*>(h));
}

// ── Top-level PHASE-6 free functions ─────────────────────────────────────────

/// Set the global library log level (0=Off 1=Error 2=Warn 3=Info 4=Debug
/// 5=Trace).
inline void set_log_level(int level) {
    pdf_oxide_set_log_level(static_cast<int32_t>(level));
}

/// Get the current global library log level.
inline int get_log_level() { return static_cast<int>(pdf_oxide_get_log_level()); }

/// Sign raw PDF bytes with `cert`, returning the signed PDF.
inline std::vector<std::uint8_t> sign_bytes(const std::vector<std::uint8_t>& pdf_data,
                                            const Certificate& cert,
                                            const std::string& reason = "",
                                            const std::string& location = "") {
    int32_t code = 0;
    std::uintptr_t out_len = 0;
    std::uint8_t* p = pdf_sign_bytes(
        pdf_data.data(), static_cast<std::uintptr_t>(pdf_data.size()),
        cert.handle_get(), reason.empty() ? nullptr : detail::c_str(reason),
        location.empty() ? nullptr : detail::c_str(location), &out_len, &code);
    return detail::take_bytes(p, static_cast<std::size_t>(out_len), code, "sign_bytes");
}

/// Sign raw PDF bytes into the document's existing, empty signature field
/// named `field_name` (its fully qualified name: its ancestors' names and its
/// own, joined by periods), returning the signed PDF. The field's seed values
/// (/SV) are checked and its lock (/Lock) recorded. A field the document does
/// not have, one that is not a signature field or one already signed throws
/// `Error`; the signature never goes into a new field instead.
inline std::vector<std::uint8_t>
sign_bytes_into_field(const std::vector<std::uint8_t>& pdf_data,
                      const Certificate& cert, const std::string& field_name,
                      const std::string& reason = "",
                      const std::string& location = "") {
    int32_t code = 0;
    std::uintptr_t out_len = 0;
    std::uint8_t* p = pdf_sign_bytes_into_field(
        pdf_data.data(), static_cast<std::uintptr_t>(pdf_data.size()),
        cert.handle_get(), detail::c_str(field_name),
        reason.empty() ? nullptr : detail::c_str(reason),
        location.empty() ? nullptr : detail::c_str(location), &out_len, &code);
    return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                              "sign_bytes_into_field");
}

/// Sign raw PDF bytes at a PAdES baseline `level` (0=B-B 1=B-T 2=B-LT). `tsa_url`
/// is required for level >= 1; `revocation` carries B-LT material.
inline std::vector<std::uint8_t>
sign_bytes_pades(const std::vector<std::uint8_t>& pdf_data, const Certificate& cert,
                 int level, const std::string& tsa_url = "",
                 const std::string& reason = "", const std::string& location = "",
                 const RevocationMaterial& revocation = {}) {
    detail::ByteArrayArray certs(revocation.certs);
    detail::ByteArrayArray crls(revocation.crls);
    detail::ByteArrayArray ocsps(revocation.ocsps);
    int32_t code = 0;
    std::uintptr_t out_len = 0;
    std::uint8_t* p = pdf_sign_bytes_pades(
        pdf_data.data(), static_cast<std::uintptr_t>(pdf_data.size()),
        cert.handle_get(), static_cast<int32_t>(level),
        tsa_url.empty() ? nullptr : detail::c_str(tsa_url),
        reason.empty() ? nullptr : detail::c_str(reason),
        location.empty() ? nullptr : detail::c_str(location), certs.data(),
        certs.lengths(), certs.count(), crls.data(), crls.lengths(), crls.count(),
        ocsps.data(), ocsps.lengths(), ocsps.count(), &out_len, &code);
    return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                              "sign_bytes_pades");
}

/// Struct-options variant of sign_bytes_pades — builds the PadesSignOptionsC and
/// delegates. Functionally identical to sign_bytes_pades.
inline std::vector<std::uint8_t> sign_bytes_pades_opts(
    const std::vector<std::uint8_t>& pdf_data, const Certificate& cert, int level,
    const std::string& tsa_url = "", const std::string& reason = "",
    const std::string& location = "", const RevocationMaterial& revocation = {}) {
    detail::ByteArrayArray certs(revocation.certs);
    detail::ByteArrayArray crls(revocation.crls);
    detail::ByteArrayArray ocsps(revocation.ocsps);
    PadesSignOptionsC options{};
    options.certificate_handle = cert.handle_get();
    options.certs = certs.data();
    options.cert_lens = certs.lengths();
    options.n_certs = certs.count();
    options.crls = crls.data();
    options.crl_lens = crls.lengths();
    options.n_crls = crls.count();
    options.ocsps = ocsps.data();
    options.ocsp_lens = ocsps.lengths();
    options.n_ocsps = ocsps.count();
    options.tsa_url = tsa_url.empty() ? nullptr : detail::c_str(tsa_url);
    options.reason = reason.empty() ? nullptr : detail::c_str(reason);
    options.location = location.empty() ? nullptr : detail::c_str(location);
    options.level = static_cast<int32_t>(level);
    int32_t code = 0;
    std::uintptr_t out_len = 0;
    std::uint8_t* p = pdf_sign_bytes_pades_opts(
        pdf_data.data(), static_cast<std::uintptr_t>(pdf_data.size()), &options,
        &out_len, &code);
    return detail::take_bytes(p, static_cast<std::size_t>(out_len), code,
                              "sign_bytes_pades_opts");
}

// ── PHASE-7 barcodes / OCR / standalone renderer / merge / timestamp ─────────
//
// Same established pattern: owned opaque handles wrapped move-only and freed via
// their pdf_*_free on close()/dtor; string returns copied + freed with
// free_string (detail::take_string); owned byte buffers copied + freed with
// free_bytes (detail::take_bytes); a closed-handle guard on every ptr(). The C
// ABI keys failure off a NULL handle / NULL char* / negative-or-sentinel int
// return with *error_code set, exactly like earlier phases.

/// A generated 1-D barcode or 2-D QR code (opaque FfiBarcodeImage handle).
/// Move-only; frees via pdf_barcode_free on close()/dtor.
class Barcode {
  public:
    /// Generate a QR code from `data`. `error_correction` selects the EC level
    /// (0=L 1=M 2=Q 3=H); `size_px` is the requested raster size in pixels.
    static Barcode generate_qr_code(const std::string& data, int error_correction = 1,
                                    int size_px = 256) {
        int32_t code = 0;
        FfiBarcodeImage* h =
            pdf_generate_qr_code(detail::c_str(data), error_correction, size_px, &code);
        if (h == nullptr) {
            throw Error(code, "Barcode::generate_qr_code");
        }
        return Barcode(h);
    }

    /// Generate a barcode from `data`. `format` selects the symbology; `size_px`
    /// is the requested raster size in pixels.
    static Barcode generate_barcode(const std::string& data, int format,
                                    int size_px = 256) {
        int32_t code = 0;
        FfiBarcodeImage* h =
            pdf_generate_barcode(detail::c_str(data), format, size_px, &code);
        if (h == nullptr) {
            throw Error(code, "Barcode::generate_barcode");
        }
        return Barcode(h);
    }

    /// The encoded data string carried by the barcode.
    std::string get_data() const {
        int32_t code = 0;
        return detail::take_string(pdf_barcode_get_data(ptr(), &code), code,
                                   "Barcode::get_data");
    }

    /// The barcode format/symbology code.
    int get_format() const {
        int32_t code = 0;
        int32_t f = pdf_barcode_get_format(ptr(), &code);
        if (f < 0 || code != 0) {
            throw Error(code, "Barcode::get_format");
        }
        return f;
    }

    /// Decode confidence (0..1; meaningful only for decoded barcodes).
    float get_confidence() const {
        int32_t code = 0;
        float c = pdf_barcode_get_confidence(ptr(), &code);
        if (code != 0) {
            throw Error(code, "Barcode::get_confidence");
        }
        return c;
    }

    /// Render the barcode to PNG bytes at `size_px`.
    std::vector<std::uint8_t> get_image_png(int size_px = 256) const {
        int32_t code = 0;
        int32_t out_len = 0;
        std::uint8_t* p = pdf_barcode_get_image_png(ptr(), size_px, &out_len, &code);
        return detail::take_bytes(p,
                                  static_cast<std::size_t>(out_len < 0 ? 0 : out_len),
                                  code, "Barcode::get_image_png");
    }

    /// Render the barcode to an SVG string at `size_px`.
    std::string get_svg(int size_px = 256) const {
        int32_t code = 0;
        return detail::take_string(pdf_barcode_get_svg(ptr(), size_px, &code), code,
                                   "Barcode::get_svg");
    }

    /// Free the native handle now (idempotent). RAII also frees at scope exit.
    void close() { handle_.reset(); }

  private:
    friend class DocumentEditor;
    struct Deleter {
        void operator()(FfiBarcodeImage* h) const noexcept {
            if (h)
                pdf_barcode_free(h);
        }
    };
    explicit Barcode(FfiBarcodeImage* h) : handle_(h) {}
    FfiBarcodeImage* ptr() const {
        if (!handle_)
            throw Error(0, "Barcode is closed");
        return handle_.get();
    }
    /// Borrow the raw native handle (non-owning) for add_barcode_to_page.
    const FfiBarcodeImage* raw() const { return ptr(); }
    std::unique_ptr<FfiBarcodeImage, Deleter> handle_;
};

/// An OCR engine loaded from detection/recognition models + a dictionary
/// (opaque handle). Move-only; frees via pdf_ocr_engine_free on close()/dtor.
class OcrEngine {
  public:
    /// Create an OCR engine from model/dictionary file paths.
    static OcrEngine create(const std::string& det_model_path,
                            const std::string& rec_model_path,
                            const std::string& dict_path) {
        int32_t code = 0;
        void* h = pdf_ocr_engine_create(detail::c_str(det_model_path),
                                        detail::c_str(rec_model_path),
                                        detail::c_str(dict_path), &code);
        if (h == nullptr) {
            throw Error(code, "OcrEngine::create");
        }
        return OcrEngine(h);
    }

    /// Free the native handle now (idempotent). RAII also frees at scope exit.
    void close() { handle_.reset(); }

    /// Borrow the raw native handle (non-owning) for Document::ocr_extract_text.
    const void* handle_get() const { return ptr(); }

  private:
    struct Deleter {
        void operator()(void* h) const noexcept {
            if (h)
                pdf_ocr_engine_free(h);
        }
    };
    explicit OcrEngine(void* h) : handle_(h) {}
    void* ptr() const {
        if (!handle_)
            throw Error(0, "OcrEngine is closed");
        return handle_.get();
    }
    std::unique_ptr<void, Deleter> handle_;
};

/// A standalone reusable renderer configuration (opaque handle). Move-only;
/// frees via pdf_renderer_free on close()/dtor.
class Renderer {
  public:
    /// Create a renderer with a `dpi`, output `format` (0=PNG 1=JPEG), JPEG
    /// `quality` (0..100), and anti-aliasing toggle.
    static Renderer create(int dpi, int format, int quality, bool anti_alias) {
        int32_t code = 0;
        void* h = pdf_create_renderer(dpi, format, quality, anti_alias, &code);
        if (h == nullptr) {
            throw Error(code, "Renderer::create");
        }
        return Renderer(h);
    }

    /// Free the native handle now (idempotent). RAII also frees at scope exit.
    void close() { handle_.reset(); }

  private:
    struct Deleter {
        void operator()(void* h) const noexcept {
            if (h)
                pdf_renderer_free(h);
        }
    };
    explicit Renderer(void* h) : handle_(h) {}
    void* ptr() const {
        if (!handle_)
            throw Error(0, "Renderer is closed");
        return handle_.get();
    }
    std::unique_ptr<void, Deleter> handle_;
};

// ── PHASE-7 out-of-line definitions (need the classes above) ─────────────────

inline std::string Document::ocr_extract_text(int page_index,
                                              const OcrEngine* engine) const {
    int32_t code = 0;
    const void* eng = engine != nullptr ? engine->handle_get() : nullptr;
    return detail::take_string(pdf_ocr_extract_text(ptr(), page_index, eng, &code),
                               code, "Document::ocr_extract_text");
}

inline void DocumentEditor::add_barcode_to_page(int page_index, const Barcode& barcode,
                                                float x, float y, float width,
                                                float height) {
    int32_t code = 0;
    if (pdf_add_barcode_to_page(ptr(), page_index, barcode.raw(), x, y, width, height,
                                &code) != 0) {
        throw Error(code, "DocumentEditor::add_barcode_to_page");
    }
}

// ── PHASE-7 top-level free functions ─────────────────────────────────────────

/// Merge multiple PDFs (by filesystem path, in order) into one, returning the
/// merged PDF bytes.
inline std::vector<std::uint8_t> merge(const std::vector<std::string>& paths) {
    std::vector<const char*> path_ptrs;
    path_ptrs.reserve(paths.size());
    for (const auto& p : paths) {
        path_ptrs.push_back(detail::c_str(p));
    }
    int32_t code = 0;
    int32_t data_len = 0;
    std::uint8_t* p =
        pdf_merge(path_ptrs.empty() ? nullptr : path_ptrs.data(),
                  static_cast<int32_t>(path_ptrs.size()), &data_len, &code);
    return detail::take_bytes(p, static_cast<std::size_t>(data_len < 0 ? 0 : data_len),
                              code, "merge");
}

/// Add a document timestamp (RFC 3161) over the signature at `sig_index` using
/// the TSA at `tsa_url`, returning the timestamped PDF bytes.
inline std::vector<std::uint8_t>
add_timestamp(const std::vector<std::uint8_t>& pdf_data, int sig_index,
              const std::string& tsa_url) {
    std::uint8_t* out_data = nullptr;
    std::uintptr_t out_len = 0;
    int32_t code = 0;
    bool ok = pdf_add_timestamp(pdf_data.data(),
                                static_cast<std::uintptr_t>(pdf_data.size()), sig_index,
                                detail::c_str(tsa_url), &out_data, &out_len, &code);
    if (!ok) {
        throw Error(code, "add_timestamp");
    }
    return detail::take_bytes(out_data, static_cast<std::size_t>(out_len), code,
                              "add_timestamp");
}

// ── PHASE-8 top-level: crypto / FIPS provider ────────────────────────────────

/// The name of the active crypto provider.
inline std::string crypto_active_provider() {
    return detail::take_string(pdf_oxide_crypto_active_provider(), 0,
                               "crypto_active_provider");
}
/// The crypto bill-of-materials (CBOM) as JSON.
inline std::string crypto_cbom() {
    return detail::take_string(pdf_oxide_crypto_cbom(), 0, "crypto_cbom");
}
/// 1 if a FIPS-validated provider is available, 0 otherwise.
inline int crypto_fips_available() { return pdf_oxide_crypto_fips_available(); }
/// The crypto algorithm inventory as JSON.
inline std::string crypto_inventory() {
    return detail::take_string(pdf_oxide_crypto_inventory(), 0, "crypto_inventory");
}
/// The active crypto policy as a string.
inline std::string crypto_policy() {
    return detail::take_string(pdf_oxide_crypto_policy(), 0, "crypto_policy");
}
/// Set the crypto policy from `spec`. Returns the C status code.
inline int crypto_set_policy(const std::string& spec) {
    return pdf_oxide_crypto_set_policy(detail::c_str(spec));
}
/// Switch to the FIPS crypto provider. Returns the C status code.
inline int crypto_use_fips() { return pdf_oxide_crypto_use_fips(); }

// ── PHASE-8 top-level: models / prefetch ─────────────────────────────────────

/// The bundled/available model manifest as JSON.
inline std::string model_manifest() {
    return detail::take_string(pdf_oxide_model_manifest(), 0, "model_manifest");
}
/// 1 if model prefetch is available (network/feature enabled), 0 otherwise.
inline int prefetch_available() { return pdf_oxide_prefetch_available(); }
/// Prefetch OCR/layout models for the comma-separated `languages_csv`. Returns a
/// JSON status. May legitimately error without network/models.
inline std::string prefetch_models(const std::string& languages_csv) {
    int32_t code = 0;
    return detail::take_string(
        pdf_oxide_prefetch_models(detail::c_str(languages_csv), &code), code,
        "prefetch_models");
}

// ── PHASE-8 top-level: global config knobs ───────────────────────────────────

/// Set the global max content-stream ops limit; returns the previous value.
inline std::int64_t set_max_ops_per_stream(std::int64_t limit) {
    return pdf_oxide_set_max_ops_per_stream(limit);
}
/// Toggle preservation of unmapped glyphs (1=on 0=off); returns the C status.
inline int set_preserve_unmapped_glyphs(int preserve) {
    return pdf_oxide_set_preserve_unmapped_glyphs(preserve);
}

} // namespace pdf_oxide

#endif // PDF_OXIDE_HPP
