#include <napi.h>
#include <string>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

// Forward declaration needed by DocumentWrapper destructor (full declaration
// appears in the extern "C" block below).
extern "C" void pdf_document_free(void*);

// ── Thread-safety wrapper ────────────────────────────────────────────────────
// Each PdfDocument handle is wrapped in DocumentWrapper so that concurrent
// worker_threads calls are serialised at the native layer. This wrapper is
// deliberately stricter than the Go, Java and C# bindings, which let reads
// share the document and take an exclusive lock only to close or mutate.
struct DocumentWrapper {
    void* ptr;
    std::mutex mu;        // exclusive — not movable, always heap-allocated
    bool closed = false;

    explicit DocumentWrapper(void* p) : ptr(p) {}
    ~DocumentWrapper() {
        // Guard against double-free when CloseDocument was called explicitly.
        if (ptr) { pdf_document_free(ptr); ptr = nullptr; }
    }
};

// Acquire the mutex and expose `docPtr` (void*) for the duration of the
// enclosing function. info[0] must be a Napi::External<DocumentWrapper>.
#define LOCK_DOC(info, docPtr)                                                \
    auto* _dw = info[0].As<Napi::External<DocumentWrapper>>().Data();        \
    std::lock_guard<std::mutex> _dw_guard(_dw->mu);                          \
    if (_dw->closed || !_dw->ptr)                                            \
        throw Napi::Error::New(env, "Document is closed");                   \
    void* docPtr = _dw->ptr;
// ────────────────────────────────────────────────────────────────────────────

// ============================================================
// External FFI declarations from Rust
// ============================================================

extern "C" {
  // Error codes enum
  // The C ABI's error codes, `ERR_*` in src/ffi.rs. This table was once a
  // hand-written guess shifted against them (5 read "permission denied",
  // 6 "unsupported", 8 was missing).
  enum PdfErrorCode {
    PDF_ERROR_SUCCESS = 0,
    PDF_ERROR_INVALID_ARG = 1,
    PDF_ERROR_IO_ERROR = 2,
    PDF_ERROR_PARSE_ERROR = 3,
    PDF_ERROR_EXTRACTION = 4,
    PDF_ERROR_INTERNAL = 5,
    PDF_ERROR_INVALID_PAGE = 6,
    PDF_ERROR_SEARCH = 7,
    PDF_ERROR_UNSUPPORTED = 8
  };

  // Image format enum
  enum ImageFormat {
    IMAGE_FORMAT_PNG = 0,
    IMAGE_FORMAT_JPEG = 1,
    IMAGE_FORMAT_WEBP = 2
  };

  // PDF/A levels
  enum PdfALevel {
    PDF_A_LEVEL_1B = 0,
    PDF_A_LEVEL_1A = 1,
    PDF_A_LEVEL_2B = 2,
    PDF_A_LEVEL_2A = 3,
    PDF_A_LEVEL_2U = 4,
    PDF_A_LEVEL_3B = 5,
    PDF_A_LEVEL_3A = 6,
    PDF_A_LEVEL_3U = 7
  };

  // PDF/X levels
  enum PdfXLevel {
    PDF_X_LEVEL_1A_2001 = 0,
    PDF_X_LEVEL_1A_2003 = 1,
    PDF_X_LEVEL_3_2003 = 2,
    PDF_X_LEVEL_4 = 3,
    PDF_X_LEVEL_5 = 4,
    PDF_X_LEVEL_6 = 5
  };

  // PDF/UA levels
  enum PdfUaLevel {
    PDF_UA_LEVEL_1 = 1,
    PDF_UA_LEVEL_2 = 2
  };

  // Barcode formats
  enum BarcodeFormat {
    BARCODE_FORMAT_QR_CODE = 0,
    BARCODE_FORMAT_EAN13 = 1,
    BARCODE_FORMAT_EAN8 = 2,
    BARCODE_FORMAT_UPC_A = 3,
    BARCODE_FORMAT_UPC_E = 4,
    BARCODE_FORMAT_CODE128 = 5,
    BARCODE_FORMAT_CODE39 = 6,
    BARCODE_FORMAT_CODABAR = 7,
    BARCODE_FORMAT_ITF = 8
  };

  // QR error correction levels
  enum QrErrorCorrectionLevel {
    QR_ERROR_CORRECTION_L = 0,
    QR_ERROR_CORRECTION_M = 1,
    QR_ERROR_CORRECTION_Q = 2,
    QR_ERROR_CORRECTION_H = 3
  };


  // (No C-side structs needed — the real Rust FFI uses opaque handles)

  // Logging
  extern void pdf_oxide_set_log_level(int level);
  extern int pdf_oxide_get_log_level();

  // OCR model provisioning
  extern char* pdf_oxide_prefetch_models(const char* languages_csv, int* error_code);
  extern char* pdf_oxide_model_manifest();
  extern int pdf_oxide_prefetch_available();

  // Crypto provider
  extern char* pdf_oxide_crypto_active_provider();
  extern int pdf_oxide_crypto_fips_available();
  extern int pdf_oxide_crypto_use_fips();
  extern int pdf_oxide_crypto_set_policy(const char* spec);
  extern char* pdf_oxide_crypto_policy();
  extern char* pdf_oxide_crypto_inventory();
  extern char* pdf_oxide_crypto_cbom();

  // Document Operations
  extern void* pdf_document_open(const char* path, int* error_code);
  extern void* pdf_document_open_from_bytes(const uint8_t* data, size_t len, int* error_code);
  extern void* pdf_document_open_with_password(const char* path, const char* password, int* error_code);
  extern void pdf_document_free(void* handle);
  extern int32_t pdf_document_get_page_count(void* handle, int* error_code);
  extern void pdf_document_get_version(const void* handle, uint8_t* major, uint8_t* minor);
  extern bool pdf_document_has_structure_tree(void* handle);
  extern char* pdf_document_extract_text(void* handle, int32_t page_index, int* error_code);
  extern char* pdf_document_extract_text_with_options(void* handle, int32_t page_index, const char* options_json, int* error_code);
  extern char* pdf_document_extract_structured_to_json(void* handle, int32_t page_index, int* error_code);
  extern char* pdf_document_get_layers_json(void* handle, int* error_code);
  extern char* pdf_document_get_page_inks_json(void* handle, int32_t page_index, int* error_code);
  extern char* pdf_document_classify_page(void* handle, int32_t page_index, int* error_code);
  extern char* pdf_document_classify_document(void* handle, int* error_code);
  extern char* pdf_document_structured_warnings(void* handle, int* error_code);
  extern char* pdf_document_take_structured_warnings(void* handle, int* error_code);
  extern char* pdf_document_extract_text_auto(void* handle, int32_t page_index, int* error_code);
  extern char* pdf_document_extract_page_auto(void* handle, int32_t page_index, const char* options_json, int* error_code);
  extern char* pdf_document_to_markdown(void* handle, int32_t page_index, int* error_code);
  extern char* pdf_document_to_html(void* handle, int32_t page_index, int* error_code);
  extern char* pdf_document_to_plain_text(void* handle, int32_t page_index, int* error_code);
  extern char* pdf_document_to_markdown_all(void* handle, int* error_code);
  extern void* pdf_document_search_page(void* handle, int32_t page_index, const char* text, bool case_sensitive, int* error_code);
  extern void* pdf_document_search_all(void* handle, const char* text, bool case_sensitive, int* error_code);
  extern int32_t pdf_document_prepare_search(void* handle, int* error_code);
  extern int32_t pdf_document_clear_search_index(void* handle, int* error_code);
  extern void* pdf_document_get_embedded_fonts(void* handle, int32_t page_index, int* error_code);
  extern void* pdf_document_get_embedded_images(void* handle, int32_t page_index, int* error_code);
  extern void* pdf_document_get_page_annotations(void* handle, int32_t page_index, int* error_code);

  // Rendering Operations (real Rust FFI signatures)
  extern void* pdf_render_page(void* document, int32_t page_index, int32_t format, int* error_code);
  extern void* pdf_render_page_thumbnail(void* document, int32_t page_index, int32_t size, int32_t format, int* error_code);
  // Full RenderOptions surface (dpi, bg, annotations, jpeg quality) and the
  // optional-content groups to leave out, by /Name.
  extern void* pdf_render_page_with_options_ex(
    void* document, int32_t page_index,
    int32_t dpi, int32_t format,
    float bg_r, float bg_g, float bg_b, float bg_a,
    int32_t transparent_background, int32_t render_annotations, int32_t jpeg_quality,
    const char* const* excluded_layers, size_t excluded_layers_count,
    int* error_code);
  extern int pdf_get_rendered_image_width(const void* image, int* error_code);
  extern int pdf_get_rendered_image_height(const void* image, int* error_code);
  extern void pdf_rendered_image_free(void* image);
  // Raw RGBA pixel buffer — returns premultiplied RGBA8888, no encode overhead.
  extern void* pdf_render_page_raw(void* document, int32_t page_index, int32_t dpi,
    int32_t* out_width, int32_t* out_height, int* error_code);

  // OCR Operations (real Rust FFI signatures)
  extern void* pdf_ocr_engine_create(const char* det_model_path, const char* rec_model_path, const char* dict_path, int* error_code);
  extern void pdf_ocr_engine_free(void* engine);
  extern bool pdf_ocr_page_needs_ocr(void* document, int32_t page_index, int* error_code);
  extern char* pdf_ocr_extract_text(void* document, int32_t page_index, const void* engine, int* error_code);

  // Compliance Operations (real Rust FFI signatures)
  extern void* pdf_validate_pdf_a_level(const void* document, int32_t level, int* error_code);
  extern bool pdf_pdf_a_is_compliant(const void* results, int* error_code);
  extern int pdf_pdf_a_error_count(const void* results);
  extern int pdf_pdf_a_warning_count(const void* results);
  extern char* pdf_pdf_a_get_error(const void* results, int32_t index, int* error_code);
  extern void pdf_pdf_a_results_free(void* results);
  extern bool pdf_pdf_x_is_compliant(const void* results, int* error_code);
  extern void pdf_pdf_x_results_free(void* results);
  extern void* pdf_validate_pdf_ua(const void* document, PdfUaLevel level, int* error_code);
  extern bool pdf_pdf_ua_is_accessible(const void* results, int* error_code);
  extern void pdf_pdf_ua_results_free(void* results);
  extern bool pdf_convert_to_pdf_a(void* document, int32_t level, int* error_code);
  extern uint8_t* pdf_document_get_source_bytes(void* document, size_t* out_len, int* error_code);
  extern void free_bytes(uint8_t* ptr);

  // Signature Operations
  extern int pdf_document_get_signature_count(const void* document, int* error_code);
  extern void* pdf_document_get_signature(const void* document, int index, int* error_code);
  extern void pdf_signature_free(void* signature);
  extern char* pdf_signature_get_signer_name(const void* signature, int* error_code);
  extern int64_t pdf_signature_get_signing_time(const void* signature, int* error_code);
  extern char* pdf_signature_get_signing_reason(const void* signature, int* error_code);
  extern char* pdf_signature_get_signing_location(const void* signature, int* error_code);
  extern int pdf_signature_verify(const void* signature, int* error_code);
  extern int pdf_signature_verify_detached(const void* signature, const unsigned char* pdf_data, size_t pdf_len, int* error_code);
  extern int pdf_document_verify_all_signatures(const void* document, int* error_code);
  extern void* pdf_signature_get_certificate(const void* signature, int* error_code);
  extern void pdf_certificate_free(void* cert);
  extern char* pdf_certificate_get_subject(const void* cert, int* error_code);
  extern char* pdf_certificate_get_issuer(const void* cert, int* error_code);
  extern char* pdf_certificate_get_serial(const void* cert, int* error_code);
  extern int pdf_certificate_is_valid(const void* cert, int* error_code);

  // Detailed Annotation Accessors
  extern char* pdf_oxide_annotation_get_subtype(const void* annotations, int32_t index, int* error_code);
  extern char* pdf_oxide_annotation_get_author(const void* annotations, int32_t index, int* error_code);
  extern int64_t pdf_oxide_annotation_get_creation_date(const void* annotations, int32_t index, int* error_code);
  extern int64_t pdf_oxide_annotation_get_modification_date(const void* annotations, int32_t index, int* error_code);
  extern float pdf_oxide_annotation_get_border_width(const void* annotations, int32_t index, int* error_code);
  extern uint32_t pdf_oxide_annotation_get_color(const void* annotations, int32_t index, int* error_code);
  extern bool pdf_oxide_annotation_is_hidden(const void* annotations, int32_t index, int* error_code);
  extern bool pdf_oxide_annotation_is_printable(const void* annotations, int32_t index, int* error_code);
  extern bool pdf_oxide_annotation_is_read_only(const void* annotations, int32_t index, int* error_code);
  extern bool pdf_oxide_annotation_is_marked_deleted(const void* annotations, int32_t index, int* error_code);

  // Rendering variants
  extern int pdf_estimate_render_time(const void* doc, int page_index, int* error_code);
  extern void* pdf_render_page_zoom(void* doc, int page_index, float zoom, int format, int* error_code);
  extern void* pdf_render_page_fit(void* doc, int page_index, int w, int h, int format, int* error_code);
  extern int pdf_save_rendered_image(const void* image, const char* path, int* error_code);

  // Barcode Operations
  extern void* pdf_generate_qr_code(const char* data, int error_correction, int size_px, int* error_code);
  extern void* pdf_generate_barcode(const char* data, int format, int size_px, int* error_code);
  extern uint8_t* pdf_barcode_get_image_png(const void* barcode, int size_px, int32_t* out_len, int* error_code);
  extern char* pdf_barcode_get_svg(const void* barcode, int size_px, int* error_code);
  extern void pdf_barcode_free(void* barcode);
  extern int32_t pdf_add_barcode_to_page(void* document, int page_num, const void* barcode, float x, float y, float width, float height, int* error_code);

  // XFA Operations (only the real ones that exist in Rust FFI)
  extern bool pdf_document_has_xfa(const void* document);


  // Document Editor Operations
  extern void* document_editor_open(const char* path, int* error_code);
  extern void document_editor_free(void* handle);
  extern bool document_editor_is_modified(const void* handle);
  extern int32_t document_editor_get_page_count(void* handle, int* error_code);
  extern int document_editor_save(void* handle, const char* path, int* error_code);
  extern char* document_editor_get_source_path(const void* handle, int* error_code);
  extern int document_editor_set_title(void* handle, const char* value, int* error_code);
  extern int document_editor_set_author(void* handle, const char* value, int* error_code);
  extern int document_editor_set_subject(void* handle, const char* value, int* error_code);
  extern int document_editor_set_producer(void* handle, const char* value, int* error_code);
  extern int document_editor_delete_page(void* handle, int32_t page_index, int* error_code);
  extern int document_editor_move_page(void* handle, int32_t from, int32_t to, int* error_code);
  extern int document_editor_set_page_rotation(void* handle, int32_t page, int32_t degrees, int* error_code);
  extern int32_t document_editor_allow_invalidating_signatures(void* handle, bool allow, int* error_code);
  extern int32_t document_editor_allow_changes_certification_forbids(void* handle, bool allow, int* error_code);
  extern int32_t document_editor_get_page_rotation(void* handle, int32_t page, int* error_code);
  extern int document_editor_erase_region(void* handle, int32_t page, float x, float y, float w, float h, int* error_code);
  extern int document_editor_flatten_annotations(void* handle, int32_t page, int* error_code);
  extern int document_editor_flatten_all_annotations(void* handle, int* error_code);
  extern int document_editor_crop_margins(void* handle, float left, float right, float top, float bottom, int* error_code);
  extern int document_editor_merge_from(void* handle, const char* source_path, int* error_code);
  extern int document_editor_flatten_forms(void* handle, int* error_code);
  extern int document_editor_flatten_forms_on_page(void* handle, int32_t page, int* error_code);
  extern int32_t document_editor_flatten_warnings_count(const void* handle);
  extern char* document_editor_flatten_warning(const void* handle, int32_t index, int* error_code);
  // Missing document editor functions
  extern char* document_editor_get_creation_date(const void* handle, int* error_code);
  extern char* document_editor_get_producer(const void* handle, int* error_code);
  extern void document_editor_get_version(const void* handle, uint8_t* major, uint8_t* minor);
  extern int document_editor_save_encrypted(void* handle, const char* path, const char* user_password, const char* owner_password, int* error_code);
  extern int document_editor_set_creation_date(void* handle, const char* date_str, int* error_code);
  extern int document_editor_set_form_field_value(void* handle, const char* name, const char* value, int* error_code);
  // New functions (v0.3.39)
  extern void* document_editor_open_from_bytes(const uint8_t* data, size_t len, int* error_code);
  extern uint8_t* document_editor_save_to_bytes(void* handle, size_t* out_len, int* error_code);
  extern uint8_t* document_editor_save_to_bytes_with_options(void* handle, bool compress, bool garbage_collect, bool linearize, size_t* out_len, int* error_code);
  extern char* document_editor_get_keywords(const void* handle, int* error_code);
  extern int   document_editor_set_keywords(void* handle, const char* keywords, int* error_code);
  extern int   document_editor_merge_from_bytes(void* handle, const uint8_t* data, size_t len, int* error_code);
  extern int   document_editor_embed_file(void* handle, const char* name, const uint8_t* data, size_t len, int* error_code);
  extern int   document_editor_apply_page_redactions(void* handle, size_t page, int* error_code);
  extern int   document_editor_apply_all_redactions(void* handle, int* error_code);
  extern int   pdf_redaction_add(void* handle, size_t page, double x1, double y1, double x2, double y2, double r, double g, double b, int* error_code);
  extern int   pdf_redaction_count(void* handle, size_t page, int* error_code);
  extern int   pdf_redaction_apply(void* handle, bool scrub_metadata, double r, double g, double b, int* error_code);
  extern int   pdf_redaction_scrub_metadata(void* handle, int* error_code);
  extern int   document_editor_rotate_all_pages(void* handle, int32_t degrees, int* error_code);
  extern int   document_editor_rotate_page_by(void* handle, size_t page, int32_t degrees, int* error_code);
  extern int   document_editor_get_page_media_box(void* handle, size_t page, double* x, double* y, double* w, double* h, int* error_code);
  extern int   document_editor_set_page_media_box(void* handle, size_t page, double x, double y, double w, double h, int* error_code);
  extern int   document_editor_get_page_crop_box(void* handle, size_t page, double* x, double* y, double* w, double* h, int* error_code);
  extern int   document_editor_set_page_crop_box(void* handle, size_t page, double x, double y, double w, double h, int* error_code);
  extern int   document_editor_erase_regions(void* handle, size_t page, const double* rects, size_t rects_count, int* error_code);
  extern int   document_editor_clear_erase_regions(void* handle, size_t page, int* error_code);
  extern int32_t document_editor_is_page_marked_for_flatten(const void* handle, size_t page);
  extern int   document_editor_unmark_page_for_flatten(void* handle, size_t page, int* error_code);
  extern int32_t document_editor_is_page_marked_for_redaction(const void* handle, size_t page);
  extern int   document_editor_unmark_page_for_redaction(void* handle, size_t page, int* error_code);
  extern uint8_t* document_editor_extract_pages_to_bytes(void* handle, const int32_t* pages, size_t count, size_t* out_len, int* error_code);

  // Form Fields
  extern void* pdf_document_get_form_fields(void* handle, int* error_code);
  extern int32_t pdf_oxide_form_field_count(const void* fields);
  extern char* pdf_oxide_form_field_get_name(const void* fields, int32_t index, int* error_code);
  extern char* pdf_oxide_form_field_get_type(const void* fields, int32_t index, int* error_code);
  extern char* pdf_oxide_form_field_get_value(const void* fields, int32_t index, int* error_code);
  extern bool pdf_oxide_form_field_is_readonly(const void* fields, int32_t index, int* error_code);
  extern bool pdf_oxide_form_field_is_required(const void* fields, int32_t index, int* error_code);
  extern void pdf_oxide_form_field_list_free(void* handle);

  // Advanced Text Extraction (chars, words, lines)
  extern void* pdf_document_extract_chars(void* handle, int32_t page_index, int* error_code);
  extern void* pdf_document_extract_chars_with_reading_order(void* handle, int32_t page_index, int32_t reading_order, int* error_code);
  extern float pdf_oxide_char_get_ascent(const void* chars, int32_t index, int* error_code);
  extern float pdf_oxide_char_get_descent(const void* chars, int32_t index, int* error_code);
  extern float pdf_oxide_char_get_rendered_advance(const void* chars, int32_t index, int* error_code);
  extern bool pdf_oxide_char_get_matrix(const void* chars, int32_t index, float* out, int* error_code);
  extern uint64_t pdf_oxide_char_get_sequence(const void* chars, int32_t index, int* error_code);
  extern bool pdf_oxide_char_get_font_ascent(const void* chars, int32_t index, float* out, int* error_code);
  extern bool pdf_oxide_char_get_font_descent(const void* chars, int32_t index, float* out, int* error_code);
  extern bool pdf_oxide_char_get_color(const void* chars, int32_t index, float* out_rgb, int* error_code);
  extern bool pdf_oxide_char_get_stroke_color(const void* chars, int32_t index, float* out_rgb, int* error_code);
  extern uint8_t pdf_oxide_char_get_render_mode(const void* chars, int32_t index, int* error_code);
  extern void* pdf_page_get_elements_with_reading_order(void* handle, int32_t page_index, int32_t reading_order, int* error_code);
  extern int64_t pdf_oxide_element_get_sequence(const void* elements, int32_t index, int* error_code);
  extern char* pdf_document_read_json(void* handle, const char* name, int32_t page_index, const char* arg, int* error_code);
  extern char* pdf_document_to_markdown_with_options(void* handle, int32_t page_index, const char* options_json, int* error_code);
  extern char* pdf_document_to_html_with_options(void* handle, int32_t page_index, const char* options_json, int* error_code);
  extern char* pdf_document_to_plain_text_with_options(void* handle, int32_t page_index, const char* options_json, int* error_code);
  extern char* pdf_document_to_markdown_all_with_options(void* handle, const char* options_json, int* error_code);
  extern char* pdf_document_to_html_all_with_options(void* handle, const char* options_json, int* error_code);
  extern char* pdf_document_to_plain_text_all_with_options(void* handle, const char* options_json, int* error_code);
  extern int32_t pdf_oxide_char_count(const void* chars);
  extern uint32_t pdf_oxide_char_get_char(const void* chars, int32_t index, int* error_code);
  extern void pdf_oxide_char_get_bbox(const void* chars, int32_t index, float* x, float* y, float* w, float* h, int* error_code);
  extern char* pdf_oxide_char_get_font_name(const void* chars, int32_t index, int* error_code);
  extern float pdf_oxide_char_get_font_size(const void* chars, int32_t index, int* error_code);
  extern bool pdf_oxide_char_get_synthetic(const void* chars, int32_t index, int* error_code);
  extern void pdf_oxide_char_list_free(void* handle);

  extern void* pdf_document_extract_words(void* handle, int32_t page_index, int* error_code);
  extern int32_t pdf_oxide_word_count(const void* words);
  extern char* pdf_oxide_word_get_text(const void* words, int32_t index, int* error_code);
  extern void pdf_oxide_word_get_bbox(const void* words, int32_t index, float* x, float* y, float* w, float* h, int* error_code);
  extern char* pdf_oxide_word_get_font_name(const void* words, int32_t index, int* error_code);
  extern float pdf_oxide_word_get_font_size(const void* words, int32_t index, int* error_code);
  extern bool pdf_oxide_word_is_bold(const void* words, int32_t index, int* error_code);
  extern int64_t pdf_oxide_word_get_sequence(const void* words, int32_t index, int* error_code);
  extern float pdf_oxide_word_get_rotation(const void* words, int32_t index, int* error_code);
  extern void pdf_oxide_word_list_free(void* handle);

  extern void* pdf_document_extract_text_lines(void* handle, int32_t page_index, int* error_code);
  extern int32_t pdf_oxide_line_count(const void* lines);
  extern char* pdf_oxide_line_get_text(const void* lines, int32_t index, int* error_code);
  extern void pdf_oxide_line_get_bbox(const void* lines, int32_t index, float* x, float* y, float* w, float* h, int* error_code);
  extern int32_t pdf_oxide_line_get_word_count(const void* lines, int32_t index, int* error_code);
  extern void pdf_oxide_line_list_free(void* handle);

  // Whole-list records: every item of a word, character, line or table list
  // in one call, its strings borrowed from the list until the list is freed.
  // The layouts are the C ABI's (PdfOxide*Record in pdf_oxide.h).
  struct PdfOxideStr { const char* ptr; uintptr_t len; };
  struct PdfOxideWordRecord {
    int64_t sequence; PdfOxideStr text; PdfOxideStr font_name;
    float x, y, width, height, font_size, rotation_degrees; uint8_t is_bold;
  };
  struct PdfOxideCharRecord {
    uint64_t sequence; PdfOxideStr font_name; uint32_t character;
    float x, y, width, height, font_size, ascent, descent, rendered_advance;
    float matrix[6]; float font_ascent, font_descent;
    uint8_t synthetic, has_matrix, has_font_ascent, has_font_descent;
    float color[3]; float stroke_color[3];
    uint8_t render_mode, has_stroke_color;
  };
  struct PdfOxideLineRecord { PdfOxideStr text; float x, y, width, height; int32_t word_count; };
  struct PdfOxideTableRecord { const PdfOxideStr* cells; int32_t row_count, col_count; uint8_t has_header; };
  extern const PdfOxideWordRecord* pdf_oxide_word_list_records(const void* words, int32_t* count, int* error_code);
  extern const PdfOxideCharRecord* pdf_oxide_char_list_records(const void* chars, int32_t* count, int* error_code);
  extern const PdfOxideLineRecord* pdf_oxide_line_list_records(const void* lines, int32_t* count, int* error_code);
  extern const PdfOxideTableRecord* pdf_oxide_table_list_records(const void* tables, int32_t* count, int* error_code);
  struct PdfOxideElementRecord {
    int64_t sequence; PdfOxideStr text; PdfOxideStr provenance;
    float x, y, width, height, page_x, page_y, page_width, page_height;
  };
  struct PdfOxideFormFieldRecord {
    PdfOxideStr name; PdfOxideStr field_type; PdfOxideStr value; uint8_t readonly, required;
  };
  extern const PdfOxideElementRecord* pdf_oxide_element_list_records(const void* elements, int32_t* count, int* error_code);
  extern const PdfOxideFormFieldRecord* pdf_oxide_form_field_list_records(const void* fields, int32_t* count, int* error_code);

  // The layouts the library writes on a 64-bit target (asserted on the Rust
  // side too): a field reordered on either side fails the build instead of
  // misreading values. A 32-bit target has 4-byte pointers and other sizes.
#if UINTPTR_MAX == UINT64_MAX
  static_assert(sizeof(PdfOxideStr) == 16, "PdfOxideStr layout");
  static_assert(sizeof(PdfOxideWordRecord) == 72 && offsetof(PdfOxideWordRecord, is_bold) == 64, "word record layout");
  static_assert(sizeof(PdfOxideCharRecord) == 128 && offsetof(PdfOxideCharRecord, color) == 96 &&
                offsetof(PdfOxideCharRecord, has_stroke_color) == 121, "char record layout");
  static_assert(sizeof(PdfOxideLineRecord) == 40 && offsetof(PdfOxideLineRecord, word_count) == 32, "line record layout");
  static_assert(sizeof(PdfOxideTableRecord) == 24 && offsetof(PdfOxideTableRecord, has_header) == 16, "table record layout");
  static_assert(sizeof(PdfOxideElementRecord) == 72 && offsetof(PdfOxideElementRecord, page_x) == 56, "element record layout");
  static_assert(sizeof(PdfOxideFormFieldRecord) == 56 && offsetof(PdfOxideFormFieldRecord, required) == 49, "form field record layout");
#endif

  // Table Extraction
  extern void* pdf_document_extract_tables(void* handle, int32_t page_index, int* error_code);
  extern int32_t pdf_oxide_table_count(const void* tables);
  extern int32_t pdf_oxide_table_get_row_count(const void* tables, int32_t index, int* error_code);
  extern int32_t pdf_oxide_table_get_col_count(const void* tables, int32_t index, int* error_code);
  extern char* pdf_oxide_table_get_cell_text(const void* tables, int32_t table_idx, int32_t row, int32_t col, int* error_code);
  extern bool pdf_oxide_table_has_header(const void* tables, int32_t index, int* error_code);
  extern void pdf_oxide_table_list_free(void* handle);

  // Full Document Conversion
  extern char* pdf_document_extract_all_text(void* handle, int* error_code);
  extern char* pdf_document_to_html_all(void* handle, int* error_code);
  extern char* pdf_document_to_plain_text_all(void* handle, int* error_code);
  extern uint8_t* pdf_document_to_docx(void* handle, size_t* out_len, int* error_code);
  extern uint8_t* pdf_document_to_pptx(void* handle, size_t* out_len, int* error_code);
  extern uint8_t* pdf_document_to_xlsx(void* handle, size_t* out_len, int* error_code);
  extern void* pdf_document_open_from_docx_bytes(const uint8_t* data, size_t len, int* error_code);
  extern void* pdf_document_open_from_pptx_bytes(const uint8_t* data, size_t len, int* error_code);
  extern void* pdf_document_open_from_xlsx_bytes(const uint8_t* data, size_t len, int* error_code);

  // Document properties
  extern bool pdf_document_is_encrypted(const void* handle);
  extern bool pdf_document_authenticate(void* handle, const char* password, int* error_code);
  extern void pdf_page_get_media_box(void* handle, int32_t page_index, float* x, float* y, float* width, float* height, int* error_code);
  extern void pdf_page_get_crop_box(void* handle, int32_t page_index, float* x, float* y, float* width, float* height, int* error_code);
  extern void pdf_page_get_art_box(void* handle, int32_t page_index, float* x, float* y, float* width, float* height, int* error_code);
  extern void pdf_page_get_bleed_box(void* handle, int32_t page_index, float* x, float* y, float* width, float* height, int* error_code);
  extern void pdf_page_get_trim_box(void* handle, int32_t page_index, float* x, float* y, float* width, float* height, int* error_code);
  // pdf_document_has_xfa is already declared above (line ~226) with the correct signature
  extern char* pdf_document_get_page_labels(void* handle, int* error_code);
  extern char* pdf_document_get_xmp_metadata(void* handle, int* error_code);
  extern char* pdf_document_get_info_json(void* handle, int* error_code);
  extern char* pdf_document_get_viewer_settings(void* handle, int* error_code);
  extern char* pdf_document_get_open_action(void* handle, int* error_code);
  extern char* pdf_document_get_outline(void* handle, int* error_code);
  extern char* pdf_document_plan_split_by_bookmarks(void* handle, const char* options_json, int* error_code);

  // Search Result Accessors
  extern int pdf_oxide_search_result_count(const void* results);
  extern char* pdf_oxide_search_result_get_text(const void* results, int32_t index, int* error_code);
  extern int32_t pdf_oxide_search_result_get_page(const void* results, int32_t index, int* error_code);
  extern void pdf_oxide_search_result_get_bbox(const void* results, int32_t index, float* x, float* y, float* width, float* height, int* error_code);
  extern void pdf_oxide_search_result_free(void* results);

  // Font Accessors
  extern int pdf_oxide_font_count(const void* fonts);
  extern char* pdf_oxide_font_get_name(const void* fonts, int32_t index, int* error_code);
  extern char* pdf_oxide_font_get_type(const void* fonts, int32_t index, int* error_code);
  extern int32_t pdf_oxide_font_is_embedded(const void* fonts, int32_t index, int* error_code);

  // Image Accessors
  extern int pdf_oxide_image_count(const void* images);
  extern int pdf_oxide_image_get_width(const void* images, int32_t index, int* error_code);
  extern int pdf_oxide_image_get_height(const void* images, int32_t index, int* error_code);
  extern char* pdf_oxide_image_get_format(const void* images, int32_t index, int* error_code);

  // Annotation Accessors
  extern int pdf_oxide_annotation_count(const void* annotations);
  extern char* pdf_oxide_annotation_get_type(const void* annotations, int32_t index, int* error_code);
  extern char* pdf_oxide_annotation_get_content(const void* annotations, int32_t index, int* error_code);

  // PDF Document Editing (artifact removal, signing, form data)
  extern int pdf_document_erase_artifacts(void* handle, int32_t page_index, int* error_code);
  extern int pdf_document_erase_footer(void* handle, int32_t page_index, int* error_code);
  extern int pdf_document_erase_header(void* handle, int32_t page_index, int* error_code);
  extern uint8_t* pdf_document_export_form_data_to_bytes(void* handle, int32_t format_type, size_t* out_len, int* error_code);
  extern int pdf_document_remove_artifacts(void* handle, float threshold, int* error_code);
  extern int pdf_document_remove_footers(void* handle, float threshold, int* error_code);
  extern int pdf_document_remove_headers(void* handle, float threshold, int* error_code);
  extern int pdf_document_sign(void* handle, const void* certificate, const char* reason, const char* location, int* error_code);

  // Regional Extraction
  extern void* pdf_document_extract_images_in_rect(void* handle, int32_t page_index, float x, float y, float w, float h, int* error_code);
  extern void* pdf_document_extract_lines_in_rect(void* handle, int32_t page_index, float x, float y, float w, float h, int* error_code);
  extern void* pdf_document_extract_paths(void* handle, int32_t page_index, int* error_code);
  extern void* pdf_document_extract_tables_in_rect(void* handle, int32_t page_index, float x, float y, float w, float h, int* error_code);
  extern char* pdf_document_extract_text_in_rect(void* handle, int32_t page_index, float x, float y, float w, float h, int* error_code);
  extern void* pdf_document_extract_words_in_rect(void* handle, int32_t page_index, float x, float y, float w, float h, int* error_code);
  extern void* pdf_document_get_page_annotations(void* handle, int32_t page_index, int* error_code);

  // PDF Creation
  extern int pdf_editor_import_fdf_bytes(const void* handle, const uint8_t* data, size_t data_len, int* error_code);
  extern int pdf_editor_import_xfdf_bytes(const void* handle, const uint8_t* data, size_t data_len, int* error_code);
  extern void* pdf_from_html(const char* html, int* error_code);
  extern void* pdf_from_image(const char* path, int* error_code);
  extern void* pdf_from_image_bytes(const uint8_t* data, int32_t data_len, int* error_code);
  extern void* pdf_from_markdown(const char* markdown, int* error_code);
  extern void* pdf_from_text(const char* text, int* error_code);
  extern uint8_t* pdf_merge(const char** paths, int32_t path_count, int32_t* data_len, int* error_code);

  // Saving
  extern int pdf_save(void* handle, const char* path, int* error_code);
  extern uint8_t* pdf_save_to_bytes(void* handle, int32_t* data_len, int* error_code);
  extern void pdf_free(void* handle);
  extern int32_t pdf_get_page_count(void* handle, int* error_code);

  // Rendering (additional)
  extern void* pdf_create_renderer(int dpi, int format, int quality, bool anti_alias, int* error_code);
  extern uint8_t* pdf_get_rendered_image_data(const void* image, int32_t* data_len, int* error_code);
  extern int pdf_get_rendered_image_height(const void* image, int* error_code);
  extern int pdf_get_rendered_image_width(const void* image, int* error_code);
  extern void pdf_renderer_free(void* renderer);
  extern void* pdf_render_page_region(void* handle, int32_t page_index, float crop_x, float crop_y, float crop_w, float crop_h, int format, int* error_code);

  // Barcode (additional accessors)
  extern float pdf_barcode_get_confidence(const void* barcode, int* error_code);
  extern char* pdf_barcode_get_data(const void* barcode, int* error_code);
  extern int pdf_barcode_get_format(const void* barcode, int* error_code);

  // Timestamp/TSA
  extern void pdf_certificate_get_validity(const void* cert, int64_t* not_before, int64_t* not_after, int* error_code);
  extern void* pdf_certificate_load_from_bytes(const uint8_t* data, int32_t len, const char* password, int* error_code);
  extern void* pdf_certificate_load_from_pem(const char* cert_pem, const char* key_pem, int* error_code);
  extern int32_t pdf_pdf_x_warning_count(const void* results);
  extern char* pdf_pdf_x_get_warning(const void* results, int32_t index, int* error_code);
  extern int32_t pdf_pdf_x_unchecked_rule_count(const void* results);
  extern char* pdf_pdf_x_get_unchecked_rule(const void* results, int32_t index, int* error_code);
  extern uint8_t* pdf_sign_bytes(const uint8_t* pdf_data, size_t pdf_len, const void* cert, const char* reason, const char* location, size_t* out_len, int* error_code);
  extern uint8_t* pdf_sign_bytes_into_field(const uint8_t* pdf_data, size_t pdf_len, const void* cert, const char* field_name, const char* reason, const char* location, size_t* out_len, int* error_code);
  // The PAdES options by name, in the C ABI's PadesSignOptionsC layout.
  typedef struct {
    const void* certificate_handle;
    const uint8_t* const* certs;
    const size_t* cert_lens;
    size_t n_certs;
    const uint8_t* const* crls;
    const size_t* crl_lens;
    size_t n_crls;
    const uint8_t* const* ocsps;
    const size_t* ocsp_lens;
    size_t n_ocsps;
    const char* tsa_url;
    const char* reason;
    const char* location;
    int32_t level;
  } PadesSignOptionsC;
  extern uint8_t* pdf_sign_bytes_pades_opts(const uint8_t* pdf_data, size_t pdf_len, const PadesSignOptionsC* options, size_t* out_len, int* error_code);
  extern int32_t pdf_signature_get_pades_level(const void* sig, int* error_code);
  extern void* pdf_document_get_dss(const void* doc, int* error_code);
  extern int pdf_document_has_timestamp(const void* doc, int* error_code);
  extern int32_t pdf_dss_cert_count(const void* dss);
  extern int32_t pdf_dss_crl_count(const void* dss);
  extern int32_t pdf_dss_ocsp_count(const void* dss);
  extern int32_t pdf_dss_vri_count(const void* dss);
  extern uint8_t* pdf_dss_get_cert(const void* dss, int32_t index, size_t* out_len, int* error_code);
  extern uint8_t* pdf_dss_get_crl(const void* dss, int32_t index, size_t* out_len, int* error_code);
  extern uint8_t* pdf_dss_get_ocsp(const void* dss, int32_t index, size_t* out_len, int* error_code);
  extern void pdf_dss_free(void* dss);
  extern bool pdf_signature_add_timestamp(const void* signature, const void* timestamp, int* error_code);
  extern void* pdf_signature_get_timestamp(const void* signature, int* error_code);
  extern bool pdf_signature_has_timestamp(const void* signature, int* error_code);
  extern void pdf_timestamp_free(void* timestamp);
  extern int pdf_timestamp_get_hash_algorithm(const void* timestamp, int* error_code);
  extern const uint8_t* pdf_timestamp_get_message_imprint(const void* timestamp, size_t* out_len, int* error_code);
  extern char* pdf_timestamp_get_policy_oid(const void* timestamp, int* error_code);
  extern char* pdf_timestamp_get_serial(const void* timestamp, int* error_code);
  extern int64_t pdf_timestamp_get_time(const void* timestamp, int* error_code);
  extern const uint8_t* pdf_timestamp_get_token(const void* timestamp, size_t* out_len, int* error_code);
  extern char* pdf_timestamp_get_tsa_name(const void* timestamp, int* error_code);
  extern bool pdf_timestamp_verify(const void* timestamp, int* error_code);
  extern void* pdf_timestamp_parse(const uint8_t* bytes, size_t len, int* error_code);
  extern void* pdf_tsa_client_create(const char* url, const char* username, const char* password, int timeout, int hash_algo, bool use_nonce, bool cert_req, int* error_code);
  extern void pdf_tsa_client_free(void* client);
  extern void* pdf_tsa_request_timestamp(const void* client, const uint8_t* data, size_t data_len, int* error_code);
  extern void* pdf_tsa_request_timestamp_hash(const void* client, const uint8_t* hash, size_t hash_len, int hash_algo, int* error_code);

  // Compliance (additional)
  extern char* pdf_pdf_a_get_error(const void* results, int32_t index, int* error_code);
  extern int pdf_pdf_ua_error_count(const void* results);
  extern char* pdf_pdf_ua_get_error(const void* results, int32_t index, int* error_code);
  extern bool pdf_pdf_ua_get_stats(const void* results, int32_t* out_struct, int32_t* out_images, int32_t* out_tables, int32_t* out_forms, int32_t* out_annotations, int32_t* out_pages, int* error_code);
  extern char* pdf_pdf_ua_get_warning(const void* results, int32_t index, int* error_code);
  extern int pdf_pdf_ua_warning_count(const void* results);
  extern int pdf_pdf_x_error_count(const void* results);
  extern char* pdf_pdf_x_get_error(const void* results, int32_t index, int* error_code);
  extern void* pdf_validate_pdf_a_level(const void* document, int32_t level, int* error_code);
  extern void* pdf_validate_pdf_x_level(const void* document, int32_t level, int* error_code);

  // Page/Element/Accessor (additional)
  extern void pdf_oxide_annotation_get_rect(const void* annotations, int32_t index, float* x, float* y, float* w, float* h, int* error_code);
  extern void pdf_oxide_annotation_list_free(void* annotations);
  extern int32_t pdf_oxide_element_count(const void* elements);
  extern void pdf_oxide_element_get_page_rect(const void* elements, int32_t index, float* x, float* y, float* w, float* h, int* error_code);
  extern void pdf_oxide_element_get_rect(const void* elements, int32_t index, float* x, float* y, float* w, float* h, int* error_code);
  extern char* pdf_oxide_element_get_text(const void* elements, int32_t index, int* error_code);
  extern char* pdf_oxide_element_get_type(const void* elements, int32_t index, int* error_code);
  extern void pdf_oxide_elements_free(void* elements);
  extern char* pdf_oxide_font_get_encoding(const void* fonts, int32_t index, int* error_code);
  extern float pdf_oxide_font_get_size(const void* fonts, int32_t index, int* error_code);
  extern int pdf_oxide_font_is_subset(const void* fonts, int32_t index, int* error_code);
  extern void pdf_oxide_font_list_free(void* fonts);
  extern void pdf_oxide_highlight_annotation_get_quad_point(const void* annotations, int32_t index, int32_t quad_index, float* x1, float* y1, float* x2, float* y2, float* x3, float* y3, float* x4, float* y4, int* error_code);
  extern int32_t pdf_oxide_highlight_annotation_get_quad_points_count(const void* annotations, int32_t index, int* error_code);
  extern int pdf_oxide_image_get_bits_per_component(const void* images, int32_t index, int* error_code);
  extern char* pdf_oxide_image_get_colorspace(const void* images, int32_t index, int* error_code);
  extern uint8_t* pdf_oxide_image_get_data(const void* images, int32_t index, int32_t* data_len, int* error_code);
  extern bool pdf_oxide_image_get_bbox(const void* images, int32_t index, float* x, float* y, float* width, float* height, int* error_code);
  extern int32_t pdf_oxide_image_get_rotation(const void* images, int32_t index, int* error_code);
  extern void pdf_oxide_image_get_matrix(const void* images, int32_t index, float* matrix, int* error_code);
  extern void pdf_oxide_image_list_free(void* images);
  extern void* pdf_document_get_image_handles(void* handle, int32_t page_index, int* error_code);
  extern int32_t pdf_oxide_image_handle_count(const void* list);
  extern int32_t pdf_oxide_image_handle_get_width(const void* list, int32_t index, int* error_code);
  extern int32_t pdf_oxide_image_handle_get_height(const void* list, int32_t index, int* error_code);
  extern char* pdf_oxide_image_handle_get_colorspace(const void* list, int32_t index, int* error_code);
  extern int32_t pdf_oxide_image_handle_get_bits_per_component(const void* list, int32_t index, int* error_code);
  extern bool pdf_oxide_image_handle_get_bbox(const void* list, int32_t index, float* x, float* y, float* width, float* height, int* error_code);
  extern int32_t pdf_oxide_image_handle_get_rotation(const void* list, int32_t index, int* error_code);
  extern void pdf_oxide_image_handle_get_matrix(const void* list, int32_t index, float* matrix, int* error_code);
  extern bool pdf_oxide_image_handle_is_inline(const void* list, int32_t index, int* error_code);
  extern void pdf_oxide_image_handle_list_free(void* list);
  extern char* pdf_oxide_link_annotation_get_uri(const void* annotations, int32_t index, int* error_code);
  extern int32_t pdf_oxide_path_count(const void* paths);
  extern void pdf_oxide_path_get_bbox(const void* paths, int32_t index, float* x, float* y, float* w, float* h, int* error_code);
  extern int32_t pdf_oxide_path_get_operation_count(const void* paths, int32_t index, int* error_code);
  extern void pdf_oxide_path_get_rendered_bbox(const void* paths, int32_t index, float* x, float* y, float* w, float* h, int* error_code);
  extern float pdf_oxide_path_get_stroke_width(const void* paths, int32_t index, int* error_code);
  extern bool pdf_oxide_path_has_fill(const void* paths, int32_t index, int* error_code);
  extern bool pdf_oxide_path_has_stroke(const void* paths, int32_t index, int* error_code);
  extern void pdf_oxide_path_list_free(void* paths);
  extern char* pdf_oxide_text_annotation_get_icon_name(const void* annotations, int32_t index, int* error_code);
  extern void* pdf_page_get_elements(void* handle, int32_t page_index, int* error_code);
  extern char* pdf_oxide_element_get_provenance(const void* elements, int32_t index, int* error_code);
  // One JSON document per list: a single crossing instead of one per field.
  extern char* pdf_oxide_elements_to_json(const void* elements, int* error_code);
  extern char* pdf_oxide_fonts_to_json(const void* fonts, int* error_code);
  extern char* pdf_oxide_annotations_to_json(const void* annotations, int* error_code);
  extern char* pdf_oxide_search_results_to_json(const void* results, int* error_code);
  // Process-wide parsing knobs.
  extern int64_t pdf_oxide_set_max_ops_per_stream(int64_t limit);
  extern int32_t pdf_oxide_set_preserve_unmapped_glyphs(int32_t preserve);
  extern float pdf_page_get_height(void* handle, int32_t page_index, int* error_code);
  extern int32_t pdf_page_get_rotation(void* handle, int32_t page_index, int* error_code);
  extern float pdf_page_get_width(void* handle, int32_t page_index, int* error_code);

  // Memory Management
  extern void free_string(char* ptr);
  extern char* pdf_oxide_last_error_message(void);
  extern void free_bytes(uint8_t* bytes);

  // Write-side API: DocumentBuilder, PageBuilder, EmbeddedFont, HTML+CSS.
  // See include/pdf_oxide_c/pdf_oxide.h for the handle-lifetime contract.
  extern void* pdf_embedded_font_from_file(const char* path, int* error_code);
  extern void* pdf_embedded_font_from_bytes(const uint8_t* data, size_t len,
                                            const char* name, int* error_code);
  extern void  pdf_embedded_font_free(void* handle);

  extern void* pdf_document_builder_create(int* error_code);
  extern void  pdf_document_builder_free(void* handle);

  extern int   pdf_document_builder_set_title(void* handle, const char* value, int* error_code);
  extern int   pdf_document_builder_set_author(void* handle, const char* value, int* error_code);
  extern int   pdf_document_builder_set_subject(void* handle, const char* value, int* error_code);
  extern int   pdf_document_builder_set_keywords(void* handle, const char* value, int* error_code);
  extern int   pdf_document_builder_set_creator(void* handle, const char* value, int* error_code);
  extern int   pdf_document_builder_on_open(void* handle, const char* script, int* error_code);
  extern int   pdf_document_builder_tagged_pdf_ua1(void* handle, int* error_code);
  extern int   pdf_document_builder_language(void* handle, const char* lang, int* error_code);
  extern int   pdf_document_builder_role_map(void* handle, const char* custom,
                                              const char* standard, int* error_code);
  extern int   pdf_document_builder_named_destination(void* handle, const char* name,
                                                      size_t page_index, int* error_code);

  extern int   pdf_document_builder_register_embedded_font(void* handle, const char* name,
                                                           void* font, int* error_code);

  extern void* pdf_document_builder_a4_page(void* handle, int* error_code);
  extern void* pdf_document_builder_letter_page(void* handle, int* error_code);
  extern void* pdf_document_builder_page(void* handle, float width, float height, int* error_code);

  extern int   pdf_page_builder_font(void* page, const char* name, float size, int* error_code);
  extern int   pdf_page_builder_at(void* page, float x, float y, int* error_code);
  extern int   pdf_page_builder_text(void* page, const char* text, int* error_code);
  extern int   pdf_page_builder_heading(void* page, unsigned char level, const char* text, int* error_code);
  extern int   pdf_page_builder_paragraph(void* page, const char* text, int* error_code);
  extern int   pdf_page_builder_space(void* page, float points, int* error_code);
  extern int   pdf_page_builder_horizontal_rule(void* page, int* error_code);

  extern int   pdf_page_builder_link_url(void* page, const char* url, int* error_code);
  extern int   pdf_page_builder_link_page(void* page, size_t target_page, int* error_code);
  extern int   pdf_page_builder_link_named(void* page, const char* destination, int* error_code);
  extern int   pdf_page_builder_link_javascript(void* page, const char* script, int* error_code);
  extern int   pdf_page_builder_on_open(void* page, const char* script, int* error_code);
  extern int   pdf_page_builder_on_close(void* page, const char* script, int* error_code);
  extern int   pdf_page_builder_field_keystroke(void* page, const char* script, int* error_code);
  extern int   pdf_page_builder_field_format(void* page, const char* script, int* error_code);
  extern int   pdf_page_builder_field_validate(void* page, const char* script, int* error_code);
  extern int   pdf_page_builder_field_calculate(void* page, const char* script, int* error_code);
  extern int   pdf_page_builder_highlight(void* page, float r, float g, float b, int* error_code);
  extern int   pdf_page_builder_underline(void* page, float r, float g, float b, int* error_code);
  extern int   pdf_page_builder_strikeout(void* page, float r, float g, float b, int* error_code);
  extern int   pdf_page_builder_squiggly(void* page, float r, float g, float b, int* error_code);
  extern int   pdf_page_builder_sticky_note(void* page, const char* text, int* error_code);
  extern int   pdf_page_builder_sticky_note_at(void* page, float x, float y, const char* text, int* error_code);
  extern int   pdf_page_builder_watermark(void* page, const char* text, int* error_code);
  extern int   pdf_page_builder_watermark_confidential(void* page, int* error_code);
  extern int   pdf_page_builder_watermark_draft(void* page, int* error_code);
  extern int   pdf_page_builder_stamp(void* page, const char* type_name, int* error_code);
  extern int   pdf_page_builder_freetext(void* page, float x, float y, float w, float h,
                                         const char* text, int* error_code);

  extern int   pdf_page_builder_text_field(void* page, const char* name,
                                           float x, float y, float w, float h,
                                           const char* default_value, int* error_code);
  extern int   pdf_page_builder_checkbox(void* page, const char* name,
                                         float x, float y, float w, float h,
                                         int checked, int* error_code);
  extern int   pdf_page_builder_combo_box(void* page, const char* name,
                                          float x, float y, float w, float h,
                                          const char* const* options,
                                          size_t options_count,
                                          const char* selected,
                                          int* error_code);
  extern int   pdf_page_builder_radio_group(void* page, const char* name,
                                            const char* const* values,
                                            const float* xs, const float* ys,
                                            const float* ws, const float* hs,
                                            size_t count,
                                            const char* selected,
                                            int* error_code);
  extern int   pdf_page_builder_push_button(void* page, const char* name,
                                            float x, float y, float w, float h,
                                            const char* caption, int* error_code);
  extern int   pdf_page_builder_signature_field(void* page, const char* name,
                                                float x, float y, float w, float h,
                                                int* error_code);
  extern int   pdf_page_builder_footnote(void* page, const char* ref_mark,
                                         const char* note_text, int* error_code);
  extern int   pdf_page_builder_columns(void* page, unsigned int column_count,
                                        float gap_pt, const char* text, int* error_code);
  extern int   pdf_page_builder_inline(void* page, const char* text, int* error_code);
  extern int   pdf_page_builder_inline_bold(void* page, const char* text, int* error_code);
  extern int   pdf_page_builder_inline_italic(void* page, const char* text, int* error_code);
  extern int   pdf_page_builder_inline_color(void* page, float r, float g, float b,
                                             const char* text, int* error_code);
  extern int   pdf_page_builder_newline(void* page, int* error_code);

  extern int   pdf_page_builder_barcode_1d(void* page, int barcode_type, const char* data,
                                            float x, float y, float w, float h, int* error_code);
  extern int   pdf_page_builder_barcode_qr(void* page, const char* data,
                                            float x, float y, float size, int* error_code);
  extern int   pdf_page_builder_image(void* page,
                                      const uint8_t* bytes, size_t len,
                                      float x, float y, float w, float h,
                                      int* error_code);
  extern int   pdf_page_builder_image_with_alt(void* page,
                                               const uint8_t* bytes, size_t len,
                                               float x, float y, float w, float h,
                                               const char* alt_text, int* error_code);
  extern int   pdf_page_builder_image_artifact(void* page,
                                               const uint8_t* bytes, size_t len,
                                               float x, float y, float w, float h,
                                               int* error_code);

  extern int   pdf_page_builder_rect(void* page, float x, float y, float w, float h, int* error_code);
  extern int   pdf_page_builder_filled_rect(void* page, float x, float y, float w, float h,
                                            float r, float g, float b, int* error_code);
  extern int   pdf_page_builder_line(void* page, float x1, float y1, float x2, float y2, int* error_code);

  /* v0.3.39 — buffered Table surface. */
  extern int   pdf_page_builder_stroke_rect(void* page, float x, float y, float w, float h,
                                            float width, float r, float g, float b,
                                            int* error_code);
  extern int   pdf_page_builder_stroke_line(void* page, float x1, float y1, float x2, float y2,
                                            float width, float r, float g, float b,
                                            int* error_code);
  extern int   pdf_page_builder_stroke_rect_dashed(void* page, float x, float y, float w, float h,
                                                   float width, float r, float g, float b,
                                                   const float* dash_array, size_t n_dash,
                                                   float phase, int* error_code);
  extern int   pdf_page_builder_stroke_line_dashed(void* page, float x1, float y1, float x2, float y2,
                                                   float width, float r, float g, float b,
                                                   const float* dash_array, size_t n_dash,
                                                   float phase, int* error_code);
  extern int   pdf_page_builder_text_in_rect(void* page, float x, float y, float w, float h,
                                             const char* text, int align,
                                             int* error_code);
  extern int   pdf_page_builder_new_page_same_size(void* page, int* error_code);
  extern int   pdf_page_builder_table(void* page,
                                      size_t n_columns,
                                      const float* widths,
                                      const int* aligns,
                                      size_t n_rows,
                                      const char* const* cell_strings,
                                      int has_header,
                                      int* error_code);
  extern int   pdf_page_builder_streaming_table_begin(void* page,
                                                      size_t n_columns,
                                                      const char* const* headers,
                                                      const float* widths,
                                                      const int* aligns,
                                                      int repeat_header,
                                                      int* error_code);
  extern int   pdf_page_builder_streaming_table_begin_v2(void* page,
                                                         size_t n_columns,
                                                         const char* const* headers,
                                                         const float* widths,
                                                         const int* aligns,
                                                         int repeat_header,
                                                         int mode,
                                                         size_t sample_rows,
                                                         float min_col_width_pt,
                                                         float max_col_width_pt,
                                                         size_t max_rowspan,
                                                         int* error_code);
  extern int   pdf_page_builder_streaming_table_push_row(void* page,
                                                         size_t n_cells,
                                                         const char* const* cells,
                                                         int* error_code);
  extern int   pdf_page_builder_streaming_table_push_row_v2(void* page,
                                                            size_t n_cells,
                                                            const char* const* cells,
                                                            const size_t* rowspans,
                                                            int* error_code);
  extern int    pdf_page_builder_streaming_table_set_batch_size(void* page, size_t batch_size,
                                                                int* error_code);
  extern size_t pdf_page_builder_streaming_table_pending_row_count(void* page);
  extern size_t pdf_page_builder_streaming_table_batch_count(void* page);
  extern int    pdf_page_builder_streaming_table_flush(void* page, int* error_code);
  extern int    pdf_page_builder_streaming_table_finish(void* page, int* error_code);

  extern int   pdf_page_builder_done(void* page, int* error_code);
  extern void  pdf_page_builder_free(void* page);

  extern uint8_t* pdf_document_builder_build(void* handle, size_t* out_len, int* error_code);
  extern int      pdf_document_builder_save(void* handle, const char* path, int* error_code);
  extern int      pdf_document_builder_save_encrypted(void* handle, const char* path,
                                                      const char* user_password,
                                                      const char* owner_password,
                                                      int* error_code);
  extern uint8_t* pdf_document_builder_to_bytes_encrypted(void* handle,
                                                          const char* user_password,
                                                          const char* owner_password,
                                                          size_t* out_len, int* error_code);

  extern void* pdf_from_html_css(const char* html, const char* css,
                                 const uint8_t* font_bytes, size_t font_len,
                                 int* error_code);
  extern void* pdf_from_html_css_with_fonts(const char* html, const char* css,
                                            const char* const* families,
                                            const uint8_t* const* font_bytes,
                                            const size_t* font_lens,
                                            size_t count,
                                            int* error_code);
}

// A native handle handed to JavaScript in a box the External owns, with the
// function that frees it. Freeing (or a call that consumes the handle)
// empties the box, so a second free is a no-op and a later call throws; the
// External's finalizer frees a handle that was never freed or consumed.
struct OwnedHandle {
  void* p;
  void (*release)(void*);
};

static Napi::Value WrapOwned(Napi::Env env, void* p, void (*release)(void*)) {
  return Napi::External<OwnedHandle>::New(env, new OwnedHandle{p, release}, [](Napi::Env, OwnedHandle* box) {
    if (box->p) box->release(box->p);
    delete box;
  });
}

// The handle a box holds; a freed one throws.
static void* HandleOf(const Napi::Value& value) {
  OwnedHandle* box = value.As<Napi::External<OwnedHandle>>().Data();
  if (!box || !box->p) throw Napi::Error::New(value.Env(), "The native handle is freed");
  return box->p;
}

// Empty a box for a free or a consuming call: the handle, or null when it
// was freed already.
static void* TakeOwned(const Napi::Value& value) {
  OwnedHandle* box = value.As<Napi::External<OwnedHandle>>().Data();
  if (!box) return nullptr;
  void* p = box->p;
  box->p = nullptr;
  return p;
}

// ============================================================
// Helper functions
// ============================================================

// The description of a C ABI error code, with the code itself, so a caller can
// match on either: "unsupported operation (error code 8)".
static std::string getErrorMessage(int errorCode) {
  const char* what;
  switch (errorCode) {
    case PDF_ERROR_SUCCESS: what = "success"; break;
    case PDF_ERROR_INVALID_ARG: what = "invalid argument"; break;
    case PDF_ERROR_IO_ERROR: what = "I/O error"; break;
    case PDF_ERROR_PARSE_ERROR: what = "parse error"; break;
    case PDF_ERROR_EXTRACTION: what = "extraction failed"; break;
    case PDF_ERROR_INTERNAL: what = "internal error"; break;
    case PDF_ERROR_INVALID_PAGE: what = "invalid page index"; break;
    case PDF_ERROR_SEARCH: what = "search failed"; break;
    case PDF_ERROR_UNSUPPORTED: what = "unsupported operation"; break;
    default: what = "unknown error"; break;
  }
  std::string message = std::string(what) + " (error code " + std::to_string(errorCode) + ")";
  // The reason the core gave for this failure, when it gave one.
  if (errorCode != PDF_ERROR_SUCCESS) {
    if (char* reason = pdf_oxide_last_error_message()) {
      message += std::string(": ") + reason;
      free_string(reason);
    }
  }
  return message;
}

// A C string from the core as a JS string, built from the core's bytes with no
// intermediate copy, and freed; `fallback` when the core gave none.
static Napi::String TakeString(Napi::Env env, char* text, const char* fallback) {
  if (!text) return Napi::String::New(env, fallback);
  struct Owned { char* p; ~Owned() { free_string(p); } } owned{text};
  return Napi::String::New(env, text);
}

// Bytes the core allocated (released with free_bytes) as a Buffer, copied into
// memory V8 owns and the core's bytes freed. Not handed over as an external
// buffer: one of those cannot be transferred to a worker (`postMessage` with a
// transfer list) and V8 does not count its size as memory pressure.
static Napi::Buffer<uint8_t> TakeBytes(Napi::Env env, uint8_t* data, size_t len) {
  struct Owned { uint8_t* p; ~Owned() { free_bytes(p); } } owned{data};
  return Napi::Buffer<uint8_t>::Copy(env, data, len);
}

// A string borrowed from a native list, as a JS string; null when absent.
static Napi::Value BorrowedString(Napi::Env env, const PdfOxideStr& s) {
  // An absent string (a table cell past the end of its row) reads as empty,
  // in every binding.
  if (!s.ptr) return Napi::String::New(env, "");
  return Napi::String::New(env, s.ptr, static_cast<size_t>(s.len));
}

// The records of a native list (one call for the whole list), or a thrown
// error. `free_list` releases the list when the call fails.
template <typename Record>
static const Record* ListRecords(Napi::Env env, void* list,
                                 const Record* (*records)(const void*, int32_t*, int*),
                                 void (*free_list)(void*), int32_t* count) {
  int errorCode = 0;
  *count = 0;
  const Record* r = records(list, count, &errorCode);
  if (errorCode != 0 || (*count > 0 && !r)) {
    free_list(list);
    throw Napi::Error::New(env, getErrorMessage(errorCode));
  }
  return r;
}

// Property names created once per call rather than once per object.
#define KEY(name) Napi::String k_##name = Napi::String::New(env, #name)

// `{rows, cols, hasHeader, cells}` per table of a native table list; frees
// the list.
static Napi::Array TablesToArray(Napi::Env env, void* tables) {
  int32_t count = 0;
  const PdfOxideTableRecord* recs = ListRecords(env, tables, pdf_oxide_table_list_records,
                                                pdf_oxide_table_list_free, &count);
  KEY(rows); KEY(cols); KEY(hasHeader); KEY(cells);
  Napi::Array result = Napi::Array::New(env, count);
  for (int32_t i = 0; i < count; i++) {
    const PdfOxideTableRecord& t = recs[i];
    Napi::Object table = Napi::Object::New(env);
    table.Set(k_rows, Napi::Number::New(env, t.row_count));
    table.Set(k_cols, Napi::Number::New(env, t.col_count));
    table.Set(k_hasHeader, Napi::Boolean::New(env, t.has_header != 0));
    Napi::Array cells = Napi::Array::New(env, t.row_count);
    for (int32_t r = 0; r < t.row_count; r++) {
      Napi::Array row = Napi::Array::New(env, t.col_count);
      for (int32_t c = 0; c < t.col_count; c++) {
        row.Set(c, BorrowedString(env, t.cells[static_cast<size_t>(r) * t.col_count + c]));
      }
      cells.Set(r, row);
    }
    table.Set(k_cells, cells);
    result.Set(i, table);
  }
  pdf_oxide_table_list_free(tables);
  return result;
}

// ============================================================
// Document Operations
// ============================================================

Napi::Value OpenDocument(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsString()) {
    throw Napi::TypeError::New(env, "path must be a string");
  }

  std::string path = info[0].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  void* handle = pdf_document_open(path.c_str(), &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "Failed to open document: " + getErrorMessage(errorCode));
  }

  if (!handle) {
    throw Napi::Error::New(env, "Failed to open document: internal error");
  }

  auto* wrapper = new DocumentWrapper(handle);
  return Napi::External<DocumentWrapper>::New(env, wrapper,
    [](Napi::Env, DocumentWrapper* w) { delete w; });
}

Napi::Value CloseDocument(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "handle must be an external pointer");
  }

  auto* dw = info[0].As<Napi::External<DocumentWrapper>>().Data();
  std::lock_guard<std::mutex> lock(dw->mu);
  if (!dw->closed && dw->ptr) {
    pdf_document_free(dw->ptr);
    dw->ptr = nullptr;
    dw->closed = true;
  }

  return env.Undefined();
}

Napi::Value GetPageCount(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "handle must be an external pointer");
  }

  LOCK_DOC(info, handle);
  int errorCode = 0;
  int32_t count = pdf_document_get_page_count(handle, &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "Failed to get page count: " + getErrorMessage(errorCode));
  }

  return Napi::Number::New(env, count);
}

Napi::Value GetVersion(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "handle must be an external pointer");
  }

  LOCK_DOC(info, handle);
  uint8_t major = 0, minor = 0;
  pdf_document_get_version(handle, &major, &minor);

  Napi::Object version = Napi::Object::New(env);
  version.Set("major", Napi::Number::New(env, major));
  version.Set("minor", Napi::Number::New(env, minor));

  return version;
}

Napi::Value HasStructureTree(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "handle must be an external pointer");
  }

  LOCK_DOC(info, handle);
  bool hasTree = pdf_document_has_structure_tree(handle);

  return Napi::Boolean::New(env, hasTree);
}

Napi::Value ExtractText(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments");
  }

  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;

  char* text = pdf_document_extract_text(handle, pageIndex, &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "Failed to extract text: " + getErrorMessage(errorCode));
  }

  if (!text) {
    throw Napi::Error::New(env, "Failed to extract text: returned null");
  }

  std::string result(text);
  free_string(text);

  return Napi::String::New(env, result);
}

// comprehensive auto extraction — frozen JSON-string envelope.
Napi::Value ClassifyPage(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments");
  }
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  char* s = pdf_document_classify_page(handle, pageIndex, &errorCode);
  if (errorCode != 0) {
    throw Napi::Error::New(env, "classifyPage failed: " + getErrorMessage(errorCode));
  }
  if (!s) {
    throw Napi::Error::New(env, "classifyPage failed: returned null");
  }
  std::string result(s);
  free_string(s);
  return Napi::String::New(env, result);
}

Napi::Value ClassifyDocument(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "invalid arguments");
  }
  LOCK_DOC(info, handle);
  int errorCode = 0;
  char* s = pdf_document_classify_document(handle, &errorCode);
  if (errorCode != 0) {
    throw Napi::Error::New(env, "classifyDocument failed: " + getErrorMessage(errorCode));
  }
  if (!s) {
    throw Napi::Error::New(env, "classifyDocument failed: returned null");
  }
  std::string result(s);
  free_string(s);
  return Napi::String::New(env, result);
}

// Structured diagnostics as a raw JSON array string ("[]" when there are
// none). `category` is an open-ended snake_case token, so it stays a string
// here — callers must tolerate tokens they do not know.
Napi::Value StructuredWarnings(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "invalid arguments");
  }
  LOCK_DOC(info, handle);
  int errorCode = 0;
  char* s = pdf_document_structured_warnings(handle, &errorCode);
  if (errorCode != 0) {
    throw Napi::Error::New(env, "structuredWarnings failed: " + getErrorMessage(errorCode));
  }
  if (!s) {
    throw Napi::Error::New(env, "structuredWarnings failed: returned null");
  }
  std::string result(s);
  free_string(s);
  return Napi::String::New(env, result);
}

// As StructuredWarnings, but drains: the returned entries are removed.
Napi::Value TakeStructuredWarnings(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "invalid arguments");
  }
  LOCK_DOC(info, handle);
  int errorCode = 0;
  char* s = pdf_document_take_structured_warnings(handle, &errorCode);
  if (errorCode != 0) {
    throw Napi::Error::New(env, "takeStructuredWarnings failed: " + getErrorMessage(errorCode));
  }
  if (!s) {
    throw Napi::Error::New(env, "takeStructuredWarnings failed: returned null");
  }
  std::string result(s);
  free_string(s);
  return Napi::String::New(env, result);
}

Napi::Value ExtractTextAuto(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments");
  }
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  char* s = pdf_document_extract_text_auto(handle, pageIndex, &errorCode);
  if (errorCode != 0) {
    throw Napi::Error::New(env, "extractTextAuto failed: " + getErrorMessage(errorCode));
  }
  if (!s) {
    throw Napi::Error::New(env, "extractTextAuto failed: returned null");
  }
  std::string result(s);
  free_string(s);
  return Napi::String::New(env, result);
}

Napi::Value ExtractPageAuto(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments");
  }
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  std::string optionsJson;
  if (info.Length() >= 3 && info[2].IsString()) {
    optionsJson = info[2].As<Napi::String>().Utf8Value();
  }
  int errorCode = 0;
  char* s = pdf_document_extract_page_auto(handle, pageIndex, optionsJson.c_str(), &errorCode);
  if (errorCode != 0) {
    throw Napi::Error::New(env, "extractPageAuto failed: " + getErrorMessage(errorCode));
  }
  if (!s) {
    throw Napi::Error::New(env, "extractPageAuto failed: returned null");
  }
  std::string result(s);
  free_string(s);
  return Napi::String::New(env, result);
}

Napi::Value ToMarkdown(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments");
  }

  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;

  char* markdown = pdf_document_to_markdown(handle, pageIndex, &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "Failed to convert to Markdown: " + getErrorMessage(errorCode));
  }

  std::string result(markdown);
  free_string(markdown);

  return Napi::String::New(env, result);
}

Napi::Value ToHtml(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments");
  }

  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;

  char* html = pdf_document_to_html(handle, pageIndex, &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "Failed to convert to HTML: " + getErrorMessage(errorCode));
  }

  std::string result(html);
  free_string(html);

  return Napi::String::New(env, result);
}

Napi::Value ToPlainText(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments");
  }

  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;

  char* text = pdf_document_to_plain_text(handle, pageIndex, &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "Failed to convert to plain text: " + getErrorMessage(errorCode));
  }

  std::string result(text);
  free_string(text);

  return Napi::String::New(env, result);
}

Napi::Value ToMarkdownAll(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "handle must be an external pointer");
  }

  LOCK_DOC(info, handle);
  int errorCode = 0;

  char* markdown = pdf_document_to_markdown_all(handle, &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "Failed to convert to Markdown: " + getErrorMessage(errorCode));
  }

  std::string result(markdown);
  free_string(markdown);

  return Napi::String::New(env, result);
}

// ============================================================
// Search Operations
// ============================================================

Napi::Value SearchPage(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 4 || !info[0].IsExternal() || !info[1].IsString() ||
      !info[2].IsNumber() || !info[3].IsBoolean()) {
    throw Napi::TypeError::New(env, "invalid arguments: (handle, text, pageIndex, caseSensitive)");
  }

  LOCK_DOC(info, handle);
  std::string text = info[1].As<Napi::String>().Utf8Value();
  int32_t pageIndex = info[2].As<Napi::Number>().Int32Value();
  bool caseSensitive = info[3].As<Napi::Boolean>().Value();
  int errorCode = 0;

  void* results = pdf_document_search_page(handle, pageIndex, text.c_str(), caseSensitive, &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "Search failed: " + getErrorMessage(errorCode));
  }

  return WrapOwned(env, results, pdf_oxide_search_result_free);
}

Napi::Value SearchAll(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 3 || !info[0].IsExternal() || !info[1].IsString() || !info[2].IsBoolean()) {
    throw Napi::TypeError::New(env, "invalid arguments: (handle, text, caseSensitive)");
  }

  LOCK_DOC(info, handle);
  std::string text = info[1].As<Napi::String>().Utf8Value();
  bool caseSensitive = info[2].As<Napi::Boolean>().Value();
  int errorCode = 0;

  void* results = pdf_document_search_all(handle, text.c_str(), caseSensitive, &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "Search failed: " + getErrorMessage(errorCode));
  }

  return WrapOwned(env, results, pdf_oxide_search_result_free);
}

Napi::Value PrepareSearch(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "invalid arguments: (handle)");
  }

  LOCK_DOC(info, handle);
  int errorCode = 0;

  pdf_document_prepare_search(handle, &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "prepareSearch failed: " + getErrorMessage(errorCode));
  }

  return env.Undefined();
}

Napi::Value ClearSearchIndex(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "invalid arguments: (handle)");
  }

  LOCK_DOC(info, handle);
  int errorCode = 0;

  pdf_document_clear_search_index(handle, &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "clearSearchIndex failed: " + getErrorMessage(errorCode));
  }

  return env.Undefined();
}

Napi::Value SearchResultCount(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "results must be an external pointer");
  }

  void* results = HandleOf(info[0]);
  int count = pdf_oxide_search_result_count(results);

  return Napi::Number::New(env, count);
}

// One match of a search result list as a plain object:
// { text, pageIndex, boundingBox: { x, y, width, height } }.
Napi::Value SearchResultGet(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments: (results, index)");
  }

  void* results = HandleOf(info[0]);
  int32_t index = info[1].As<Napi::Number>().Int32Value();
  int count = pdf_oxide_search_result_count(results);
  if (index < 0 || index >= count) {
    throw Napi::RangeError::New(env, "search result index out of range");
  }

  int errorCode = 0;
  char* text = pdf_oxide_search_result_get_text(results, index, &errorCode);
  if (errorCode != 0 || !text) {
    throw Napi::Error::New(env, "Failed to read search result: " + getErrorMessage(errorCode));
  }
  std::string textValue(text);
  free_string(text);

  errorCode = 0;
  int32_t page = pdf_oxide_search_result_get_page(results, index, &errorCode);
  if (errorCode != 0) {
    throw Napi::Error::New(env, "Failed to read search result: " + getErrorMessage(errorCode));
  }

  float x = 0, y = 0, width = 0, height = 0;
  errorCode = 0;
  pdf_oxide_search_result_get_bbox(results, index, &x, &y, &width, &height, &errorCode);
  if (errorCode != 0) {
    throw Napi::Error::New(env, "Failed to read search result: " + getErrorMessage(errorCode));
  }

  Napi::Object box = Napi::Object::New(env);
  box.Set("x", x);
  box.Set("y", y);
  box.Set("width", width);
  box.Set("height", height);
  Napi::Object out = Napi::Object::New(env);
  out.Set("text", textValue);
  out.Set("pageIndex", page);
  out.Set("boundingBox", box);
  return out;
}

Napi::Value SearchResultFree(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "results must be an external pointer");
  }

  void* results = TakeOwned(info[0]);
  if (results) pdf_oxide_search_result_free(results);

  return env.Undefined();
}

// ============================================================
// Rendering Operations
// ============================================================

Napi::Value RenderPage(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments: (document, pageIndex, [format])");
  }

  LOCK_DOC(info, document);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  // format: 0=PNG (default), 1=JPEG
  int32_t format = (info.Length() > 2 && info[2].IsNumber()) ? info[2].As<Napi::Number>().Int32Value() : 0;
  int errorCode = 0;

  void* image = pdf_render_page(document, pageIndex, format, &errorCode);

  if (errorCode != 0 || !image) {
    throw Napi::Error::New(env, "Failed to render page: " + getErrorMessage(errorCode));
  }

  return WrapOwned(env, image, pdf_rendered_image_free);
}

// RenderPageWithOptions exposes the full Rust `RenderOptions` surface
// (dpi, format, background RGBA, transparent background toggle,
// render_annotations, jpeg_quality). TS wrapper in src/index.ts turns
// the options object into these 11 positional args.
Napi::Value RenderPageWithOptions(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 11) {
    throw Napi::TypeError::New(
      env,
      "invalid arguments: (document, pageIndex, dpi, format, bgR, bgG, bgB, bgA, transparent, renderAnnotations, jpegQuality)");
  }
  LOCK_DOC(info, document);
  int32_t pageIndex   = info[1].As<Napi::Number>().Int32Value();
  int32_t dpi         = info[2].As<Napi::Number>().Int32Value();
  int32_t format      = info[3].As<Napi::Number>().Int32Value();
  float bgR           = info[4].As<Napi::Number>().FloatValue();
  float bgG           = info[5].As<Napi::Number>().FloatValue();
  float bgB           = info[6].As<Napi::Number>().FloatValue();
  float bgA           = info[7].As<Napi::Number>().FloatValue();
  int32_t transparent = info[8].As<Napi::Number>().Int32Value();
  int32_t renderAnns  = info[9].As<Napi::Number>().Int32Value();
  int32_t jpegQuality = info[10].As<Napi::Number>().Int32Value();

  // Optional 12th argument: the /Name of each optional-content group to
  // leave out (ISO 32000-1 §8.11).
  std::vector<std::string> layers;
  if (info.Length() > 11 && !info[11].IsUndefined() && !info[11].IsNull()) {
    if (!info[11].IsArray()) {
      throw Napi::TypeError::New(env, "excludeLayers must be an array of strings");
    }
    Napi::Array arr = info[11].As<Napi::Array>();
    for (uint32_t i = 0; i < arr.Length(); i++) {
      Napi::Value v = arr.Get(i);
      if (!v.IsString()) {
        throw Napi::TypeError::New(env, "excludeLayers must be an array of strings");
      }
      layers.push_back(v.As<Napi::String>().Utf8Value());
    }
  }
  std::vector<const char*> layerPtrs;
  for (const auto& l : layers) layerPtrs.push_back(l.c_str());

  int errorCode = 0;
  void* image = pdf_render_page_with_options_ex(
    document, pageIndex,
    dpi, format,
    bgR, bgG, bgB, bgA,
    transparent, renderAnns, jpegQuality,
    layerPtrs.empty() ? nullptr : layerPtrs.data(), layerPtrs.size(),
    &errorCode);
  if (errorCode != 0 || !image) {
    throw Napi::Error::New(env, "renderPageWithOptions failed: " + getErrorMessage(errorCode));
  }
  return WrapOwned(env, image, pdf_rendered_image_free);
}

Napi::Value RenderThumbnail(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 3 || !info[0].IsExternal() || !info[1].IsNumber() || !info[2].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments: (document, pageIndex, size, [format])");
  }

  LOCK_DOC(info, document);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int32_t size = info[2].As<Napi::Number>().Int32Value();
  int32_t format = (info.Length() > 3 && info[3].IsNumber()) ? info[3].As<Napi::Number>().Int32Value() : 0;
  int errorCode = 0;

  void* image = pdf_render_page_thumbnail(document, pageIndex, size, format, &errorCode);

  if (errorCode != 0 || !image) {
    throw Napi::Error::New(env, "Failed to render thumbnail: " + getErrorMessage(errorCode));
  }

  return WrapOwned(env, image, pdf_rendered_image_free);
}

Napi::Value FreeRenderedImage(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "image must be an external pointer");
  }

  void* image = TakeOwned(info[0]);
  if (image) pdf_rendered_image_free(image);

  return env.Undefined();
}

// ============================================================
// OCR Operations
// ============================================================

Napi::Value CreateOCREngine(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 3 || !info[0].IsString() || !info[1].IsString() || !info[2].IsString()) {
    throw Napi::TypeError::New(env, "invalid arguments: (detModelPath, recModelPath, dictPath)");
  }

  std::string detModelPath = info[0].As<Napi::String>().Utf8Value();
  std::string recModelPath = info[1].As<Napi::String>().Utf8Value();
  std::string dictPath = info[2].As<Napi::String>().Utf8Value();
  int errorCode = 0;

  void* engine = pdf_ocr_engine_create(detModelPath.c_str(), recModelPath.c_str(), dictPath.c_str(), &errorCode);

  if (errorCode != 0 || !engine) {
    throw Napi::Error::New(env, "Failed to create OCR engine: " + getErrorMessage(errorCode));
  }

  return WrapOwned(env, engine, pdf_ocr_engine_free);
}

Napi::Value FreeOCREngine(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "engine must be an external pointer");
  }

  void* engine = TakeOwned(info[0]);
  if (engine) pdf_ocr_engine_free(engine);

  return env.Undefined();
}

Napi::Value PageNeedsOCR(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments: (document, pageIndex)");
  }

  LOCK_DOC(info, document);
  int pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;

  bool needsOCR = pdf_ocr_page_needs_ocr(document, pageIndex, &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "Failed to check OCR needs: " + getErrorMessage(errorCode));
  }

  return Napi::Boolean::New(env, needsOCR);
}

Napi::Value OCRExtractText(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 3 || !info[0].IsExternal() || !info[1].IsNumber() || !info[2].IsExternal()) {
    throw Napi::TypeError::New(env, "invalid arguments: (document, pageIndex, engine)");
  }

  LOCK_DOC(info, document);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  void* engine = HandleOf(info[2]);
  int errorCode = 0;

  char* text = pdf_ocr_extract_text(document, pageIndex, engine, &errorCode);

  if (errorCode != 0 || !text) {
    throw Napi::Error::New(env, "OCR extraction failed: " + getErrorMessage(errorCode));
  }

  std::string result(text);
  free_string(text);

  return Napi::String::New(env, result);
}

// ============================================================
// Compliance Operations
// ============================================================

Napi::Value ValidatePdfA(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments: (document, level)");
  }

  LOCK_DOC(info, document);
  int32_t level = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;

  void* results = pdf_validate_pdf_a_level(document, level, &errorCode);

  if (errorCode != 0 || !results) {
    throw Napi::Error::New(env, "PDF/A validation failed: " + getErrorMessage(errorCode));
  }

  return WrapOwned(env, results, pdf_pdf_a_results_free);
}

Napi::Value PdfAIsCompliant(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "results must be an external pointer");
  }

  void* results = HandleOf(info[0]);
  int errorCode = 0;
  bool compliant = pdf_pdf_a_is_compliant(results, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));

  return Napi::Boolean::New(env, compliant);
}

Napi::Value PdfAGetReport(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "results must be an external pointer");
  }

  void* results = HandleOf(info[0]);
  int ec = 0;

  // Build a JSON report by iterating errors and warnings from the real FFI
  int errorCode = 0;
  bool compliant = pdf_pdf_a_is_compliant(results, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  int errCount = pdf_pdf_a_error_count(results);
  int warnCount = pdf_pdf_a_warning_count(results);

  // Construct a JSON string: {"compliant":bool,"errors":[...],"warnings":[...]}
  std::string json = "{\"compliant\":";
  json += compliant ? "true" : "false";
  json += ",\"errors\":[";
  for (int i = 0; i < errCount; i++) {
    char* msg = pdf_pdf_a_get_error(results, i, &ec);
    if (i > 0) json += ",";
    if (msg) {
      // Escape double quotes in the message
      std::string escaped;
      for (const char* p = msg; *p; ++p) {
        if (*p == '"') escaped += "\\\"";
        else if (*p == '\\') escaped += "\\\\";
        else if (*p == '\n') escaped += "\\n";
        else escaped += *p;
      }
      json += "\"" + escaped + "\"";
      free_string(msg);
    } else {
      json += "null";
    }
  }
  json += "],\"warnings\":[";
  // The warning texts (pdf_pdf_a_get_warning) are not read here yet; only the count
  json += "],\"warningCount\":";
  json += std::to_string(warnCount);
  json += "}";

  return Napi::String::New(env, json);
}

Napi::Value FreePdfAResults(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "results must be an external pointer");
  }

  void* results = TakeOwned(info[0]);
  if (results) pdf_pdf_a_results_free(results);

  return env.Undefined();
}

// ============================================================
// Signature Operations
// ============================================================

Napi::Value GetSignatureCount(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "document must be an external pointer");
  }

  LOCK_DOC(info, document);
  int errorCode = 0;

  int count = pdf_document_get_signature_count(document, &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "Failed to get signature count: " + getErrorMessage(errorCode));
  }

  return Napi::Number::New(env, count);
}

Napi::Value GetSignature(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments: (document, index)");
  }

  LOCK_DOC(info, document);
  int index = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;

  void* signature = pdf_document_get_signature(document, index, &errorCode);

  if (errorCode != 0 || !signature) {
    throw Napi::Error::New(env, "Failed to get signature: " + getErrorMessage(errorCode));
  }

  return WrapOwned(env, signature, pdf_signature_free);
}

Napi::Value SignatureVerify(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "signature must be an external pointer");
  }

  void* signature = HandleOf(info[0]);
  int errorCode = 0;

  int result = pdf_signature_verify(signature, &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "Signature verification failed: " + getErrorMessage(errorCode));
  }

  return Napi::Number::New(env, result);
}

Napi::Value SignatureVerifyDetached(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 2 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env,
      "expected (signature: external, pdfData: Buffer | Uint8Array)");
  }

  void* signature = HandleOf(info[0]);
  const uint8_t* data;
  size_t length;
  if (info[1].IsBuffer()) {
    auto buf = info[1].As<Napi::Buffer<uint8_t>>();
    data = buf.Data();
    length = buf.Length();
  } else if (info[1].IsTypedArray()) {
    auto arr = info[1].As<Napi::Uint8Array>();
    data = arr.Data();
    length = arr.ByteLength();
  } else {
    throw Napi::TypeError::New(env, "pdfData must be a Buffer or Uint8Array");
  }

  int errorCode = 0;
  int result = pdf_signature_verify_detached(signature, data, length, &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env,
      "Signature detached verification failed: " + getErrorMessage(errorCode));
  }

  return Napi::Number::New(env, result);
}

Napi::Value FreeSignature(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "signature must be an external pointer");
  }

  void* signature = TakeOwned(info[0]);
  if (signature) pdf_signature_free(signature);

  return env.Undefined();
}

// ============================================================
// Barcode Operations
// ============================================================

Napi::Value GenerateQRCode(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 2 || !info[0].IsString() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments: (data, errorCorrection)");
  }

  std::string data = info[0].As<Napi::String>().Utf8Value();
  QrErrorCorrectionLevel errorCorrection = (QrErrorCorrectionLevel)info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;

  void* barcode = pdf_generate_qr_code(data.c_str(), (int)errorCorrection, 300, &errorCode);

  if (errorCode != 0 || !barcode) {
    throw Napi::Error::New(env, "Failed to generate QR code: " + getErrorMessage(errorCode));
  }

  return WrapOwned(env, barcode, pdf_barcode_free);
}

Napi::Value GenerateBarcode(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsString()) {
    throw Napi::TypeError::New(env, "invalid arguments: (format, data)");
  }

  BarcodeFormat format = (BarcodeFormat)info[0].As<Napi::Number>().Int32Value();
  std::string data = info[1].As<Napi::String>().Utf8Value();
  int errorCode = 0;

  void* barcode = pdf_generate_barcode(data.c_str(), (int)format, 300, &errorCode);

  if (errorCode != 0 || !barcode) {
    throw Napi::Error::New(env, "Failed to generate barcode: " + getErrorMessage(errorCode));
  }

  return WrapOwned(env, barcode, pdf_barcode_free);
}

Napi::Value BarcodeGetSVG(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments: (barcode, size)");
  }

  void* barcode = HandleOf(info[0]);
  int size = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;

  char* svg = pdf_barcode_get_svg(barcode, size, &errorCode);

  if (errorCode != 0 || !svg) {
    throw Napi::Error::New(env, "Failed to get SVG: " + getErrorMessage(errorCode));
  }

  std::string result(svg);
  free_string(svg);

  return Napi::String::New(env, result);
}

Napi::Value FreeBarcode(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "barcode must be an external pointer");
  }

  void* barcode = TakeOwned(info[0]);
  if (barcode) pdf_barcode_free(barcode);

  return env.Undefined();
}

// ============================================================
// XFA Operations
// ============================================================

Napi::Value HasXFA(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "document must be an external pointer");
  }

  LOCK_DOC(info, document);
  return Napi::Boolean::New(env, pdf_document_has_xfa(document));
}



// ============================================================
// Document Editor Operations
// ============================================================

Napi::Value EditorOpen(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsString()) throw Napi::TypeError::New(env, "path must be a string");
  std::string path = info[0].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  void* handle = document_editor_open(path.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to open editor: " + getErrorMessage(errorCode));
  return WrapOwned(env, handle, document_editor_free);
}

Napi::Value EditorFree(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsExternal()) throw Napi::TypeError::New(env, "handle required");
  if (void* h = TakeOwned(info[0])) document_editor_free(h);
  return env.Undefined();
}

Napi::Value EditorSave(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2) throw Napi::TypeError::New(env, "Expected (handle, path)");
  void* handle = HandleOf(info[0]);
  std::string path = info[1].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  document_editor_save(handle, path.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to save: " + getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorGetPageCount(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  int errorCode = 0;
  int32_t count = document_editor_get_page_count(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, count);
}

Napi::Value EditorIsModified(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  return Napi::Boolean::New(env, document_editor_is_modified(handle));
}

Napi::Value EditorSetTitle(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  std::string val = info[1].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  document_editor_set_title(handle, val.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorSetAuthor(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  std::string val = info[1].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  document_editor_set_author(handle, val.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorDeletePage(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  document_editor_delete_page(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorMovePage(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  int32_t from = info[1].As<Napi::Number>().Int32Value();
  int32_t to = info[2].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  document_editor_move_page(handle, from, to, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorSetPageRotation(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  int32_t page = info[1].As<Napi::Number>().Int32Value();
  int32_t degrees = info[2].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  document_editor_set_page_rotation(handle, page, degrees, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorAllowInvalidatingSignatures(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  bool allow = info[1].As<Napi::Boolean>().Value();
  int errorCode = 0;
  document_editor_allow_invalidating_signatures(handle, allow, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorAllowChangesCertificationForbids(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  bool allow = info[1].As<Napi::Boolean>().Value();
  int errorCode = 0;
  document_editor_allow_changes_certification_forbids(handle, allow, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorMergeFrom(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  std::string path = info[1].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  document_editor_merge_from(handle, path.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorFlattenForms(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  int errorCode = 0;
  document_editor_flatten_forms(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorFlattenWarnings(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  const void* handle = HandleOf(info[0]);
  int32_t count = document_editor_flatten_warnings_count(handle);
  auto arr = Napi::Array::New(env, count > 0 ? static_cast<size_t>(count) : 0);
  for (int32_t i = 0; i < count; i++) {
    int errorCode = 0;
    char* ptr = document_editor_flatten_warning(handle, i, &errorCode);
    if (ptr) {
      arr.Set(static_cast<uint32_t>(i), Napi::String::New(env, ptr));
      free_string(ptr);
    }
  }
  return arr;
}

Napi::Value EditorFlattenAnnotations(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  int errorCode = 0;
  document_editor_flatten_all_annotations(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

// ============================================================
// Form Fields
// ============================================================

Napi::Value GetFormFields(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, docHandle);
  int errorCode = 0;
  void* fields = pdf_document_get_form_fields(docHandle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!fields) return Napi::Array::New(env, 0);

  // One native call for the whole list; the strings are borrowed from it.
  int32_t count = 0;
  const PdfOxideFormFieldRecord* recs = ListRecords(env, fields, pdf_oxide_form_field_list_records,
                                                    pdf_oxide_form_field_list_free, &count);
  KEY(name); KEY(type); KEY(value); KEY(readonly); KEY(required);
  Napi::Array result = Napi::Array::New(env, count);
  for (int32_t i = 0; i < count; i++) {
    const PdfOxideFormFieldRecord& r = recs[i];
    Napi::Object field = Napi::Object::New(env);
    field.Set(k_name, BorrowedString(env, r.name));
    field.Set(k_type, BorrowedString(env, r.field_type));
    field.Set(k_value, BorrowedString(env, r.value));
    field.Set(k_readonly, Napi::Boolean::New(env, r.readonly != 0));
    field.Set(k_required, Napi::Boolean::New(env, r.required != 0));
    result.Set(i, field);
  }
  pdf_oxide_form_field_list_free(fields);
  return result;
}

// ============================================================
// Advanced Text Extraction
// ============================================================

Napi::Value ExtractWords(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  void* words = pdf_document_extract_words(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!words) return Napi::Array::New(env, 0);

  int32_t count = 0;
  const PdfOxideWordRecord* recs = ListRecords(env, words, pdf_oxide_word_list_records,
                                               pdf_oxide_word_list_free, &count);
  KEY(text); KEY(x); KEY(y); KEY(width); KEY(height); KEY(fontName); KEY(fontSize);
  KEY(isBold); KEY(sequence); KEY(rotationDegrees);
  Napi::Array result = Napi::Array::New(env, count);
  for (int32_t i = 0; i < count; i++) {
    const PdfOxideWordRecord& r = recs[i];
    Napi::Object word = Napi::Object::New(env);
    word.Set(k_text, BorrowedString(env, r.text));
    word.Set(k_x, Napi::Number::New(env, r.x));
    word.Set(k_y, Napi::Number::New(env, r.y));
    word.Set(k_width, Napi::Number::New(env, r.width));
    word.Set(k_height, Napi::Number::New(env, r.height));
    word.Set(k_fontName, BorrowedString(env, r.font_name));
    word.Set(k_fontSize, Napi::Number::New(env, r.font_size));
    word.Set(k_isBold, Napi::Boolean::New(env, r.is_bold != 0));
    word.Set(k_sequence, Napi::Number::New(env, static_cast<double>(r.sequence)));
    word.Set(k_rotationDegrees, Napi::Number::New(env, r.rotation_degrees));
    result.Set(i, word);
  }
  pdf_oxide_word_list_free(words);
  return result;
}

// One record per character of a page: its code point, box, font and whether the
// library inserted it (the space at a TJ word gap) rather than the content stream.
// What the addon keeps per N-API environment (the main thread's and each
// worker's): set as the environment's instance data on first use and freed
// with it, so environments never share or free each other's references.
struct AddonData {
  Napi::FunctionReference charFactory;
};

static AddonData* GetAddonData(Napi::Env env) {
  void* data = nullptr;
  if (napi_get_instance_data(env, &data) == napi_ok && data != nullptr) {
    return static_cast<AddonData*>(data);
  }
  AddonData* fresh = new AddonData();
  napi_status st = napi_set_instance_data(
      env, fresh,
      [](napi_env, void* d, void*) { delete static_cast<AddonData*>(d); },
      nullptr);
  if (st != napi_ok) {
    delete fresh;
    throw Napi::Error::New(env, "the addon's per-environment data could not be kept");
  }
  return fresh;
}

// The function that builds one character object of extractChars from its
// values, compiled once per environment and kept in its AddonData.
static Napi::Function CharFactory(Napi::Env env) {
  AddonData* data = GetAddonData(env);
  if (!data->charFactory.IsEmpty()) return data->charFactory.Value();
  Napi::String source = Napi::String::New(env,
    "(function (character, x, y, width, height, fontName, fontSize, synthetic, ascent, descent,"
    " renderedAdvance, sequence, hasMatrix, m0, m1, m2, m3, m4, m5, fontAscent, fontDescent,"
    " c0, c1, c2, hasStroke, s0, s1, s2, renderMode) {"
    " return { character, x, y, width, height, fontName, fontSize, synthetic, ascent, descent,"
    " renderedAdvance, sequence, matrix: hasMatrix ? [m0, m1, m2, m3, m4, m5] : null,"
    " fontAscent, fontDescent, color: [c0, c1, c2],"
    " strokeColor: hasStroke ? [s0, s1, s2] : null, renderMode }; })");
  napi_value fn;
  if (napi_run_script(env, source, &fn) != napi_ok) {
    throw Napi::Error::New(env, "extractChars: the character factory did not compile");
  }
  data->charFactory = Napi::Persistent(Napi::Function(env, fn));
  return data->charFactory.Value();
}

Napi::Value ExtractChars(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  // The reading order (the C ABI's PDF_READING_ORDER_* value); top to
  // bottom when not given.
  int32_t order = info.Length() > 2 && info[2].IsNumber() ? info[2].As<Napi::Number>().Int32Value() : 0;
  int errorCode = 0;
  void* chars = pdf_document_extract_chars_with_reading_order(handle, pageIndex, order, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!chars) return Napi::Array::New(env, 0);

  int32_t count = 0;
  const PdfOxideCharRecord* recs = ListRecords(env, chars, pdf_oxide_char_list_records,
                                               pdf_oxide_char_list_free, &count);
  // A page has thousands of characters of 18 fields: setting each field
  // with its own N-API call made V8 grow every object one property at a
  // time. A small JS function builds each character from its values as one
  // object literal, every object of one shape, the keys in the same order.
  Napi::Function make = CharFactory(env);
  Napi::Array result = Napi::Array::New(env, count);
  napi_value args[32];
  // The font name of consecutive characters is mostly the same: build its
  // string once per run of one font.
  const char* lastFontPtr = nullptr;
  size_t lastFontLen = 0;
  Napi::Value fontName = env.Null();
  for (int32_t i = 0; i < count; i++) {
    const PdfOxideCharRecord& r = recs[i];
    if (i == 0 || r.font_name.ptr != lastFontPtr || r.font_name.len != lastFontLen) {
      fontName = BorrowedString(env, r.font_name);
      lastFontPtr = r.font_name.ptr;
      lastFontLen = r.font_name.len;
    }
    int k = 0;
    args[k++] = Napi::Number::New(env, r.character);
    args[k++] = Napi::Number::New(env, r.x);
    args[k++] = Napi::Number::New(env, r.y);
    args[k++] = Napi::Number::New(env, r.width);
    args[k++] = Napi::Number::New(env, r.height);
    args[k++] = fontName;
    args[k++] = Napi::Number::New(env, r.font_size);
    args[k++] = Napi::Boolean::New(env, r.synthetic != 0);
    args[k++] = Napi::Number::New(env, r.ascent);
    args[k++] = Napi::Number::New(env, r.descent);
    args[k++] = Napi::Number::New(env, r.rendered_advance);
    args[k++] = Napi::Number::New(env, static_cast<double>(r.sequence));
    args[k++] = Napi::Boolean::New(env, r.has_matrix != 0);
    for (int m = 0; m < 6; m++) args[k++] = Napi::Number::New(env, r.matrix[m]);
    args[k++] = r.has_font_ascent ? Napi::Number::New(env, r.font_ascent) : env.Null();
    args[k++] = r.has_font_descent ? Napi::Number::New(env, r.font_descent) : env.Null();
    for (int m = 0; m < 3; m++) args[k++] = Napi::Number::New(env, r.color[m]);
    args[k++] = Napi::Boolean::New(env, r.has_stroke_color != 0);
    for (int m = 0; m < 3; m++) args[k++] = Napi::Number::New(env, r.stroke_color[m]);
    args[k++] = Napi::Number::New(env, r.render_mode);
    napi_value ch;
    napi_status st = napi_call_function(env, env.Undefined(), make, k, args, &ch);
    if (st != napi_ok) {
      pdf_oxide_char_list_free(chars);
      throw Napi::Error::New(env, "extractChars: building a character failed");
    }
    result.Set(i, Napi::Value(env, ch));
  }
  pdf_oxide_char_list_free(chars);
  return result;
}

Napi::Value ExtractTextLines(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  void* lines = pdf_document_extract_text_lines(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!lines) return Napi::Array::New(env, 0);

  int32_t count = 0;
  const PdfOxideLineRecord* recs = ListRecords(env, lines, pdf_oxide_line_list_records,
                                               pdf_oxide_line_list_free, &count);
  KEY(text); KEY(x); KEY(y); KEY(width); KEY(height); KEY(wordCount);
  Napi::Array result = Napi::Array::New(env, count);
  for (int32_t i = 0; i < count; i++) {
    const PdfOxideLineRecord& r = recs[i];
    Napi::Object line = Napi::Object::New(env);
    line.Set(k_text, BorrowedString(env, r.text));
    line.Set(k_x, Napi::Number::New(env, r.x));
    line.Set(k_y, Napi::Number::New(env, r.y));
    line.Set(k_width, Napi::Number::New(env, r.width));
    line.Set(k_height, Napi::Number::New(env, r.height));
    line.Set(k_wordCount, Napi::Number::New(env, r.word_count));
    result.Set(i, line);
  }
  pdf_oxide_line_list_free(lines);
  return result;
}

Napi::Value ExtractTables(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  void* tables = pdf_document_extract_tables(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!tables) return Napi::Array::New(env, 0);
  return TablesToArray(env, tables);
}

// ============================================================
// Full Document Conversion + Properties
// ============================================================

Napi::Value ExtractAllText(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int errorCode = 0;
  char* text = pdf_document_extract_all_text(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return TakeString(env, text, "");
}

Napi::Value ToHtmlAll(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int errorCode = 0;
  char* text = pdf_document_to_html_all(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return TakeString(env, text, "");
}

Napi::Value ToPlainTextAll(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int errorCode = 0;
  char* text = pdf_document_to_plain_text_all(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return TakeString(env, text, "");
}

Napi::Value ToDocxBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  size_t outLen = 0;
  int errorCode = 0;
  uint8_t* data = pdf_document_to_docx(handle, &outLen, &errorCode);
  if (errorCode != 0) {
    if (data) free_bytes(data);
    throw Napi::Error::New(env, "Failed to convert to DOCX: " + getErrorMessage(errorCode));
  }
  if (!data || outLen == 0) {
    if (data) free_bytes(data);
    return Napi::Buffer<uint8_t>::New(env, 0);
  }
  return TakeBytes(env, data, outLen);
}

Napi::Value ToPptxBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  size_t outLen = 0;
  int errorCode = 0;
  uint8_t* data = pdf_document_to_pptx(handle, &outLen, &errorCode);
  if (errorCode != 0) {
    if (data) free_bytes(data);
    throw Napi::Error::New(env, "Failed to convert to PPTX: " + getErrorMessage(errorCode));
  }
  if (!data || outLen == 0) {
    if (data) free_bytes(data);
    return Napi::Buffer<uint8_t>::New(env, 0);
  }
  return TakeBytes(env, data, outLen);
}

Napi::Value ToXlsxBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  size_t outLen = 0;
  int errorCode = 0;
  uint8_t* data = pdf_document_to_xlsx(handle, &outLen, &errorCode);
  if (errorCode != 0) {
    if (data) free_bytes(data);
    throw Napi::Error::New(env, "Failed to convert to XLSX: " + getErrorMessage(errorCode));
  }
  if (!data || outLen == 0) {
    if (data) free_bytes(data);
    return Napi::Buffer<uint8_t>::New(env, 0);
  }
  return TakeBytes(env, data, outLen);
}

Napi::Value OpenFromDocxBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1) {
    throw Napi::TypeError::New(env, "Expected a Buffer or Uint8Array argument");
  }
  const uint8_t* data;
  size_t length;
  if (info[0].IsBuffer()) {
    auto buf = info[0].As<Napi::Buffer<uint8_t>>();
    data = buf.Data();
    length = buf.Length();
  } else if (info[0].IsTypedArray()) {
    auto typed_arr = info[0].As<Napi::TypedArray>();
    if (typed_arr.TypedArrayType() != napi_uint8_array) {
      throw Napi::TypeError::New(env, "Argument must be a Buffer or Uint8Array");
    }
    auto arr = info[0].As<Napi::Uint8Array>();
    data = arr.Data();
    length = arr.ByteLength();
  } else {
    throw Napi::TypeError::New(env, "Argument must be a Buffer or Uint8Array");
  }
  if (length == 0) {
    throw Napi::Error::New(env, "Buffer must not be empty");
  }
  int errorCode = 0;
  void* handle = pdf_document_open_from_docx_bytes(data, length, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to open from DOCX: " + getErrorMessage(errorCode));
  if (!handle) throw Napi::Error::New(env, "Failed to open from DOCX: null handle");
  auto* wrapper = new DocumentWrapper(handle);
  return Napi::External<DocumentWrapper>::New(env, wrapper,
    [](Napi::Env, DocumentWrapper* w) { delete w; });
}

Napi::Value OpenFromPptxBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1) {
    throw Napi::TypeError::New(env, "Expected a Buffer or Uint8Array argument");
  }
  const uint8_t* data;
  size_t length;
  if (info[0].IsBuffer()) {
    auto buf = info[0].As<Napi::Buffer<uint8_t>>();
    data = buf.Data();
    length = buf.Length();
  } else if (info[0].IsTypedArray()) {
    auto typed_arr = info[0].As<Napi::TypedArray>();
    if (typed_arr.TypedArrayType() != napi_uint8_array) {
      throw Napi::TypeError::New(env, "Argument must be a Buffer or Uint8Array");
    }
    auto arr = info[0].As<Napi::Uint8Array>();
    data = arr.Data();
    length = arr.ByteLength();
  } else {
    throw Napi::TypeError::New(env, "Argument must be a Buffer or Uint8Array");
  }
  if (length == 0) {
    throw Napi::Error::New(env, "Buffer must not be empty");
  }
  int errorCode = 0;
  void* handle = pdf_document_open_from_pptx_bytes(data, length, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to open from PPTX: " + getErrorMessage(errorCode));
  if (!handle) throw Napi::Error::New(env, "Failed to open from PPTX: null handle");
  auto* wrapper = new DocumentWrapper(handle);
  return Napi::External<DocumentWrapper>::New(env, wrapper,
    [](Napi::Env, DocumentWrapper* w) { delete w; });
}

Napi::Value OpenFromXlsxBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1) {
    throw Napi::TypeError::New(env, "Expected a Buffer or Uint8Array argument");
  }
  const uint8_t* data;
  size_t length;
  if (info[0].IsBuffer()) {
    auto buf = info[0].As<Napi::Buffer<uint8_t>>();
    data = buf.Data();
    length = buf.Length();
  } else if (info[0].IsTypedArray()) {
    auto typed_arr = info[0].As<Napi::TypedArray>();
    if (typed_arr.TypedArrayType() != napi_uint8_array) {
      throw Napi::TypeError::New(env, "Argument must be a Buffer or Uint8Array");
    }
    auto arr = info[0].As<Napi::Uint8Array>();
    data = arr.Data();
    length = arr.ByteLength();
  } else {
    throw Napi::TypeError::New(env, "Argument must be a Buffer or Uint8Array");
  }
  if (length == 0) {
    throw Napi::Error::New(env, "Buffer must not be empty");
  }
  int errorCode = 0;
  void* handle = pdf_document_open_from_xlsx_bytes(data, length, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to open from XLSX: " + getErrorMessage(errorCode));
  if (!handle) throw Napi::Error::New(env, "Failed to open from XLSX: null handle");
  auto* wrapper = new DocumentWrapper(handle);
  return Napi::External<DocumentWrapper>::New(env, wrapper,
    [](Napi::Env, DocumentWrapper* w) { delete w; });
}

Napi::Value IsEncrypted(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  return Napi::Boolean::New(env, pdf_document_is_encrypted(handle));
}

Napi::Value GetPageLabels(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int errorCode = 0;
  char* text = pdf_document_get_page_labels(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return TakeString(env, text, "");
}

// One string the C ABI returns for a document read: thrown on failure, freed
// after copying.
static Napi::Value TakeDocString(Napi::Env env, char* text, int errorCode, const char* what) {
  if (errorCode != 0 || !text) {
    if (text) free_string(text);
    throw Napi::Error::New(env, std::string(what) + ": " + getErrorMessage(errorCode));
  }
  return TakeString(env, text, "");
}

// A page's text with the text-extraction options as a JSON string.
Napi::Value ExtractTextWithOptions(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 3 || !info[0].IsExternal() || !info[1].IsNumber() || !info[2].IsString()) {
    throw Napi::TypeError::New(env, "Expected (document, pageIndex, optionsJson)");
  }
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  std::string options = info[2].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  char* text = pdf_document_extract_text_with_options(handle, pageIndex, options.c_str(), &errorCode);
  return TakeDocString(env, text, errorCode, "Failed to extract text");
}

// A page's structured extraction as the C ABI's JSON string.
Napi::Value ExtractStructuredJson(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "Expected (document, pageIndex)");
  }
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  char* text = pdf_document_extract_structured_to_json(handle, pageIndex, &errorCode);
  return TakeDocString(env, text, errorCode, "Failed to extract structured content");
}

// The document's optional-content layer names as a JSON array string.
Napi::Value GetLayersJson(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "Expected (document)");
  }
  LOCK_DOC(info, handle);
  int errorCode = 0;
  char* text = pdf_document_get_layers_json(handle, &errorCode);
  return TakeDocString(env, text, errorCode, "Failed to read layers");
}

// The ink names a page uses as a JSON array string.
Napi::Value GetPageInksJson(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env, "Expected (document, pageIndex)");
  }
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  char* text = pdf_document_get_page_inks_json(handle, pageIndex, &errorCode);
  return TakeDocString(env, text, errorCode, "Failed to read page inks");
}

Napi::Value GetXmpMetadata(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int errorCode = 0;
  char* text = pdf_document_get_xmp_metadata(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return TakeString(env, text, "");
}

// Document information dictionary (/Info) as the C ABI's JSON object; the
// TypeScript layer parses it into a record.
Napi::Value GetDocumentInfoJson(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int errorCode = 0;
  char* text = pdf_document_get_info_json(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return TakeString(env, text, "");
}

// The catalog's viewer settings and /OpenAction as the C ABI's JSON; the
// TypeScript layer parses them.
Napi::Value GetViewerSettingsJson(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int errorCode = 0;
  char* text = pdf_document_get_viewer_settings(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return TakeString(env, text, "");
}

Napi::Value GetOpenActionJson(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int errorCode = 0;
  char* text = pdf_document_get_open_action(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return TakeString(env, text, "");
}

// One read of pdf_document_read_json: (document, name, pageIndex, arg|null)
// -> the JSON text; the TypeScript layer parses it.
Napi::Value ReadJson(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 4 || !info[1].IsString() || !info[2].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments: (document, name, pageIndex, arg)");
  }
  LOCK_DOC(info, handle);
  std::string name = info[1].As<Napi::String>().Utf8Value();
  int32_t pageIndex = info[2].As<Napi::Number>().Int32Value();
  bool hasArg = info[3].IsString();
  std::string arg = hasArg ? info[3].As<Napi::String>().Utf8Value() : std::string();
  int errorCode = 0;
  char* text = pdf_document_read_json(handle, name.c_str(), pageIndex, hasArg ? arg.c_str() : nullptr, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return TakeString(env, text, "null");
}

// One _with_options conversion: (document, kind 0 Markdown | 1 HTML | 2
// plain text, pageIndex, optionsJson, all). With `all` every page is
// converted and pageIndex is unused; without it a negative page reaches the
// C ABI, which refuses it.
Napi::Value ConvertWithOptions(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 5 || !info[1].IsNumber() || !info[2].IsNumber() || !info[3].IsString() ||
      !info[4].IsBoolean()) {
    throw Napi::TypeError::New(env, "invalid arguments: (document, kind, pageIndex, optionsJson, all)");
  }
  LOCK_DOC(info, handle);
  int32_t kind = info[1].As<Napi::Number>().Int32Value();
  int32_t pageIndex = info[2].As<Napi::Number>().Int32Value();
  std::string opts = info[3].As<Napi::String>().Utf8Value();
  bool all = info[4].As<Napi::Boolean>().Value();
  int errorCode = 0;
  char* text = nullptr;
  if (!all) {
    if (kind == 0) text = pdf_document_to_markdown_with_options(handle, pageIndex, opts.c_str(), &errorCode);
    else if (kind == 1) text = pdf_document_to_html_with_options(handle, pageIndex, opts.c_str(), &errorCode);
    else text = pdf_document_to_plain_text_with_options(handle, pageIndex, opts.c_str(), &errorCode);
  } else {
    if (kind == 0) text = pdf_document_to_markdown_all_with_options(handle, opts.c_str(), &errorCode);
    else if (kind == 1) text = pdf_document_to_html_all_with_options(handle, opts.c_str(), &errorCode);
    else text = pdf_document_to_plain_text_all_with_options(handle, opts.c_str(), &errorCode);
  }
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return TakeString(env, text, "");
}

Napi::Value GetOutline(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int errorCode = 0;
  char* text = pdf_document_get_outline(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return TakeString(env, text, "");
}

// plan a bookmark split. arg[1] = options JSON string
// ({}-tolerant); returns the segment-array JSON string. Mirrors
// GetOutline; errors are surfaced (the C ABI sets error_code).
Napi::Value PlanSplitByBookmarks(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  std::string optsJson =
      (info.Length() > 1 && info[1].IsString())
          ? info[1].As<Napi::String>().Utf8Value()
          : std::string("{}");
  int errorCode = 0;
  char* text =
      pdf_document_plan_split_by_bookmarks(handle, optsJson.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return TakeString(env, text, "");
}

// ============================================================
// Signature Operations (comprehensive)
// ============================================================
// Note: GetSignatureCount is defined earlier (around line 1069); this block
// provides only the extended signature accessors.

Napi::Value GetSignatureInfo(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int index = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  void* sig = pdf_document_get_signature(handle, index, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!sig) return env.Null();

  Napi::Object result = Napi::Object::New(env);

  char* signer = pdf_signature_get_signer_name(sig, &errorCode);
  result.Set("signerName", signer ? Napi::String::New(env, signer) : env.Null());
  if (signer) free_string(signer);

  result.Set("signingTime", Napi::Number::New(env, (double)pdf_signature_get_signing_time(sig, &errorCode)));

  char* reason = pdf_signature_get_signing_reason(sig, &errorCode);
  result.Set("reason", reason ? Napi::String::New(env, reason) : env.Null());
  if (reason) free_string(reason);

  char* location = pdf_signature_get_signing_location(sig, &errorCode);
  result.Set("location", location ? Napi::String::New(env, location) : env.Null());
  if (location) free_string(location);

  int verifyResult = pdf_signature_verify(sig, &errorCode);
  result.Set("verifyResult", Napi::Number::New(env, verifyResult));

  // Certificate info
  void* cert = pdf_signature_get_certificate(sig, &errorCode);
  if (cert) {
    Napi::Object certObj = Napi::Object::New(env);
    char* subject = pdf_certificate_get_subject(cert, &errorCode);
    certObj.Set("subject", subject ? Napi::String::New(env, subject) : env.Null());
    if (subject) free_string(subject);

    char* issuer = pdf_certificate_get_issuer(cert, &errorCode);
    certObj.Set("issuer", issuer ? Napi::String::New(env, issuer) : env.Null());
    if (issuer) free_string(issuer);

    char* serial = pdf_certificate_get_serial(cert, &errorCode);
    certObj.Set("serial", serial ? Napi::String::New(env, serial) : env.Null());
    if (serial) free_string(serial);

    certObj.Set("isValid", Napi::Number::New(env, pdf_certificate_is_valid(cert, &errorCode)));
    result.Set("certificate", certObj);
    pdf_certificate_free(cert);
  } else {
    result.Set("certificate", env.Null());
  }

  pdf_signature_free(sig);
  return result;
}

Napi::Value VerifyAllSignatures(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int errorCode = 0;
  int result = pdf_document_verify_all_signatures(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, result);
}

// ============================================================
// Detailed Annotation Accessors
// ============================================================

Napi::Value GetAnnotationsDetailed(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  void* annotations = pdf_document_get_page_annotations(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!annotations) return Napi::Array::New(env, 0);

  int32_t count = pdf_oxide_search_result_count(annotations);
  // Use annotation-specific count
  // The annotation list uses pdf_oxide_annotation_count but was wired to searchResultCount in Init
  // Let's just use the actual count from the annotation_count extern (already declared above as pdf_oxide_search_result_count)

  Napi::Array result = Napi::Array::New(env, count);
  for (int32_t i = 0; i < count; i++) {
    Napi::Object ann = Napi::Object::New(env);

    // Basic properties (already available)
    char* type = pdf_oxide_annotation_get_subtype(annotations, i, &errorCode);
    ann.Set("subtype", type ? Napi::String::New(env, type) : env.Null());
    if (type) free_string(type);

    char* author = pdf_oxide_annotation_get_author(annotations, i, &errorCode);
    ann.Set("author", author ? Napi::String::New(env, author) : env.Null());
    if (author) free_string(author);

    ann.Set("creationDate", Napi::Number::New(env, (double)pdf_oxide_annotation_get_creation_date(annotations, i, &errorCode)));
    ann.Set("modificationDate", Napi::Number::New(env, (double)pdf_oxide_annotation_get_modification_date(annotations, i, &errorCode)));
    ann.Set("borderWidth", Napi::Number::New(env, pdf_oxide_annotation_get_border_width(annotations, i, &errorCode)));
    ann.Set("color", Napi::Number::New(env, pdf_oxide_annotation_get_color(annotations, i, &errorCode)));
    ann.Set("isHidden", Napi::Boolean::New(env, pdf_oxide_annotation_is_hidden(annotations, i, &errorCode)));
    ann.Set("isPrintable", Napi::Boolean::New(env, pdf_oxide_annotation_is_printable(annotations, i, &errorCode)));
    ann.Set("isReadOnly", Napi::Boolean::New(env, pdf_oxide_annotation_is_read_only(annotations, i, &errorCode)));
    ann.Set("isDeleted", Napi::Boolean::New(env, pdf_oxide_annotation_is_marked_deleted(annotations, i, &errorCode)));

    result.Set(i, ann);
  }
  // Note: annotations handle lifetime managed by caller (already freed in existing flow)
  return result;
}

// ============================================================
// Rendering variants
// ============================================================

Napi::Value EstimateRenderTime(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  int ms = pdf_estimate_render_time(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, ms);
}

Napi::Value RenderPageZoom(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int pageIndex = info[1].As<Napi::Number>().Int32Value();
  float zoom = info[2].As<Napi::Number>().FloatValue();
  int format = info.Length() > 3 ? info[3].As<Napi::Number>().Int32Value() : 0;
  int errorCode = 0;
  void* image = pdf_render_page_zoom(handle, pageIndex, zoom, format, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!image) throw Napi::Error::New(env, "Rendering failed");
  return WrapOwned(env, image, pdf_rendered_image_free);
}

// Render a page to fit inside a target pixel bounding box (preserving
// aspect ratio). Picks the largest DPI such that both rendered
// dimensions are ≤ the target box. Issue an earlier report.
Napi::Value RenderPageFit(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 4 || !info[0].IsExternal() || !info[1].IsNumber()
      || !info[2].IsNumber() || !info[3].IsNumber()
      || (info.Length() > 4 && !info[4].IsNumber())) {
    throw Napi::TypeError::New(env,
        "renderPageFit(handle, pageIndex, width, height [, format]) — wrong arity or types");
  }
  LOCK_DOC(info, handle);
  int pageIndex = info[1].As<Napi::Number>().Int32Value();
  int width = info[2].As<Napi::Number>().Int32Value();
  int height = info[3].As<Napi::Number>().Int32Value();
  int format = info.Length() > 4 ? info[4].As<Napi::Number>().Int32Value() : 0;
  int errorCode = 0;
  void* image = pdf_render_page_fit(handle, pageIndex, width, height, format, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!image) throw Napi::Error::New(env, "Rendering failed");
  return WrapOwned(env, image, pdf_rendered_image_free);
}

// RenderPageRaw — returns { imgHandle, width, height } for raw RGBA pixel access.
// Callers must call freeRenderedImage(imgHandle) and pdfGetRenderedImageData(imgHandle)
// to retrieve and release the pixel buffer (same lifecycle as other render handles).
Napi::Value RenderPageRaw(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsExternal() || !info[1].IsNumber()) {
    throw Napi::TypeError::New(env,
        "renderPageRaw(handle, pageIndex [, dpi]) — wrong arity or types");
  }
  LOCK_DOC(info, handle);
  int pageIndex = info[1].As<Napi::Number>().Int32Value();
  int dpi = info.Length() > 2 ? info[2].As<Napi::Number>().Int32Value() : 150;
  int errorCode = 0;
  int32_t outWidth = 0, outHeight = 0;
  void* image = pdf_render_page_raw(handle, pageIndex, dpi, &outWidth, &outHeight, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!image) throw Napi::Error::New(env, "RenderPageRaw failed");
  Napi::Object result = Napi::Object::New(env);
  result.Set("imgHandle", WrapOwned(env, image, pdf_rendered_image_free));
  result.Set("width", Napi::Number::New(env, outWidth));
  result.Set("height", Napi::Number::New(env, outHeight));
  return result;
}

Napi::Value SaveRenderedImage(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* image = HandleOf(info[0]);
  std::string path = info[1].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  pdf_save_rendered_image(image, path.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value RenderedImageWidth(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* image = HandleOf(info[0]);
  int errorCode = 0;
  int width = pdf_get_rendered_image_width(image, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to get image width: " + getErrorMessage(errorCode));
  return Napi::Number::New(env, width);
}

Napi::Value RenderedImageHeight(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* image = HandleOf(info[0]);
  int errorCode = 0;
  int height = pdf_get_rendered_image_height(image, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to get image height: " + getErrorMessage(errorCode));
  return Napi::Number::New(env, height);
}

// ============================================================
// OpenFromBuffer - open PDF from Buffer/Uint8Array
// ============================================================

Napi::Value OpenFromBuffer(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1) {
    throw Napi::TypeError::New(env, "Expected a Buffer or Uint8Array argument");
  }

  const uint8_t* data;
  size_t length;

  if (info[0].IsBuffer()) {
    auto buf = info[0].As<Napi::Buffer<uint8_t>>();
    data = buf.Data();
    length = buf.Length();
  } else if (info[0].IsTypedArray()) {
    auto arr = info[0].As<Napi::Uint8Array>();
    data = arr.Data();
    length = arr.ByteLength();
  } else {
    throw Napi::TypeError::New(env, "Argument must be a Buffer or Uint8Array");
  }

  if (length == 0) {
    throw Napi::Error::New(env, "Buffer must not be empty");
  }

  int errorCode = 0;
  void* handle = pdf_document_open_from_bytes(data, length, &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "Failed to open document from buffer: " + getErrorMessage(errorCode));
  }

  if (!handle) {
    throw Napi::Error::New(env, "Failed to open document from buffer: internal error");
  }

  auto* wrapper = new DocumentWrapper(handle);
  return Napi::External<DocumentWrapper>::New(env, wrapper,
    [](Napi::Env, DocumentWrapper* w) { delete w; });
}

// ============================================================
// OpenWithPassword - open password-protected PDF
// ============================================================

Napi::Value OpenWithPassword(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 2 || !info[0].IsString() || !info[1].IsString()) {
    throw Napi::TypeError::New(env, "Expected (path: string, password: string)");
  }

  std::string path = info[0].As<Napi::String>().Utf8Value();
  std::string password = info[1].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  void* handle = pdf_document_open_with_password(path.c_str(), password.c_str(), &errorCode);

  if (errorCode != 0) {
    throw Napi::Error::New(env, "Failed to open document: " + getErrorMessage(errorCode));
  }

  if (!handle) {
    throw Napi::Error::New(env, "Failed to open document: internal error");
  }

  auto* wrapper = new DocumentWrapper(handle);
  return Napi::External<DocumentWrapper>::New(env, wrapper,
    [](Napi::Env, DocumentWrapper* w) { delete w; });
}

// ============================================================
// Logging control
// ============================================================

Napi::Value SetLogLevel(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsNumber()) {
    throw Napi::TypeError::New(env, "level must be a number (0=Off, 1=Error, 2=Warn, 3=Info, 4=Debug, 5=Trace)");
  }

  int level = info[0].As<Napi::Number>().Int32Value();
  pdf_oxide_set_log_level(level);

  return env.Undefined();
}

Napi::Value GetLogLevel(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return Napi::Number::New(env, pdf_oxide_get_log_level());
}

// OCR model provisioning — build-time / first-run prefetch of
// the shared detector + per-language recognition model & dict.
Napi::Value PrefetchModels(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  std::string csv;
  if (info.Length() >= 1 && info[0].IsArray()) {
    Napi::Array langs = info[0].As<Napi::Array>();
    for (uint32_t i = 0; i < langs.Length(); ++i) {
      if (i > 0) csv += ",";
      csv += langs.Get(i).ToString().Utf8Value();
    }
  }
  int errorCode = 0;
  char* s = pdf_oxide_prefetch_models(csv.c_str(), &errorCode);
  if (errorCode != 0) {
    throw Napi::Error::New(env, "prefetchModels failed: " + getErrorMessage(errorCode));
  }
  if (!s) {
    throw Napi::Error::New(env, "prefetchModels failed: returned null");
  }
  std::string result(s);
  free_string(s);
  return Napi::String::New(env, result);
}

Napi::Value ModelManifest(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  char* s = pdf_oxide_model_manifest();
  if (!s) {
    throw Napi::Error::New(env, "modelManifest failed: returned null");
  }
  std::string result(s);
  free_string(s);
  return Napi::String::New(env, result);
}

Napi::Value PrefetchAvailable(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return Napi::Boolean::New(env, pdf_oxide_prefetch_available() != 0);
}

// Crypto provider — runtime opt-in to FIPS-validated
// `aws-lc-rs` backend. Build the addon with --features fips
// for the FIPS path to be available; otherwise UseFipsProvider
// throws.
Napi::Value GetActiveCryptoProvider(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  char* name = pdf_oxide_crypto_active_provider();
  if (!name) {
    return Napi::String::New(env, "unknown");
  }
  Napi::String result = Napi::String::New(env, name);
  free_string(name);
  return result;
}

Napi::Value IsFipsCryptoAvailable(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  return Napi::Boolean::New(env, pdf_oxide_crypto_fips_available() != 0);
}

Napi::Value UseFipsCryptoProvider(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  int code = pdf_oxide_crypto_use_fips();
  if (code == 0) return env.Undefined();
  if (code == 1) {
    throw Napi::Error::New(
        env,
        "FIPS provider not compiled in; rebuild addon with --features fips");
  }
  if (code == 2) {
    throw Napi::Error::New(env, "crypto provider already set");
  }
  throw Napi::Error::New(env, "pdf_oxide_crypto_use_fips returned unknown error code");
}

// install the runtime crypto-governance policy. arg[0] = spec
// grammar string. Fail-closed: throws on parse error / already-set.
Napi::Value SetCryptoPolicy(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsString()) {
    throw Napi::Error::New(env, "setCryptoPolicy: expected a policy spec string");
  }
  std::string spec = info[0].As<Napi::String>().Utf8Value();
  int code = pdf_oxide_crypto_set_policy(spec.c_str());
  if (code == 0) return env.Undefined();
  if (code == 1) {
    throw Napi::Error::New(env, "invalid crypto policy spec (not valid UTF-8)");
  }
  if (code == 2) {
    throw Napi::Error::New(env, "crypto policy spec rejected (parse error)");
  }
  if (code == 3) {
    throw Napi::Error::New(env, "crypto policy already set");
  }
  throw Napi::Error::New(env, "pdf_oxide_crypto_set_policy returned unknown error code");
}

Napi::Value CryptoPolicy(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  char* s = pdf_oxide_crypto_policy();
  if (!s) return Napi::String::New(env, "compat");
  Napi::String result = Napi::String::New(env, s);
  free_string(s);
  return result;
}

Napi::Value CryptoInventory(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  char* s = pdf_oxide_crypto_inventory();
  std::string joined = s ? s : "";
  if (s) free_string(s);
  Napi::Array arr = Napi::Array::New(env);
  if (joined.empty()) return arr;
  uint32_t i = 0;
  size_t start = 0;
  while (true) {
    size_t comma = joined.find(',', start);
    std::string tok = joined.substr(
        start, comma == std::string::npos ? std::string::npos : comma - start);
    arr.Set(i++, Napi::String::New(env, tok));
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  return arr;
}

// CycloneDX 1.6 Cryptographic Bill of Materials (JSON) of algorithms
// exercised this process (Phase F).
Napi::Value CryptoCbom(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  char* s = pdf_oxide_crypto_cbom();
  std::string json = s ? s : "{}";
  if (s) free_string(s);
  return Napi::String::New(env, json);
}

// ============================================================
// Document Editor (missing wrappers)
// ============================================================

Napi::Value EditorGetCreationDate(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  int errorCode = 0;
  char* date = document_editor_get_creation_date(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!date) return env.Null();
  std::string result(date);
  free_string(date);
  return Napi::String::New(env, result);
}

Napi::Value EditorGetProducer(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  int errorCode = 0;
  char* producer = document_editor_get_producer(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!producer) return env.Null();
  std::string result(producer);
  free_string(producer);
  return Napi::String::New(env, result);
}

Napi::Value EditorGetVersion(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  uint8_t major = 0, minor = 0;
  document_editor_get_version(handle, &major, &minor);
  Napi::Object version = Napi::Object::New(env);
  version.Set("major", Napi::Number::New(env, major));
  version.Set("minor", Napi::Number::New(env, minor));
  return version;
}

Napi::Value EditorSaveEncrypted(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 4) throw Napi::TypeError::New(env, "Expected (handle, path, userPassword, ownerPassword)");
  void* handle = HandleOf(info[0]);
  std::string path = info[1].As<Napi::String>().Utf8Value();
  std::string userPwd = info[2].As<Napi::String>().Utf8Value();
  std::string ownerPwd = info[3].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  document_editor_save_encrypted(handle, path.c_str(), userPwd.c_str(), ownerPwd.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to save encrypted: " + getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorSetCreationDate(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  std::string date = info[1].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  document_editor_set_creation_date(handle, date.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorSetFormFieldValue(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 3) throw Napi::TypeError::New(env, "Expected (handle, fieldName, value)");
  void* handle = HandleOf(info[0]);
  std::string name = info[1].As<Napi::String>().Utf8Value();
  std::string value = info[2].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  document_editor_set_form_field_value(handle, name.c_str(), value.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to set form field: " + getErrorMessage(errorCode));
  return env.Undefined();
}

// ============================================================
// Document Editor New Methods (v0.3.39)
// ============================================================

Napi::Value EditorOpenFromBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1) throw Napi::TypeError::New(env, "Expected a Buffer or Uint8Array");
  const uint8_t* data;
  size_t length;
  if (info[0].IsBuffer()) {
    auto buf = info[0].As<Napi::Buffer<uint8_t>>();
    data = buf.Data(); length = buf.Length();
  } else if (info[0].IsTypedArray()) {
    auto arr = info[0].As<Napi::Uint8Array>();
    data = arr.Data(); length = arr.ByteLength();
  } else {
    throw Napi::TypeError::New(env, "Argument must be a Buffer or Uint8Array");
  }
  if (length == 0) throw Napi::Error::New(env, "Buffer must not be empty");
  int errorCode = 0;
  void* handle = document_editor_open_from_bytes(data, length, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to open editor from bytes: " + getErrorMessage(errorCode));
  if (!handle) throw Napi::Error::New(env, "Failed to open editor from bytes: internal error");
  return WrapOwned(env, handle, document_editor_free);
}

Napi::Value EditorSaveToBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  size_t outLen = 0;
  int errorCode = 0;
  uint8_t* data = document_editor_save_to_bytes(handle, &outLen, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to save editor to bytes: " + getErrorMessage(errorCode));
  if (!data || outLen == 0) return Napi::Buffer<uint8_t>::New(env, 0);
  return TakeBytes(env, data, outLen);
}

Napi::Value EditorSaveToBytesWithOptions(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 4) throw Napi::TypeError::New(env, "Expected (handle, compress, garbageCollect, linearize)");
  void* handle = HandleOf(info[0]);
  bool compress      = info[1].As<Napi::Boolean>().Value();
  bool garbageCollect = info[2].As<Napi::Boolean>().Value();
  bool linearize     = info[3].As<Napi::Boolean>().Value();
  size_t outLen = 0;
  int errorCode = 0;
  uint8_t* data = document_editor_save_to_bytes_with_options(handle, compress, garbageCollect, linearize, &outLen, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to save editor to bytes: " + getErrorMessage(errorCode));
  if (!data || outLen == 0) return Napi::Buffer<uint8_t>::New(env, 0);
  return TakeBytes(env, data, outLen);
}

Napi::Value EditorExtractPagesToBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2) throw Napi::TypeError::New(env, "Expected (handle, pageIndices: number[])");
  void* handle = HandleOf(info[0]);
  Napi::Array arr = info[1].As<Napi::Array>();
  uint32_t len = arr.Length();
  std::vector<int32_t> pages(len);
  for (uint32_t i = 0; i < len; i++) {
    pages[i] = static_cast<int32_t>(arr.Get(i).As<Napi::Number>().Int32Value());
  }
  size_t outLen = 0;
  int errorCode = 0;
  uint8_t* data = document_editor_extract_pages_to_bytes(handle, pages.data(), len, &outLen, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "extractPages failed: " + getErrorMessage(errorCode));
  if (!data || outLen == 0) return Napi::Buffer<uint8_t>::New(env, 0);
  return TakeBytes(env, data, outLen);
}

Napi::Value EditorGetKeywords(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  int errorCode = 0;
  char* kw = document_editor_get_keywords(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!kw) return env.Null();
  std::string result(kw);
  free_string(kw);
  return Napi::String::New(env, result);
}

Napi::Value EditorSetKeywords(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  std::string kw = info[1].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  document_editor_set_keywords(handle, kw.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorSetSubject(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  std::string val = info[1].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  document_editor_set_subject(handle, val.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorSetProducer(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  std::string val = info[1].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  document_editor_set_producer(handle, val.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorMergeFromBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  const uint8_t* data;
  size_t length;
  if (info[1].IsBuffer()) {
    auto buf = info[1].As<Napi::Buffer<uint8_t>>();
    data = buf.Data(); length = buf.Length();
  } else {
    auto arr = info[1].As<Napi::Uint8Array>();
    data = arr.Data(); length = arr.ByteLength();
  }
  int errorCode = 0;
  int n = document_editor_merge_from_bytes(handle, data, length, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to merge: " + getErrorMessage(errorCode));
  return Napi::Number::New(env, n);
}

Napi::Value EditorEmbedFile(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  std::string name = info[1].As<Napi::String>().Utf8Value();
  const uint8_t* data;
  size_t length;
  if (info[2].IsBuffer()) {
    auto buf = info[2].As<Napi::Buffer<uint8_t>>();
    data = buf.Data(); length = buf.Length();
  } else {
    auto arr = info[2].As<Napi::Uint8Array>();
    data = arr.Data(); length = arr.ByteLength();
  }
  int errorCode = 0;
  document_editor_embed_file(handle, name.c_str(), data, length, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to embed file: " + getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorApplyPageRedactions(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  size_t page = (size_t)info[1].As<Napi::Number>().Uint32Value();
  int errorCode = 0;
  document_editor_apply_page_redactions(handle, page, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

// Destructive redaction: true content removal, not a cosmetic
// overlay (ISO 32000-1:2008 §12.5.6.23).
Napi::Value RedactionAdd(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  size_t page = (size_t)info[1].As<Napi::Number>().Uint32Value();
  double x1 = info[2].As<Napi::Number>().DoubleValue();
  double y1 = info[3].As<Napi::Number>().DoubleValue();
  double x2 = info[4].As<Napi::Number>().DoubleValue();
  double y2 = info[5].As<Napi::Number>().DoubleValue();
  double r = info[6].As<Napi::Number>().DoubleValue();
  double g = info[7].As<Napi::Number>().DoubleValue();
  double b = info[8].As<Napi::Number>().DoubleValue();
  int errorCode = 0;
  pdf_redaction_add(handle, page, x1, y1, x2, y2, r, g, b, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value RedactionCount(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  size_t page = (size_t)info[1].As<Napi::Number>().Uint32Value();
  int errorCode = 0;
  int count = pdf_redaction_count(handle, page, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, count);
}

Napi::Value RedactionApply(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  bool scrub = info[1].As<Napi::Boolean>().Value();
  double r = info[2].As<Napi::Number>().DoubleValue();
  double g = info[3].As<Napi::Number>().DoubleValue();
  double b = info[4].As<Napi::Number>().DoubleValue();
  int errorCode = 0;
  int removed = pdf_redaction_apply(handle, scrub, r, g, b, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, removed);
}

Napi::Value RedactionScrubMetadata(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  int errorCode = 0;
  pdf_redaction_scrub_metadata(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorApplyAllRedactions(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  int errorCode = 0;
  document_editor_apply_all_redactions(handle, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorRotateAllPages(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  int32_t degrees = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  document_editor_rotate_all_pages(handle, degrees, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorRotatePageBy(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  size_t page = (size_t)info[1].As<Napi::Number>().Uint32Value();
  int32_t degrees = info[2].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  document_editor_rotate_page_by(handle, page, degrees, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorGetPageMediaBox(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  size_t page = (size_t)info[1].As<Napi::Number>().Uint32Value();
  double x = 0, y = 0, w = 0, h = 0;
  int errorCode = 0;
  document_editor_get_page_media_box(handle, page, &x, &y, &w, &h, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  Napi::Object result = Napi::Object::New(env);
  result.Set("x", Napi::Number::New(env, x));
  result.Set("y", Napi::Number::New(env, y));
  result.Set("width", Napi::Number::New(env, w));
  result.Set("height", Napi::Number::New(env, h));
  return result;
}

Napi::Value EditorSetPageMediaBox(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 6) throw Napi::TypeError::New(env, "Expected (handle, page, x, y, w, h)");
  void* handle = HandleOf(info[0]);
  size_t page = (size_t)info[1].As<Napi::Number>().Uint32Value();
  double x = info[2].As<Napi::Number>().DoubleValue();
  double y = info[3].As<Napi::Number>().DoubleValue();
  double w = info[4].As<Napi::Number>().DoubleValue();
  double h = info[5].As<Napi::Number>().DoubleValue();
  int errorCode = 0;
  document_editor_set_page_media_box(handle, page, x, y, w, h, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorGetPageCropBox(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  size_t page = (size_t)info[1].As<Napi::Number>().Uint32Value();
  double x = 0, y = 0, w = 0, h = 0;
  int errorCode = 0;
  document_editor_get_page_crop_box(handle, page, &x, &y, &w, &h, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  Napi::Object result = Napi::Object::New(env);
  result.Set("x", Napi::Number::New(env, x));
  result.Set("y", Napi::Number::New(env, y));
  result.Set("width", Napi::Number::New(env, w));
  result.Set("height", Napi::Number::New(env, h));
  return result;
}

Napi::Value EditorSetPageCropBox(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 6) throw Napi::TypeError::New(env, "Expected (handle, page, x, y, w, h)");
  void* handle = HandleOf(info[0]);
  size_t page = (size_t)info[1].As<Napi::Number>().Uint32Value();
  double x = info[2].As<Napi::Number>().DoubleValue();
  double y = info[3].As<Napi::Number>().DoubleValue();
  double w = info[4].As<Napi::Number>().DoubleValue();
  double h = info[5].As<Napi::Number>().DoubleValue();
  int errorCode = 0;
  document_editor_set_page_crop_box(handle, page, x, y, w, h, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorEraseRegions(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 3) throw Napi::TypeError::New(env, "Expected (handle, page, rects[])");
  void* handle = HandleOf(info[0]);
  size_t page = (size_t)info[1].As<Napi::Number>().Uint32Value();
  Napi::Array rects = info[2].As<Napi::Array>();
  uint32_t count = rects.Length();
  std::vector<double> flat;
  flat.reserve(count * 4);
  for (uint32_t i = 0; i < count; i++) {
    Napi::Array r = rects.Get(i).As<Napi::Array>();
    flat.push_back(r.Get((uint32_t)0).As<Napi::Number>().DoubleValue());
    flat.push_back(r.Get((uint32_t)1).As<Napi::Number>().DoubleValue());
    flat.push_back(r.Get((uint32_t)2).As<Napi::Number>().DoubleValue());
    flat.push_back(r.Get((uint32_t)3).As<Napi::Number>().DoubleValue());
  }
  int errorCode = 0;
  document_editor_erase_regions(handle, page, flat.data(), (size_t)count, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorClearEraseRegions(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  size_t page = (size_t)info[1].As<Napi::Number>().Uint32Value();
  int errorCode = 0;
  document_editor_clear_erase_regions(handle, page, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorFlattenFormsOnPage(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  int32_t page = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  document_editor_flatten_forms_on_page(handle, page, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorIsPageMarkedForFlatten(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  const void* handle = HandleOf(info[0]);
  size_t page = (size_t)info[1].As<Napi::Number>().Uint32Value();
  int32_t result = document_editor_is_page_marked_for_flatten(handle, page);
  return Napi::Boolean::New(env, result == 1);
}

Napi::Value EditorUnmarkPageForFlatten(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  size_t page = (size_t)info[1].As<Napi::Number>().Uint32Value();
  int errorCode = 0;
  document_editor_unmark_page_for_flatten(handle, page, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorIsPageMarkedForRedaction(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  const void* handle = HandleOf(info[0]);
  size_t page = (size_t)info[1].As<Napi::Number>().Uint32Value();
  int32_t result = document_editor_is_page_marked_for_redaction(handle, page);
  return Napi::Boolean::New(env, result == 1);
}

Napi::Value EditorUnmarkPageForRedaction(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  size_t page = (size_t)info[1].As<Napi::Number>().Uint32Value();
  int errorCode = 0;
  document_editor_unmark_page_for_redaction(handle, page, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

// ============================================================
// PDF Document Editing (artifact removal, signing, form data)
// ============================================================

Napi::Value DocumentEraseArtifacts(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  pdf_document_erase_artifacts(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value DocumentEraseFooter(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  pdf_document_erase_footer(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value DocumentEraseHeader(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  pdf_document_erase_header(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value DocumentExportFormData(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t formatType = info.Length() > 1 ? info[1].As<Napi::Number>().Int32Value() : 0;
  size_t outLen = 0;
  int errorCode = 0;
  uint8_t* data = pdf_document_export_form_data_to_bytes(handle, formatType, &outLen, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to export form data: " + getErrorMessage(errorCode));
  if (!data || outLen == 0) return Napi::Buffer<uint8_t>::New(env, 0);
  return TakeBytes(env, data, outLen);
}

Napi::Value DocumentRemoveArtifacts(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  float threshold = info.Length() > 1 ? info[1].As<Napi::Number>().FloatValue() : 0.1f;
  int errorCode = 0;
  int count = pdf_document_remove_artifacts(handle, threshold, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, count);
}

Napi::Value DocumentRemoveFooters(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  float threshold = info.Length() > 1 ? info[1].As<Napi::Number>().FloatValue() : 0.1f;
  int errorCode = 0;
  int count = pdf_document_remove_footers(handle, threshold, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, count);
}

Napi::Value DocumentRemoveHeaders(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  float threshold = info.Length() > 1 ? info[1].As<Napi::Number>().FloatValue() : 0.1f;
  int errorCode = 0;
  int count = pdf_document_remove_headers(handle, threshold, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, count);
}

// Defined with the certificate loaders below.
static void* CertOf(Napi::Env env, const Napi::Value& value);

Napi::Value DocumentSign(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2) throw Napi::TypeError::New(env, "Expected (document, certificate, [reason], [location])");
  LOCK_DOC(info, handle);
  void* cert = CertOf(env, info[1]);
  std::string reason = info.Length() > 2 && info[2].IsString() ? info[2].As<Napi::String>().Utf8Value() : "";
  std::string location = info.Length() > 3 && info[3].IsString() ? info[3].As<Napi::String>().Utf8Value() : "";
  int errorCode = 0;
  pdf_document_sign(handle, cert, reason.c_str(), location.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to sign document: " + getErrorMessage(errorCode));
  return env.Undefined();
}

// ============================================================
// Regional Extraction
// ============================================================

// Sets `bbox` ({x, y, width, height}, or null when the image has no
// placement), `rotation` and `matrix` on an extracted image record. Returns the
// first nonzero FFI error code, or 0.
static int SetImagePlacement(Napi::Env env, Napi::Object& img, const void* images, int32_t i) {
  int errorCode = 0;
  float bx = 0, by = 0, bw = 0, bh = 0;
  bool hasBbox = pdf_oxide_image_get_bbox(images, i, &bx, &by, &bw, &bh, &errorCode);
  if (errorCode != 0) return errorCode;
  if (hasBbox) {
    Napi::Object bbox = Napi::Object::New(env);
    bbox.Set("x", Napi::Number::New(env, bx));
    bbox.Set("y", Napi::Number::New(env, by));
    bbox.Set("width", Napi::Number::New(env, bw));
    bbox.Set("height", Napi::Number::New(env, bh));
    img.Set("bbox", bbox);
  } else {
    img.Set("bbox", env.Null());
  }
  int32_t rotation = pdf_oxide_image_get_rotation(images, i, &errorCode);
  if (errorCode != 0) return errorCode;
  img.Set("rotation", Napi::Number::New(env, rotation));
  float m[6] = {0, 0, 0, 0, 0, 0};
  pdf_oxide_image_get_matrix(images, i, m, &errorCode);
  if (errorCode != 0) return errorCode;
  Napi::Array matrix = Napi::Array::New(env, 6);
  for (uint32_t k = 0; k < 6; k++) matrix.Set(k, Napi::Number::New(env, m[k]));
  img.Set("matrix", matrix);
  return 0;
}

Napi::Value ExtractImagesInRect(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 6) throw Napi::TypeError::New(env, "Expected (handle, pageIndex, x, y, w, h)");
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  float x = info[2].As<Napi::Number>().FloatValue();
  float y = info[3].As<Napi::Number>().FloatValue();
  float w = info[4].As<Napi::Number>().FloatValue();
  float h = info[5].As<Napi::Number>().FloatValue();
  int errorCode = 0;
  void* images = pdf_document_extract_images_in_rect(handle, pageIndex, x, y, w, h, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!images) return Napi::Array::New(env, 0);
  int32_t count = pdf_oxide_image_count(images);
  Napi::Array result = Napi::Array::New(env, count);
  for (int32_t i = 0; i < count; i++) {
    Napi::Object img = Napi::Object::New(env);
    img.Set("width", Napi::Number::New(env, pdf_oxide_image_get_width(images, i, &errorCode)));
    img.Set("height", Napi::Number::New(env, pdf_oxide_image_get_height(images, i, &errorCode)));
    char* fmt = pdf_oxide_image_get_format(images, i, &errorCode);
    img.Set("format", fmt ? Napi::String::New(env, fmt) : env.Null());
    if (fmt) free_string(fmt);
    errorCode = SetImagePlacement(env, img, images, i);
    if (errorCode != 0) {
      pdf_oxide_image_list_free(images);
      throw Napi::Error::New(env, getErrorMessage(errorCode));
    }
    result.Set(i, img);
  }
  pdf_oxide_image_list_free(images);
  return result;
}

Napi::Value ExtractLinesInRect(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 6) throw Napi::TypeError::New(env, "Expected (handle, pageIndex, x, y, w, h)");
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  float x = info[2].As<Napi::Number>().FloatValue();
  float y = info[3].As<Napi::Number>().FloatValue();
  float w = info[4].As<Napi::Number>().FloatValue();
  float h = info[5].As<Napi::Number>().FloatValue();
  int errorCode = 0;
  void* lines = pdf_document_extract_lines_in_rect(handle, pageIndex, x, y, w, h, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!lines) return Napi::Array::New(env, 0);
  int32_t count = 0;
  const PdfOxideLineRecord* recs = ListRecords(env, lines, pdf_oxide_line_list_records,
                                               pdf_oxide_line_list_free, &count);
  KEY(text); KEY(x); KEY(y); KEY(width); KEY(height);
  Napi::Array result = Napi::Array::New(env, count);
  for (int32_t i = 0; i < count; i++) {
    const PdfOxideLineRecord& r = recs[i];
    Napi::Object line = Napi::Object::New(env);
    line.Set(k_text, BorrowedString(env, r.text));
    line.Set(k_x, Napi::Number::New(env, r.x));
    line.Set(k_y, Napi::Number::New(env, r.y));
    line.Set(k_width, Napi::Number::New(env, r.width));
    line.Set(k_height, Napi::Number::New(env, r.height));
    result.Set(i, line);
  }
  pdf_oxide_line_list_free(lines);
  return result;
}

Napi::Value ExtractPaths(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  void* paths = pdf_document_extract_paths(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!paths) return Napi::Array::New(env, 0);
  int32_t count = pdf_oxide_path_count(paths);
  Napi::Array result = Napi::Array::New(env, count);
  for (int32_t i = 0; i < count; i++) {
    Napi::Object path = Napi::Object::New(env);
    float px, py, pw, ph;
    pdf_oxide_path_get_bbox(paths, i, &px, &py, &pw, &ph, &errorCode);
    path.Set("x", Napi::Number::New(env, px));
    path.Set("y", Napi::Number::New(env, py));
    path.Set("width", Napi::Number::New(env, pw));
    path.Set("height", Napi::Number::New(env, ph));
    float rx, ry, rw, rh;
    pdf_oxide_path_get_rendered_bbox(paths, i, &rx, &ry, &rw, &rh, &errorCode);
    path.Set("renderedX", Napi::Number::New(env, rx));
    path.Set("renderedY", Napi::Number::New(env, ry));
    path.Set("renderedWidth", Napi::Number::New(env, rw));
    path.Set("renderedHeight", Napi::Number::New(env, rh));
    path.Set("strokeWidth", Napi::Number::New(env, pdf_oxide_path_get_stroke_width(paths, i, &errorCode)));
    path.Set("hasStroke", Napi::Boolean::New(env, pdf_oxide_path_has_stroke(paths, i, &errorCode)));
    path.Set("hasFill", Napi::Boolean::New(env, pdf_oxide_path_has_fill(paths, i, &errorCode)));
    path.Set("operationCount", Napi::Number::New(env, pdf_oxide_path_get_operation_count(paths, i, &errorCode)));
    result.Set(i, path);
  }
  pdf_oxide_path_list_free(paths);
  return result;
}

Napi::Value ExtractTablesInRect(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 6) throw Napi::TypeError::New(env, "Expected (handle, pageIndex, x, y, w, h)");
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  float x = info[2].As<Napi::Number>().FloatValue();
  float y = info[3].As<Napi::Number>().FloatValue();
  float w = info[4].As<Napi::Number>().FloatValue();
  float h = info[5].As<Napi::Number>().FloatValue();
  int errorCode = 0;
  void* tables = pdf_document_extract_tables_in_rect(handle, pageIndex, x, y, w, h, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!tables) return Napi::Array::New(env, 0);
  return TablesToArray(env, tables);
}

Napi::Value ExtractTextInRect(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 6) throw Napi::TypeError::New(env, "Expected (handle, pageIndex, x, y, w, h)");
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  float x = info[2].As<Napi::Number>().FloatValue();
  float y = info[3].As<Napi::Number>().FloatValue();
  float w = info[4].As<Napi::Number>().FloatValue();
  float h = info[5].As<Napi::Number>().FloatValue();
  int errorCode = 0;
  char* text = pdf_document_extract_text_in_rect(handle, pageIndex, x, y, w, h, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return TakeString(env, text, "");
}

Napi::Value ExtractWordsInRect(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 6) throw Napi::TypeError::New(env, "Expected (handle, pageIndex, x, y, w, h)");
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  float x = info[2].As<Napi::Number>().FloatValue();
  float y = info[3].As<Napi::Number>().FloatValue();
  float w = info[4].As<Napi::Number>().FloatValue();
  float h = info[5].As<Napi::Number>().FloatValue();
  int errorCode = 0;
  void* words = pdf_document_extract_words_in_rect(handle, pageIndex, x, y, w, h, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!words) return Napi::Array::New(env, 0);
  int32_t count = 0;
  const PdfOxideWordRecord* recs = ListRecords(env, words, pdf_oxide_word_list_records,
                                               pdf_oxide_word_list_free, &count);
  KEY(text); KEY(x); KEY(y); KEY(width); KEY(height); KEY(sequence); KEY(rotationDegrees);
  Napi::Array result = Napi::Array::New(env, count);
  for (int32_t i = 0; i < count; i++) {
    const PdfOxideWordRecord& r = recs[i];
    Napi::Object word = Napi::Object::New(env);
    word.Set(k_text, BorrowedString(env, r.text));
    word.Set(k_x, Napi::Number::New(env, r.x));
    word.Set(k_y, Napi::Number::New(env, r.y));
    word.Set(k_width, Napi::Number::New(env, r.width));
    word.Set(k_height, Napi::Number::New(env, r.height));
    word.Set(k_sequence, Napi::Number::New(env, static_cast<double>(r.sequence)));
    word.Set(k_rotationDegrees, Napi::Number::New(env, r.rotation_degrees));
    result.Set(i, word);
  }
  pdf_oxide_word_list_free(words);
  return result;
}

Napi::Value GetPageAnnotations(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  void* annotations = pdf_document_get_page_annotations(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!annotations) return Napi::Array::New(env, 0);
  int32_t count = pdf_oxide_annotation_count(annotations);
  Napi::Array result = Napi::Array::New(env, count);
  for (int32_t i = 0; i < count; i++) {
    Napi::Object ann = Napi::Object::New(env);
    char* type = pdf_oxide_annotation_get_type(annotations, i, &errorCode);
    char* content = pdf_oxide_annotation_get_content(annotations, i, &errorCode);
    ann.Set("type", type ? Napi::String::New(env, type) : env.Null());
    ann.Set("content", content ? Napi::String::New(env, content) : env.Null());

    float ax, ay, aw, ah;
    pdf_oxide_annotation_get_rect(annotations, i, &ax, &ay, &aw, &ah, &errorCode);
    Napi::Object rect = Napi::Object::New(env);
    rect.Set("x", Napi::Number::New(env, ax));
    rect.Set("y", Napi::Number::New(env, ay));
    rect.Set("width", Napi::Number::New(env, aw));
    rect.Set("height", Napi::Number::New(env, ah));
    ann.Set("rect", rect);

    char* uri = pdf_oxide_link_annotation_get_uri(annotations, i, &errorCode);
    ann.Set("uri", uri ? Napi::String::New(env, uri) : env.Null());
    if (uri) free_string(uri);

    char* icon = pdf_oxide_text_annotation_get_icon_name(annotations, i, &errorCode);
    ann.Set("iconName", icon ? Napi::String::New(env, icon) : env.Null());
    if (icon) free_string(icon);

    int32_t quadCount = pdf_oxide_highlight_annotation_get_quad_points_count(annotations, i, &errorCode);
    ann.Set("quadPointsCount", Napi::Number::New(env, quadCount));

    if (type) free_string(type);
    if (content) free_string(content);
    result.Set(i, ann);
  }
  pdf_oxide_annotation_list_free(annotations);
  return result;
}

// ============================================================
// PDF Creation (missing wrappers)
// ============================================================

Napi::Value EditorImportFdfBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  auto buf = info[1].As<Napi::Buffer<uint8_t>>();
  int errorCode = 0;
  pdf_editor_import_fdf_bytes(handle, buf.Data(), buf.Length(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to import FDF: " + getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value EditorImportXfdfBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  auto buf = info[1].As<Napi::Buffer<uint8_t>>();
  int errorCode = 0;
  pdf_editor_import_xfdf_bytes(handle, buf.Data(), buf.Length(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to import XFDF: " + getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value PdfFromHtml(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  std::string html = info[0].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  void* handle = pdf_from_html(html.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to create PDF from HTML: " + getErrorMessage(errorCode));
  return WrapOwned(env, handle, pdf_free);
}

Napi::Value PdfFromImage(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  std::string path = info[0].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  void* handle = pdf_from_image(path.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to create PDF from image: " + getErrorMessage(errorCode));
  return WrapOwned(env, handle, pdf_free);
}

Napi::Value PdfFromImageBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  auto buf = info[0].As<Napi::Buffer<uint8_t>>();
  // The C interface takes a 32-bit length: a longer input is refused, not wrapped.
  if (buf.Length() > static_cast<size_t>(INT32_MAX)) throw Napi::RangeError::New(env, "image is longer than the library accepts");
  int errorCode = 0;
  void* handle = pdf_from_image_bytes(buf.Data(), (int32_t)buf.Length(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to create PDF from image bytes: " + getErrorMessage(errorCode));
  return WrapOwned(env, handle, pdf_free);
}

Napi::Value PdfFromMarkdown(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  std::string md = info[0].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  void* handle = pdf_from_markdown(md.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to create PDF from Markdown: " + getErrorMessage(errorCode));
  return WrapOwned(env, handle, pdf_free);
}

Napi::Value PdfFromText(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  std::string text = info[0].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  void* handle = pdf_from_text(text.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to create PDF from text: " + getErrorMessage(errorCode));
  return WrapOwned(env, handle, pdf_free);
}

Napi::Value PdfMerge(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsArray()) throw Napi::TypeError::New(env, "Expected array of file paths");
  Napi::Array pathArr = info[0].As<Napi::Array>();
  uint32_t len = pathArr.Length();
  std::vector<std::string> pathStrs(len);
  std::vector<const char*> pathPtrs(len);
  for (uint32_t i = 0; i < len; i++) {
    pathStrs[i] = pathArr.Get(i).As<Napi::String>().Utf8Value();
    pathPtrs[i] = pathStrs[i].c_str();
  }
  int32_t dataLen = 0;
  int errorCode = 0;
  uint8_t* data = pdf_merge(pathPtrs.data(), (int32_t)len, &dataLen, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to merge PDFs: " + getErrorMessage(errorCode));
  if (!data || dataLen == 0) return Napi::Buffer<uint8_t>::New(env, 0);
  return TakeBytes(env, data, dataLen);
}

// ============================================================
// Saving (missing wrappers)
// ============================================================

Napi::Value PdfSave(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  std::string path = info[1].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  pdf_save(handle, path.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to save PDF: " + getErrorMessage(errorCode));
  return env.Undefined();
}

Napi::Value PdfSaveToBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* handle = HandleOf(info[0]);
  int32_t dataLen = 0;
  int errorCode = 0;
  uint8_t* data = pdf_save_to_bytes(handle, &dataLen, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to save PDF to bytes: " + getErrorMessage(errorCode));
  if (!data || dataLen == 0) return Napi::Buffer<uint8_t>::New(env, 0);
  return TakeBytes(env, data, dataLen);
}

// ============================================================
// Rendering (missing wrappers)
// ============================================================

Napi::Value PdfCreateRenderer(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  int dpi = info.Length() > 0 ? info[0].As<Napi::Number>().Int32Value() : 150;
  int format = info.Length() > 1 ? info[1].As<Napi::Number>().Int32Value() : 0;
  int quality = info.Length() > 2 ? info[2].As<Napi::Number>().Int32Value() : 90;
  bool antiAlias = info.Length() > 3 ? info[3].As<Napi::Boolean>().Value() : true;
  int errorCode = 0;
  void* renderer = pdf_create_renderer(dpi, format, quality, antiAlias, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to create renderer: " + getErrorMessage(errorCode));
  if (!renderer) return env.Null();
  return WrapOwned(env, renderer, pdf_renderer_free);
}

Napi::Value PdfGetRenderedImageData(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* image = HandleOf(info[0]);
  int32_t dataLen = 0;
  int errorCode = 0;
  uint8_t* data = pdf_get_rendered_image_data(image, &dataLen, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to get image data: " + getErrorMessage(errorCode));
  if (!data || dataLen == 0) return Napi::Buffer<uint8_t>::New(env, 0);
  return TakeBytes(env, data, dataLen);
}

Napi::Value PdfGetRenderedImageHeight(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* image = HandleOf(info[0]);
  int errorCode = 0;
  int height = pdf_get_rendered_image_height(image, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, height);
}

Napi::Value PdfGetRenderedImageWidth(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* image = HandleOf(info[0]);
  int errorCode = 0;
  int width = pdf_get_rendered_image_width(image, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, width);
}

Napi::Value PdfRendererFree(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsExternal()) return env.Undefined();
  void* renderer = TakeOwned(info[0]);
  if (renderer) pdf_renderer_free(renderer);
  return env.Undefined();
}

Napi::Value PdfRenderPageRegion(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 6) throw Napi::TypeError::New(env, "Expected (handle, pageIndex, x, y, w, h, [format])");
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  float x = info[2].As<Napi::Number>().FloatValue();
  float y = info[3].As<Napi::Number>().FloatValue();
  float w = info[4].As<Napi::Number>().FloatValue();
  float h = info[5].As<Napi::Number>().FloatValue();
  int format = info.Length() > 6 ? info[6].As<Napi::Number>().Int32Value() : 0;
  int errorCode = 0;
  void* image = pdf_render_page_region(handle, pageIndex, x, y, w, h, format, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to render page region: " + getErrorMessage(errorCode));
  if (!image) return env.Null();
  return WrapOwned(env, image, pdf_rendered_image_free);
}

// ============================================================
// Barcode (missing wrappers)
// ============================================================

Napi::Value BarcodeGetConfidence(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* barcode = HandleOf(info[0]);
  int errorCode = 0;
  float confidence = pdf_barcode_get_confidence(barcode, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, confidence);
}

Napi::Value BarcodeGetData(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* barcode = HandleOf(info[0]);
  int errorCode = 0;
  char* data = pdf_barcode_get_data(barcode, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!data) return env.Null();
  std::string result(data);
  free_string(data);
  return Napi::String::New(env, result);
}

Napi::Value BarcodeGetFormat(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* barcode = HandleOf(info[0]);
  int errorCode = 0;
  int format = pdf_barcode_get_format(barcode, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, format);
}

// ============================================================
// Timestamp/TSA (missing wrappers)
// ============================================================

// A loaded certificate is handed to JavaScript in a box the External owns:
// freeing it empties the box, so a second free (or a free through a copy of
// the object holding the handle) is a no-op and a call with a freed
// certificate throws; the External's finalizer frees a certificate that was
// never freed explicitly.
struct CertBox {
  void* cert;
};

static Napi::Value WrapCert(Napi::Env env, void* cert) {
  return Napi::External<CertBox>::New(env, new CertBox{cert}, [](Napi::Env, CertBox* box) {
    if (box->cert) pdf_certificate_free(box->cert);
    delete box;
  });
}

static void* CertOf(Napi::Env env, const Napi::Value& value) {
  if (!value.IsExternal()) throw Napi::TypeError::New(env, "Expected a certificate handle");
  CertBox* box = value.As<Napi::External<CertBox>>().Data();
  if (!box || !box->cert) throw Napi::Error::New(env, "The certificate handle is freed");
  return box->cert;
}

Napi::Value CertificateGetValidity(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* cert = CertOf(env, info[0]);
  int64_t notBefore = 0, notAfter = 0;
  int errorCode = 0;
  pdf_certificate_get_validity(cert, &notBefore, &notAfter, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  Napi::Object result = Napi::Object::New(env);
  result.Set("notBefore", Napi::Number::New(env, (double)notBefore));
  result.Set("notAfter", Napi::Number::New(env, (double)notAfter));
  return result;
}

Napi::Value CertificateLoadFromBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  auto buf = info[0].As<Napi::Buffer<uint8_t>>();
  std::string password = info.Length() > 1 && info[1].IsString() ? info[1].As<Napi::String>().Utf8Value() : "";
  // The C interface takes a 32-bit length: a longer input is refused, not wrapped.
  if (buf.Length() > static_cast<size_t>(INT32_MAX)) throw Napi::RangeError::New(env, "certificate is longer than the library accepts");
  int errorCode = 0;
  void* cert = pdf_certificate_load_from_bytes(buf.Data(), (int32_t)buf.Length(), password.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to load certificate: " + getErrorMessage(errorCode));
  if (!cert) return env.Null();
  return WrapCert(env, cert);
}

Napi::Value CertificateLoadFromPem(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsString() || !info[1].IsString())
    throw Napi::TypeError::New(env, "certPem and keyPem must be strings");
  std::string certPem = info[0].As<Napi::String>().Utf8Value();
  std::string keyPem  = info[1].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  void* cert = pdf_certificate_load_from_pem(certPem.c_str(), keyPem.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to load PEM credentials: " + getErrorMessage(errorCode));
  if (!cert) return env.Null();
  return WrapCert(env, cert);
}

Napi::Value SignPdfBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2) throw Napi::TypeError::New(env, "Expected (pdfData, certificate, [reason], [location])");

  uint8_t* data;
  size_t len;
  if (info[0].IsBuffer()) {
    auto buf = info[0].As<Napi::Buffer<uint8_t>>();
    data = buf.Data();
    len = buf.ByteLength();
  } else {
    // Only a typed array can be read in place: anything else (an ArrayBuffer,
    // a plain array) is refused rather than misread.
    if (!info[0].IsTypedArray()) throw Napi::TypeError::New(env, "pdfData must be a Buffer or a typed array");
    auto ta = info[0].As<Napi::TypedArray>();
    data = reinterpret_cast<uint8_t*>(ta.ArrayBuffer().Data()) + ta.ByteOffset();
    len = ta.ByteLength();
  }

  void* cert = CertOf(env, info[1]);
  std::string reason   = (info.Length() > 2 && info[2].IsString()) ? info[2].As<Napi::String>().Utf8Value() : "";
  std::string location = (info.Length() > 3 && info[3].IsString()) ? info[3].As<Napi::String>().Utf8Value() : "";
  const char* reasonPtr   = (info.Length() > 2 && !info[2].IsNull() && !info[2].IsUndefined()) ? reason.c_str()   : nullptr;
  const char* locationPtr = (info.Length() > 3 && !info[3].IsNull() && !info[3].IsUndefined()) ? location.c_str() : nullptr;

  int errorCode = 0;
  size_t outLen = 0;
  uint8_t* out = pdf_sign_bytes(data, len, cert, reasonPtr, locationPtr, &outLen, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "pdf_sign_bytes failed: " + getErrorMessage(errorCode));
  if (!out) return env.Null();
  return TakeBytes(env, out, outLen);
}

// Sign raw PDF bytes into the document's existing, empty signature field
// named fieldName (its fully qualified name). A field the document does not
// have, or one that cannot take the signature, throws.
Napi::Value SignPdfBytesIntoField(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 3 || !info[1].IsExternal() || !info[2].IsString()) {
    throw Napi::TypeError::New(env, "Expected (pdfData, certificate, fieldName, [reason], [location])");
  }

  uint8_t* data;
  size_t len;
  if (info[0].IsBuffer()) {
    auto buf = info[0].As<Napi::Buffer<uint8_t>>();
    data = buf.Data();
    len = buf.ByteLength();
  } else if (info[0].IsTypedArray()) {
    auto ta = info[0].As<Napi::TypedArray>();
    data = reinterpret_cast<uint8_t*>(ta.ArrayBuffer().Data()) + ta.ByteOffset();
    len = ta.ByteLength();
  } else {
    throw Napi::TypeError::New(env, "pdfData must be a Buffer or Uint8Array");
  }

  void* cert = CertOf(env, info[1]);
  std::string field = info[2].As<Napi::String>().Utf8Value();
  bool hasReason = info.Length() > 3 && info[3].IsString();
  bool hasLocation = info.Length() > 4 && info[4].IsString();
  std::string reason = hasReason ? info[3].As<Napi::String>().Utf8Value() : "";
  std::string location = hasLocation ? info[4].As<Napi::String>().Utf8Value() : "";

  int errorCode = 0;
  size_t outLen = 0;
  uint8_t* out = pdf_sign_bytes_into_field(data, len, cert, field.c_str(),
    hasReason ? reason.c_str() : nullptr, hasLocation ? location.c_str() : nullptr,
    &outLen, &errorCode);
  if (errorCode != 0 || !out) {
    throw Napi::Error::New(env, "pdf_sign_bytes_into_field failed: " + getErrorMessage(errorCode));
  }
  return TakeBytes(env, out, outLen);
}

// Free a certificate handle loaded by certificateLoadFromBytes/FromPem.
Napi::Value CertificateFree(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "Expected (certificate)");
  }
  CertBox* box = info[0].As<Napi::External<CertBox>>().Data();
  if (box && box->cert) {
    pdf_certificate_free(box->cert);
    box->cert = nullptr;
  }
  return env.Undefined();
}

// ─── PAdES LTV ───────────────────────────────────────────────────────

// Collect a JS value that is (optionally) an Array of Buffers/TypedArrays
// into parallel pointer/length vectors. The underlying JS buffers stay
// alive for the synchronous native call, so no copy is needed.
static void collectBlobs(const Napi::Value& v,
                         std::vector<const uint8_t*>& ptrs,
                         std::vector<size_t>& lens) {
  if (!v.IsArray()) return;
  auto arr = v.As<Napi::Array>();
  for (uint32_t i = 0; i < arr.Length(); i++) {
    Napi::Value e = arr.Get(i);
    if (e.IsBuffer()) {
      auto b = e.As<Napi::Buffer<uint8_t>>();
      ptrs.push_back(b.Data());
      lens.push_back(b.ByteLength());
    } else if (e.IsTypedArray()) {
      auto ta = e.As<Napi::TypedArray>();
      ptrs.push_back(reinterpret_cast<const uint8_t*>(ta.ArrayBuffer().Data()) + ta.ByteOffset());
      lens.push_back(ta.ByteLength());
    }
  }
}

Napi::Value SignPdfBytesPades(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 3)
    throw Napi::TypeError::New(env, "Expected (pdfData, certificate, level, [tsaUrl], [reason], [location], [revocation])");

  uint8_t* data;
  size_t len;
  if (info[0].IsBuffer()) {
    auto buf = info[0].As<Napi::Buffer<uint8_t>>();
    data = buf.Data();
    len = buf.ByteLength();
  } else {
    // Only a typed array can be read in place: anything else (an ArrayBuffer,
    // a plain array) is refused rather than misread.
    if (!info[0].IsTypedArray()) throw Napi::TypeError::New(env, "pdfData must be a Buffer or a typed array");
    auto ta = info[0].As<Napi::TypedArray>();
    data = reinterpret_cast<uint8_t*>(ta.ArrayBuffer().Data()) + ta.ByteOffset();
    len = ta.ByteLength();
  }

  void* cert = CertOf(env, info[1]);
  int32_t level = (int32_t)info[2].As<Napi::Number>().Int32Value();

  std::string tsa      = (info.Length() > 3 && info[3].IsString()) ? info[3].As<Napi::String>().Utf8Value() : "";
  std::string reason   = (info.Length() > 4 && info[4].IsString()) ? info[4].As<Napi::String>().Utf8Value() : "";
  std::string location = (info.Length() > 5 && info[5].IsString()) ? info[5].As<Napi::String>().Utf8Value() : "";
  const char* tsaPtr      = (info.Length() > 3 && info[3].IsString()) ? tsa.c_str()      : nullptr;
  const char* reasonPtr   = (info.Length() > 4 && info[4].IsString()) ? reason.c_str()   : nullptr;
  const char* locationPtr = (info.Length() > 5 && info[5].IsString()) ? location.c_str() : nullptr;

  std::vector<const uint8_t*> cP, rP, oP;
  std::vector<size_t> cL, rL, oL;
  if (info.Length() > 6 && info[6].IsObject()) {
    auto rev = info[6].As<Napi::Object>();
    collectBlobs(rev.Get("certs"), cP, cL);
    collectBlobs(rev.Get("crls"),  rP, rL);
    collectBlobs(rev.Get("ocsps"), oP, oL);
  }

  PadesSignOptionsC opts{};
  opts.certificate_handle = cert;
  opts.certs = cP.empty() ? nullptr : cP.data();
  opts.cert_lens = cL.empty() ? nullptr : cL.data();
  opts.n_certs = cP.size();
  opts.crls = rP.empty() ? nullptr : rP.data();
  opts.crl_lens = rL.empty() ? nullptr : rL.data();
  opts.n_crls = rP.size();
  opts.ocsps = oP.empty() ? nullptr : oP.data();
  opts.ocsp_lens = oL.empty() ? nullptr : oL.data();
  opts.n_ocsps = oP.size();
  opts.tsa_url = tsaPtr;
  opts.reason = reasonPtr;
  opts.location = locationPtr;
  opts.level = level;

  int errorCode = 0;
  size_t outLen = 0;
  uint8_t* out = pdf_sign_bytes_pades_opts(data, len, &opts, &outLen, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "pdf_sign_bytes_pades failed: " + getErrorMessage(errorCode));
  if (!out) return env.Null();
  return TakeBytes(env, out, outLen);
}

Napi::Value SignatureGetPadesLevel(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* sig = HandleOf(info[0]);
  int errorCode = 0;
  int32_t lvl = pdf_signature_get_pades_level(sig, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, lvl);
}

// Read all DSS material into a plain JS object and free the native
// handle immediately — simpler for the JS consumer than handle
// lifetime management. Returns null when the document has no /DSS.
Napi::Value DocumentGetDss(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  // info[0] is an External<DocumentWrapper> (see OpenDocument). It must
  // be unwrapped + locked like every other document handler. Passing
  // the raw DocumentWrapper* straight to the FFI (which expects
  // *const PdfDocument) reinterpreted the wrong struct, so
  // getDocumentSecurityStore() threw a spurious parse/unsupported
  // error for *every* PDF (Node binding defect).
  LOCK_DOC(info, doc);
  int errorCode = 0;
  void* dss = pdf_document_get_dss(doc, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!dss) return env.Null();
  // Freed on every way out, a throw included.
  struct DssGuard { void* p; ~DssGuard() { pdf_dss_free(p); } } guard{dss};

  auto readArr = [&](const char* what, int32_t (*count)(const void*),
                     uint8_t* (*get)(const void*, int32_t, size_t*, int*)) {
    int32_t n = count(dss);
    auto arr = Napi::Array::New(env, n < 0 ? 0 : (uint32_t)n);
    for (int32_t i = 0; i < n; i++) {
      size_t l = 0;
      int ec = 0;
      uint8_t* p = get(dss, i, &l, &ec);
      // An entry that cannot be read fails the call, not left as a hole; an
      // empty one (no bytes, no error) is an empty Buffer.
      if (ec != 0) {
        throw Napi::Error::New(env, std::string("DSS ") + what + " entry " + std::to_string(i) + ": " + getErrorMessage(ec));
      }
      arr.Set((uint32_t)i, p ? TakeBytes(env, p, l) : Napi::Buffer<uint8_t>::New(env, 0));
    }
    return arr;
  };

  auto obj = Napi::Object::New(env);
  obj.Set("certs", readArr("certs", pdf_dss_cert_count, pdf_dss_get_cert));
  obj.Set("crls",  readArr("crls", pdf_dss_crl_count,  pdf_dss_get_crl));
  obj.Set("ocsps", readArr("ocsps", pdf_dss_ocsp_count, pdf_dss_get_ocsp));
  obj.Set("vriCount", Napi::Number::New(env, pdf_dss_vri_count(dss)));
  return obj;
}

// Document-scoped PAdES-B-LTA reader signal: whether the PDF carries a
// /DocTimeStamp archival timestamp (ISO 32000-2:2020 §12.8.5).
Napi::Value DocumentHasTimestamp(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  // Same DocumentWrapper unwrap bug as DocumentGetDss: the raw wrapper
  // pointer was passed to the FFI, so this silently always returned
  // false (a hidden B-LTA correctness bug, not just a throw). an earlier report.
  LOCK_DOC(info, doc);
  int errorCode = 0;
  int r = pdf_document_has_timestamp(doc, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Boolean::New(env, r == 1);
}

Napi::Value SignatureAddTimestamp(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* sig = HandleOf(info[0]);
  void* ts = HandleOf(info[1]);
  int errorCode = 0;
  bool ok = pdf_signature_add_timestamp(sig, ts, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Boolean::New(env, ok);
}

Napi::Value SignatureGetTimestamp(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* sig = HandleOf(info[0]);
  int errorCode = 0;
  void* ts = pdf_signature_get_timestamp(sig, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!ts) return env.Null();
  return WrapOwned(env, ts, pdf_timestamp_free);
}

Napi::Value SignatureHasTimestamp(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* sig = HandleOf(info[0]);
  int errorCode = 0;
  bool has = pdf_signature_has_timestamp(sig, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Boolean::New(env, has);
}

Napi::Value TimestampFree(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsExternal()) return env.Undefined();
  if (void* h = TakeOwned(info[0])) pdf_timestamp_free(h);
  return env.Undefined();
}

Napi::Value TimestampGetHashAlgorithm(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* ts = HandleOf(info[0]);
  int errorCode = 0;
  int algo = pdf_timestamp_get_hash_algorithm(ts, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, algo);
}

Napi::Value TimestampGetMessageImprint(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* ts = HandleOf(info[0]);
  size_t outLen = 0;
  int errorCode = 0;
  const uint8_t* data = pdf_timestamp_get_message_imprint(ts, &outLen, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!data || outLen == 0) return Napi::Buffer<uint8_t>::New(env, 0);
  return Napi::Buffer<uint8_t>::Copy(env, data, outLen);
}

Napi::Value TimestampGetPolicyOid(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* ts = HandleOf(info[0]);
  int errorCode = 0;
  char* oid = pdf_timestamp_get_policy_oid(ts, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!oid) return env.Null();
  std::string result(oid);
  free_string(oid);
  return Napi::String::New(env, result);
}

Napi::Value TimestampGetSerial(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* ts = HandleOf(info[0]);
  int errorCode = 0;
  char* serial = pdf_timestamp_get_serial(ts, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!serial) return env.Null();
  std::string result(serial);
  free_string(serial);
  return Napi::String::New(env, result);
}

Napi::Value TimestampGetTime(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* ts = HandleOf(info[0]);
  int errorCode = 0;
  int64_t time = pdf_timestamp_get_time(ts, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, (double)time);
}

Napi::Value TimestampGetToken(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* ts = HandleOf(info[0]);
  size_t outLen = 0;
  int errorCode = 0;
  const uint8_t* data = pdf_timestamp_get_token(ts, &outLen, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!data || outLen == 0) return Napi::Buffer<uint8_t>::New(env, 0);
  return Napi::Buffer<uint8_t>::Copy(env, data, outLen);
}

Napi::Value TimestampGetTsaName(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* ts = HandleOf(info[0]);
  int errorCode = 0;
  char* name = pdf_timestamp_get_tsa_name(ts, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!name) return env.Null();
  std::string result(name);
  free_string(name);
  return Napi::String::New(env, result);
}

Napi::Value TimestampVerify(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* ts = HandleOf(info[0]);
  int errorCode = 0;
  bool valid = pdf_timestamp_verify(ts, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Boolean::New(env, valid);
}

// Parse a DER-encoded TimeStampToken (or bare TSTInfo) into a Timestamp
// handle. Returns null on parse failure (with errorCode surfaced).
Napi::Value TimestampParse(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  auto buf = info[0].As<Napi::Buffer<uint8_t>>();
  int errorCode = 0;
  void* ts = pdf_timestamp_parse(buf.Data(), buf.Length(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to parse timestamp: " + getErrorMessage(errorCode));
  if (!ts) return env.Null();
  return WrapOwned(env, ts, pdf_timestamp_free);
}

Napi::Value TsaClientCreate(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  std::string url = info[0].As<Napi::String>().Utf8Value();
  std::string username = info.Length() > 1 && info[1].IsString() ? info[1].As<Napi::String>().Utf8Value() : "";
  std::string password = info.Length() > 2 && info[2].IsString() ? info[2].As<Napi::String>().Utf8Value() : "";
  int timeout = info.Length() > 3 ? info[3].As<Napi::Number>().Int32Value() : 30;
  int hashAlgo = info.Length() > 4 ? info[4].As<Napi::Number>().Int32Value() : 0;
  bool useNonce = info.Length() > 5 ? info[5].As<Napi::Boolean>().Value() : true;
  bool certReq = info.Length() > 6 ? info[6].As<Napi::Boolean>().Value() : true;
  int errorCode = 0;
  void* client = pdf_tsa_client_create(url.c_str(),
    username.empty() ? nullptr : username.c_str(),
    password.empty() ? nullptr : password.c_str(),
    timeout, hashAlgo, useNonce, certReq, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to create TSA client: " + getErrorMessage(errorCode));
  if (!client) return env.Null();
  return WrapOwned(env, client, pdf_tsa_client_free);
}

Napi::Value TsaClientFree(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsExternal()) return env.Undefined();
  if (void* h = TakeOwned(info[0])) pdf_tsa_client_free(h);
  return env.Undefined();
}

Napi::Value TsaRequestTimestamp(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* client = HandleOf(info[0]);
  auto buf = info[1].As<Napi::Buffer<uint8_t>>();
  int errorCode = 0;
  void* ts = pdf_tsa_request_timestamp(client, buf.Data(), buf.Length(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to request timestamp: " + getErrorMessage(errorCode));
  if (!ts) return env.Null();
  return WrapOwned(env, ts, pdf_timestamp_free);
}

Napi::Value TsaRequestTimestampHash(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* client = HandleOf(info[0]);
  auto buf = info[1].As<Napi::Buffer<uint8_t>>();
  int hashAlgo = info.Length() > 2 ? info[2].As<Napi::Number>().Int32Value() : 0;
  int errorCode = 0;
  void* ts = pdf_tsa_request_timestamp_hash(client, buf.Data(), buf.Length(), hashAlgo, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "Failed to request timestamp hash: " + getErrorMessage(errorCode));
  if (!ts) return env.Null();
  return WrapOwned(env, ts, pdf_timestamp_free);
}

// ============================================================
// Compliance (missing wrappers)
// ============================================================

Napi::Value ValidatePdfALevel(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, document);
  int32_t level = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  void* results = pdf_validate_pdf_a_level(document, level, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "PDF/A validation failed: " + getErrorMessage(errorCode));
  if (!results) return env.Null();

  Napi::Object obj = Napi::Object::New(env);
  int ec2 = 0;
  obj.Set("compliant", Napi::Boolean::New(env, pdf_pdf_a_is_compliant(results, &errorCode)));

  int errCount = pdf_pdf_a_error_count(results);
  Napi::Array errors = Napi::Array::New(env, errCount);
  for (int i = 0; i < errCount; i++) {
    char* msg = pdf_pdf_a_get_error(results, i, &ec2);
    errors.Set(i, msg ? Napi::String::New(env, msg) : env.Null());
    if (msg) free_string(msg);
  }
  obj.Set("errors", errors);

  int warnCount = pdf_pdf_a_warning_count(results);
  Napi::Array warnings = Napi::Array::New(env, warnCount);
  obj.Set("warnings", warnings);

  pdf_pdf_a_results_free(results);
  return obj;
}

Napi::Value ConvertToPdfA(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, document);
  int32_t level = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  bool ok = pdf_convert_to_pdf_a(document, level, &errorCode);
  if (errorCode != 0 && !ok) throw Napi::Error::New(env, "PDF/A conversion failed: " + getErrorMessage(errorCode));
  return Napi::Boolean::New(env, ok);
}

Napi::Value DocumentGetSourceBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, document);
  int errorCode = 0;
  size_t outLen = 0;
  uint8_t* ptr = pdf_document_get_source_bytes(document, &outLen, &errorCode);
  if (errorCode != 0 || !ptr) throw Napi::Error::New(env, "Failed to get document bytes: " + getErrorMessage(errorCode));
  return TakeBytes(env, ptr, outLen);
}

Napi::Value ValidatePdfXLevel(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, document);
  int32_t level = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  void* results = pdf_validate_pdf_x_level(document, level, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "PDF/X validation failed: " + getErrorMessage(errorCode));
  if (!results) return env.Null();

  Napi::Object obj = Napi::Object::New(env);
  int ec2 = 0;
  obj.Set("compliant", Napi::Boolean::New(env, pdf_pdf_x_is_compliant(results, &errorCode)));

  int errCount = pdf_pdf_x_error_count(results);
  Napi::Array errors = Napi::Array::New(env, errCount);
  for (int i = 0; i < errCount; i++) {
    char* msg = pdf_pdf_x_get_error(results, i, &ec2);
    errors.Set(i, msg ? Napi::String::New(env, msg) : env.Null());
    if (msg) free_string(msg);
  }
  obj.Set("errors", errors);

  int warnCount = pdf_pdf_x_warning_count(results);
  Napi::Array warnings = Napi::Array::New(env, warnCount);
  for (int i = 0; i < warnCount; i++) {
    char* msg = pdf_pdf_x_get_warning(results, i, &ec2);
    warnings.Set(i, msg ? Napi::String::New(env, msg) : env.Null());
    if (msg) free_string(msg);
  }
  obj.Set("warnings", warnings);

  int uncheckedCount = pdf_pdf_x_unchecked_rule_count(results);
  Napi::Array unchecked = Napi::Array::New(env, uncheckedCount);
  for (int i = 0; i < uncheckedCount; i++) {
    char* rule = pdf_pdf_x_get_unchecked_rule(results, i, &ec2);
    unchecked.Set(i, rule ? Napi::String::New(env, rule) : env.Null());
    if (rule) free_string(rule);
  }
  obj.Set("uncheckedRules", unchecked);

  pdf_pdf_x_results_free(results);
  return obj;
}

Napi::Value ValidatePdfUA(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, document);
  PdfUaLevel level = info.Length() > 1 ? (PdfUaLevel)info[1].As<Napi::Number>().Int32Value() : PDF_UA_LEVEL_1;
  int errorCode = 0;
  void* results = pdf_validate_pdf_ua(document, level, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, "PDF/UA validation failed: " + getErrorMessage(errorCode));
  if (!results) return env.Null();

  Napi::Object obj = Napi::Object::New(env);
  int ec2 = 0;
  obj.Set("accessible", Napi::Boolean::New(env, pdf_pdf_ua_is_accessible(results, &errorCode)));

  int errCount = pdf_pdf_ua_error_count(results);
  Napi::Array errors = Napi::Array::New(env, errCount);
  for (int i = 0; i < errCount; i++) {
    char* msg = pdf_pdf_ua_get_error(results, i, &ec2);
    errors.Set(i, msg ? Napi::String::New(env, msg) : env.Null());
    if (msg) free_string(msg);
  }
  obj.Set("errors", errors);

  int warnCount = pdf_pdf_ua_warning_count(results);
  Napi::Array warnings = Napi::Array::New(env, warnCount);
  for (int i = 0; i < warnCount; i++) {
    char* msg = pdf_pdf_ua_get_warning(results, i, &ec2);
    warnings.Set(i, msg ? Napi::String::New(env, msg) : env.Null());
    if (msg) free_string(msg);
  }
  obj.Set("warnings", warnings);

  // Stats
  int32_t sStruct = 0, sImages = 0, sTables = 0, sForms = 0, sAnnot = 0, sPages = 0;
  pdf_pdf_ua_get_stats(results, &sStruct, &sImages, &sTables, &sForms, &sAnnot, &sPages, &ec2);
  Napi::Object stats = Napi::Object::New(env);
  stats.Set("structureElements", Napi::Number::New(env, sStruct));
  stats.Set("images", Napi::Number::New(env, sImages));
  stats.Set("tables", Napi::Number::New(env, sTables));
  stats.Set("formFields", Napi::Number::New(env, sForms));
  stats.Set("annotations", Napi::Number::New(env, sAnnot));
  stats.Set("pages", Napi::Number::New(env, sPages));
  obj.Set("stats", stats);

  pdf_pdf_ua_results_free(results);
  return obj;
}

// ============================================================
// Page/Element/Accessor (missing wrappers)
// ============================================================

Napi::Value GetPageElements(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int32_t order = info.Length() > 2 && info[2].IsNumber() ? info[2].As<Napi::Number>().Int32Value() : 0;
  int errorCode = 0;
  void* elements = pdf_page_get_elements_with_reading_order(handle, pageIndex, order, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!elements) return Napi::Array::New(env, 0);
  // One native call for the whole list; the strings are borrowed from it.
  int32_t count = 0;
  const PdfOxideElementRecord* recs = ListRecords(env, elements, pdf_oxide_element_list_records,
                                                  pdf_oxide_elements_free, &count);
  KEY(type); KEY(text); KEY(x); KEY(y); KEY(width); KEY(height);
  KEY(pageX); KEY(pageY); KEY(pageWidth); KEY(pageHeight); KEY(sequence); KEY(provenance);
  Napi::String textType = Napi::String::New(env, "text");
  Napi::Array result = Napi::Array::New(env, count);
  for (int32_t i = 0; i < count; i++) {
    const PdfOxideElementRecord& r = recs[i];
    Napi::Object elem = Napi::Object::New(env);
    elem.Set(k_type, textType);
    elem.Set(k_text, BorrowedString(env, r.text));
    elem.Set(k_x, Napi::Number::New(env, r.x));
    elem.Set(k_y, Napi::Number::New(env, r.y));
    elem.Set(k_width, Napi::Number::New(env, r.width));
    elem.Set(k_height, Napi::Number::New(env, r.height));
    elem.Set(k_pageX, Napi::Number::New(env, r.page_x));
    elem.Set(k_pageY, Napi::Number::New(env, r.page_y));
    elem.Set(k_pageWidth, Napi::Number::New(env, r.page_width));
    elem.Set(k_pageHeight, Napi::Number::New(env, r.page_height));
    elem.Set(k_sequence, Napi::Number::New(env, static_cast<double>(r.sequence)));
    // Absent: the span's font could not be resolved.
    elem.Set(k_provenance, r.provenance.ptr ? BorrowedString(env, r.provenance) : env.Null());
    result.Set(i, elem);
  }
  pdf_oxide_elements_free(elements);
  return result;
}

// A C string from a *_to_json call as a JS string; the list is freed by the
// caller.
static Napi::Value TakeJson(Napi::Env env, char* json, int errorCode) {
  if (errorCode != 0 || !json) {
    if (json) free_string(json);
    throw Napi::Error::New(env, getErrorMessage(errorCode != 0 ? errorCode : 5));
  }
  Napi::String out = Napi::String::New(env, json);
  free_string(json);
  return out;
}

// A page's text spans as the C ABI's JSON array (pdf_oxide_elements_to_json).
Napi::Value GetPageElementsJson(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int32_t order = info.Length() > 2 && info[2].IsNumber() ? info[2].As<Napi::Number>().Int32Value() : 0;
  int errorCode = 0;
  void* elements = pdf_page_get_elements_with_reading_order(handle, pageIndex, order, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!elements) return Napi::String::New(env, "[]");
  char* json = pdf_oxide_elements_to_json(elements, &errorCode);
  pdf_oxide_elements_free(elements);
  return TakeJson(env, json, errorCode);
}

// A page's fonts as the C ABI's JSON array (pdf_oxide_fonts_to_json).
Napi::Value GetEmbeddedFontsJson(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  void* fonts = pdf_document_get_embedded_fonts(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!fonts) return Napi::String::New(env, "[]");
  char* json = pdf_oxide_fonts_to_json(fonts, &errorCode);
  pdf_oxide_font_list_free(fonts);
  return TakeJson(env, json, errorCode);
}

// A page's annotations as the C ABI's JSON array (pdf_oxide_annotations_to_json).
Napi::Value GetPageAnnotationsJson(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  void* annotations = pdf_document_get_page_annotations(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!annotations) return Napi::String::New(env, "[]");
  char* json = pdf_oxide_annotations_to_json(annotations, &errorCode);
  pdf_oxide_annotation_list_free(annotations);
  return TakeJson(env, json, errorCode);
}

// A search result list as the C ABI's JSON array; the list stays the
// caller's to free.
Napi::Value SearchResultsToJson(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsExternal()) {
    throw Napi::TypeError::New(env, "results must be an external pointer");
  }
  void* results = HandleOf(info[0]);
  int errorCode = 0;
  char* json = pdf_oxide_search_results_to_json(results, &errorCode);
  return TakeJson(env, json, errorCode);
}

// The process-wide content-stream operator cap; a negative limit restores
// the default. Returns the previous cap, -1 for the default.
Napi::Value SetMaxOpsPerStream(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsNumber()) {
    throw Napi::TypeError::New(env, "invalid arguments: (limit)");
  }
  int64_t previous = pdf_oxide_set_max_ops_per_stream(info[0].As<Napi::Number>().Int64Value());
  return Napi::Number::New(env, static_cast<double>(previous));
}

// Whether text reads keep U+FFFD for glyphs that map to no character.
// Returns the previous setting.
Napi::Value SetPreserveUnmappedGlyphs(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsBoolean()) {
    throw Napi::TypeError::New(env, "invalid arguments: (preserve)");
  }
  int32_t previous = pdf_oxide_set_preserve_unmapped_glyphs(info[0].As<Napi::Boolean>().Value() ? 1 : 0);
  return Napi::Boolean::New(env, previous != 0);
}

Napi::Value Authenticate(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[1].IsString()) {
    throw Napi::TypeError::New(env, "invalid arguments: (document, password)");
  }
  LOCK_DOC(info, handle);
  std::string password = info[1].As<Napi::String>().Utf8Value();
  int errorCode = 0;
  bool ok = pdf_document_authenticate(handle, password.c_str(), &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Boolean::New(env, ok);
}

// A page box as { x, y, width, height }.
#define PAGE_BOX_FUNCTION(NAME, FFI)                                              \
  Napi::Value NAME(const Napi::CallbackInfo& info) {                              \
    Napi::Env env = info.Env();                                                   \
    if (info.Length() < 2 || !info[1].IsNumber()) {                               \
      throw Napi::TypeError::New(env, "invalid arguments: (document, pageIndex)"); \
    }                                                                             \
    LOCK_DOC(info, handle);                                                       \
    int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();                  \
    float x = 0, y = 0, width = 0, height = 0;                                    \
    int errorCode = 0;                                                            \
    FFI(handle, pageIndex, &x, &y, &width, &height, &errorCode);                  \
    if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));  \
    Napi::Object box = Napi::Object::New(env);                                    \
    box.Set("x", x);                                                              \
    box.Set("y", y);                                                              \
    box.Set("width", width);                                                      \
    box.Set("height", height);                                                    \
    return box;                                                                   \
  }

PAGE_BOX_FUNCTION(GetPageMediaBox, pdf_page_get_media_box)
PAGE_BOX_FUNCTION(GetPageCropBox, pdf_page_get_crop_box)
PAGE_BOX_FUNCTION(GetPageArtBox, pdf_page_get_art_box)
PAGE_BOX_FUNCTION(GetPageBleedBox, pdf_page_get_bleed_box)
PAGE_BOX_FUNCTION(GetPageTrimBox, pdf_page_get_trim_box)
#undef PAGE_BOX_FUNCTION

Napi::Value GetPageWidth(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  float width = pdf_page_get_width(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, width);
}

Napi::Value GetPageHeight(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  float height = pdf_page_get_height(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, height);
}

Napi::Value GetPageRotation(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  int32_t rotation = pdf_page_get_rotation(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return Napi::Number::New(env, rotation);
}

Napi::Value GetEmbeddedFonts(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  void* fonts = pdf_document_get_embedded_fonts(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!fonts) return Napi::Array::New(env, 0);
  int32_t count = pdf_oxide_font_count(fonts);
  Napi::Array result = Napi::Array::New(env, count);
  for (int32_t i = 0; i < count; i++) {
    Napi::Object font = Napi::Object::New(env);
    char* name = pdf_oxide_font_get_name(fonts, i, &errorCode);
    char* type = pdf_oxide_font_get_type(fonts, i, &errorCode);
    char* encoding = pdf_oxide_font_get_encoding(fonts, i, &errorCode);
    font.Set("name", name ? Napi::String::New(env, name) : env.Null());
    font.Set("type", type ? Napi::String::New(env, type) : env.Null());
    font.Set("encoding", encoding ? Napi::String::New(env, encoding) : env.Null());
    font.Set("isEmbedded", Napi::Boolean::New(env, pdf_oxide_font_is_embedded(fonts, i, &errorCode) != 0));
    font.Set("isSubset", Napi::Boolean::New(env, pdf_oxide_font_is_subset(fonts, i, &errorCode) != 0));
    font.Set("size", Napi::Number::New(env, pdf_oxide_font_get_size(fonts, i, &errorCode)));
    if (name) free_string(name);
    if (type) free_string(type);
    if (encoding) free_string(encoding);
    result.Set(i, font);
  }
  pdf_oxide_font_list_free(fonts);
  return result;
}

Napi::Value GetEmbeddedImages(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  void* images = pdf_document_get_embedded_images(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!images) return Napi::Array::New(env, 0);
  int32_t count = pdf_oxide_image_count(images);
  Napi::Array result = Napi::Array::New(env, count);
  for (int32_t i = 0; i < count; i++) {
    Napi::Object img = Napi::Object::New(env);
    img.Set("width", Napi::Number::New(env, pdf_oxide_image_get_width(images, i, &errorCode)));
    img.Set("height", Napi::Number::New(env, pdf_oxide_image_get_height(images, i, &errorCode)));
    char* fmt = pdf_oxide_image_get_format(images, i, &errorCode);
    img.Set("format", fmt ? Napi::String::New(env, fmt) : env.Null());
    if (fmt) free_string(fmt);
    char* cs = pdf_oxide_image_get_colorspace(images, i, &errorCode);
    img.Set("colorspace", cs ? Napi::String::New(env, cs) : env.Null());
    if (cs) free_string(cs);
    img.Set("bitsPerComponent", Napi::Number::New(env, pdf_oxide_image_get_bits_per_component(images, i, &errorCode)));
    errorCode = SetImagePlacement(env, img, images, i);
    if (errorCode != 0) {
      pdf_oxide_image_list_free(images);
      throw Napi::Error::New(env, getErrorMessage(errorCode));
    }
    result.Set(i, img);
  }
  pdf_oxide_image_list_free(images);
  return result;
}

// The images a page paints, read without decoding any of them: the fields
// getEmbeddedImages gives, but no format or data, and whether each is inline.
Napi::Value PageImageHandles(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[1].IsNumber()) throw Napi::TypeError::New(env, "Expected (handle, pageIndex)");
  LOCK_DOC(info, handle);
  int32_t pageIndex = info[1].As<Napi::Number>().Int32Value();
  int errorCode = 0;
  void* list = pdf_document_get_image_handles(handle, pageIndex, &errorCode);
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  if (!list) throw Napi::Error::New(env, getErrorMessage(5));
  // Freed however the function leaves, a JavaScript exception included.
  struct ListGuard {
    void* p;
    ~ListGuard() { pdf_oxide_image_handle_list_free(p); }
  } guard{list};
  int32_t count = pdf_oxide_image_handle_count(list);
  Napi::Array result = Napi::Array::New(env, count);
  for (int32_t i = 0; i < count && errorCode == 0; i++) {
    Napi::Object img = Napi::Object::New(env);
    int32_t width = pdf_oxide_image_handle_get_width(list, i, &errorCode);
    if (errorCode != 0) break;
    int32_t height = pdf_oxide_image_handle_get_height(list, i, &errorCode);
    if (errorCode != 0) break;
    char* cs = pdf_oxide_image_handle_get_colorspace(list, i, &errorCode);
    if (errorCode != 0) break;
    std::string colorspace = cs ? std::string(cs) : std::string();
    bool hasColorspace = cs != nullptr;
    if (cs) free_string(cs);
    img.Set("width", Napi::Number::New(env, width));
    img.Set("height", Napi::Number::New(env, height));
    img.Set("colorspace", hasColorspace ? Napi::String::New(env, colorspace) : env.Null());
    int32_t bpc = pdf_oxide_image_handle_get_bits_per_component(list, i, &errorCode);
    if (errorCode != 0) break;
    img.Set("bitsPerComponent", Napi::Number::New(env, bpc));
    float bx = 0, by = 0, bw = 0, bh = 0;
    pdf_oxide_image_handle_get_bbox(list, i, &bx, &by, &bw, &bh, &errorCode);
    if (errorCode != 0) break;
    Napi::Object bbox = Napi::Object::New(env);
    bbox.Set("x", Napi::Number::New(env, bx));
    bbox.Set("y", Napi::Number::New(env, by));
    bbox.Set("width", Napi::Number::New(env, bw));
    bbox.Set("height", Napi::Number::New(env, bh));
    img.Set("bbox", bbox);
    int32_t rotation = pdf_oxide_image_handle_get_rotation(list, i, &errorCode);
    if (errorCode != 0) break;
    img.Set("rotation", Napi::Number::New(env, rotation));
    float m[6] = {0, 0, 0, 0, 0, 0};
    pdf_oxide_image_handle_get_matrix(list, i, m, &errorCode);
    if (errorCode != 0) break;
    Napi::Array matrix = Napi::Array::New(env, 6);
    for (uint32_t k = 0; k < 6; k++) matrix.Set(k, Napi::Number::New(env, m[k]));
    img.Set("matrix", matrix);
    bool isInline = pdf_oxide_image_handle_is_inline(list, i, &errorCode);
    if (errorCode != 0) break;
    img.Set("isInline", Napi::Boolean::New(env, isInline));
    result.Set(i, img);
  }
  if (errorCode != 0) throw Napi::Error::New(env, getErrorMessage(errorCode));
  return result;
}

// ============================================================
// Initialize the addon
// ============================================================

Napi::Object Init(Napi::Env env, Napi::Object exports) {
  // Logging
  exports.Set("setLogLevel", Napi::Function::New(env, SetLogLevel));
  exports.Set("getLogLevel", Napi::Function::New(env, GetLogLevel));
  exports.Set("prefetchModels", Napi::Function::New(env, PrefetchModels));
  exports.Set("modelManifest", Napi::Function::New(env, ModelManifest));
  exports.Set("prefetchAvailable", Napi::Function::New(env, PrefetchAvailable));

  // Crypto provider — runtime FIPS opt-in.
  exports.Set("getActiveCryptoProvider", Napi::Function::New(env, GetActiveCryptoProvider));
  exports.Set("isFipsCryptoAvailable", Napi::Function::New(env, IsFipsCryptoAvailable));
  exports.Set("useFipsCryptoProvider", Napi::Function::New(env, UseFipsCryptoProvider));
  exports.Set("setCryptoPolicy", Napi::Function::New(env, SetCryptoPolicy));
  exports.Set("cryptoPolicy", Napi::Function::New(env, CryptoPolicy));
  exports.Set("cryptoInventory", Napi::Function::New(env, CryptoInventory));
  exports.Set("cryptoCbom", Napi::Function::New(env, CryptoCbom));

  // Document Operations
  exports.Set("openDocument", Napi::Function::New(env, OpenDocument));
  exports.Set("openFromBuffer", Napi::Function::New(env, OpenFromBuffer));
  exports.Set("openWithPassword", Napi::Function::New(env, OpenWithPassword));
  exports.Set("closeDocument", Napi::Function::New(env, CloseDocument));
  exports.Set("getPageCount", Napi::Function::New(env, GetPageCount));
  exports.Set("getVersion", Napi::Function::New(env, GetVersion));
  exports.Set("hasStructureTree", Napi::Function::New(env, HasStructureTree));
  exports.Set("extractText", Napi::Function::New(env, ExtractText));
  exports.Set("classifyPage", Napi::Function::New(env, ClassifyPage));
  exports.Set("classifyDocument", Napi::Function::New(env, ClassifyDocument));
  exports.Set("structuredWarnings", Napi::Function::New(env, StructuredWarnings));
  exports.Set("takeStructuredWarnings", Napi::Function::New(env, TakeStructuredWarnings));
  exports.Set("extractTextAuto", Napi::Function::New(env, ExtractTextAuto));
  exports.Set("extractPageAuto", Napi::Function::New(env, ExtractPageAuto));
  exports.Set("toMarkdown", Napi::Function::New(env, ToMarkdown));
  exports.Set("toHtml", Napi::Function::New(env, ToHtml));
  exports.Set("toPlainText", Napi::Function::New(env, ToPlainText));
  exports.Set("toMarkdownAll", Napi::Function::New(env, ToMarkdownAll));

  // Search Operations
  exports.Set("searchPage", Napi::Function::New(env, SearchPage));
  exports.Set("searchAll", Napi::Function::New(env, SearchAll));
  exports.Set("prepareSearch", Napi::Function::New(env, PrepareSearch));
  exports.Set("clearSearchIndex", Napi::Function::New(env, ClearSearchIndex));
  exports.Set("searchResultCount", Napi::Function::New(env, SearchResultCount));
  exports.Set("searchResultGet", Napi::Function::New(env, SearchResultGet));
  exports.Set("searchResultFree", Napi::Function::New(env, SearchResultFree));

  // Rendering Operations
  exports.Set("renderPage", Napi::Function::New(env, RenderPage));
  exports.Set("renderPageWithOptions", Napi::Function::New(env, RenderPageWithOptions));
  exports.Set("renderThumbnail", Napi::Function::New(env, RenderThumbnail));
  exports.Set("freeRenderedImage", Napi::Function::New(env, FreeRenderedImage));

  // OCR Operations
  exports.Set("createOCREngine", Napi::Function::New(env, CreateOCREngine));
  exports.Set("freeOCREngine", Napi::Function::New(env, FreeOCREngine));
  exports.Set("pageNeedsOCR", Napi::Function::New(env, PageNeedsOCR));
  exports.Set("ocrExtractText", Napi::Function::New(env, OCRExtractText));

  // Compliance Operations
  exports.Set("validatePdfA", Napi::Function::New(env, ValidatePdfA));
  exports.Set("pdfAIsCompliant", Napi::Function::New(env, PdfAIsCompliant));
  exports.Set("pdfAGetReport", Napi::Function::New(env, PdfAGetReport));
  exports.Set("freePdfAResults", Napi::Function::New(env, FreePdfAResults));

  // Signature Operations (comprehensive)
  exports.Set("getSignatureCount", Napi::Function::New(env, GetSignatureCount));
  exports.Set("getSignatureInfo", Napi::Function::New(env, GetSignatureInfo));
  exports.Set("verifyAllSignatures", Napi::Function::New(env, VerifyAllSignatures));
  exports.Set("signatureVerify", Napi::Function::New(env, SignatureVerify));
  exports.Set("signatureVerifyDetached", Napi::Function::New(env, SignatureVerifyDetached));

  // Detailed Annotation Accessors
  exports.Set("getAnnotationsDetailed", Napi::Function::New(env, GetAnnotationsDetailed));

  // Rendering variants
  exports.Set("estimateRenderTime", Napi::Function::New(env, EstimateRenderTime));
  exports.Set("renderPageZoom", Napi::Function::New(env, RenderPageZoom));
  exports.Set("renderPageFit", Napi::Function::New(env, RenderPageFit));
  exports.Set("renderPageRaw", Napi::Function::New(env, RenderPageRaw));
  exports.Set("saveRenderedImage", Napi::Function::New(env, SaveRenderedImage));
  exports.Set("renderedImageWidth", Napi::Function::New(env, RenderedImageWidth));
  exports.Set("renderedImageHeight", Napi::Function::New(env, RenderedImageHeight));

  // Barcode Operations
  exports.Set("generateQRCode", Napi::Function::New(env, GenerateQRCode));
  exports.Set("generateBarcode", Napi::Function::New(env, GenerateBarcode));
  exports.Set("barcodeGetSVG", Napi::Function::New(env, BarcodeGetSVG));
  exports.Set("freeBarcode", Napi::Function::New(env, FreeBarcode));

  // Document Editor Operations
  exports.Set("editorOpen", Napi::Function::New(env, EditorOpen));
  exports.Set("editorFree", Napi::Function::New(env, EditorFree));
  exports.Set("editorSave", Napi::Function::New(env, EditorSave));
  exports.Set("editorGetPageCount", Napi::Function::New(env, EditorGetPageCount));
  exports.Set("editorIsModified", Napi::Function::New(env, EditorIsModified));
  exports.Set("editorSetTitle", Napi::Function::New(env, EditorSetTitle));
  exports.Set("editorSetAuthor", Napi::Function::New(env, EditorSetAuthor));
  exports.Set("editorDeletePage", Napi::Function::New(env, EditorDeletePage));
  exports.Set("editorMovePage", Napi::Function::New(env, EditorMovePage));
  exports.Set("editorSetPageRotation", Napi::Function::New(env, EditorSetPageRotation));
  exports.Set("editorAllowInvalidatingSignatures", Napi::Function::New(env, EditorAllowInvalidatingSignatures));
  exports.Set("editorAllowChangesCertificationForbids", Napi::Function::New(env, EditorAllowChangesCertificationForbids));
  exports.Set("editorMergeFrom", Napi::Function::New(env, EditorMergeFrom));
  exports.Set("editorFlattenForms", Napi::Function::New(env, EditorFlattenForms));
  exports.Set("editorFlattenWarnings", Napi::Function::New(env, EditorFlattenWarnings));
  exports.Set("editorFlattenAnnotations", Napi::Function::New(env, EditorFlattenAnnotations));
  // Missing Document Editor
  exports.Set("editorGetCreationDate", Napi::Function::New(env, EditorGetCreationDate));
  exports.Set("editorGetProducer", Napi::Function::New(env, EditorGetProducer));
  exports.Set("editorGetVersion", Napi::Function::New(env, EditorGetVersion));
  exports.Set("editorSaveEncrypted", Napi::Function::New(env, EditorSaveEncrypted));
  exports.Set("editorSetCreationDate", Napi::Function::New(env, EditorSetCreationDate));
  exports.Set("editorSetFormFieldValue", Napi::Function::New(env, EditorSetFormFieldValue));
  exports.Set("editorSetSubject", Napi::Function::New(env, EditorSetSubject));
  exports.Set("editorSetProducer", Napi::Function::New(env, EditorSetProducer));
  exports.Set("editorFlattenFormsOnPage", Napi::Function::New(env, EditorFlattenFormsOnPage));
  // New methods (v0.3.39)
  exports.Set("editorOpenFromBytes", Napi::Function::New(env, EditorOpenFromBytes));
  exports.Set("editorSaveToBytes", Napi::Function::New(env, EditorSaveToBytes));
  exports.Set("editorSaveToBytesWithOptions", Napi::Function::New(env, EditorSaveToBytesWithOptions));
  exports.Set("editorGetKeywords", Napi::Function::New(env, EditorGetKeywords));
  exports.Set("editorSetKeywords", Napi::Function::New(env, EditorSetKeywords));
  exports.Set("editorMergeFromBytes", Napi::Function::New(env, EditorMergeFromBytes));
  exports.Set("editorEmbedFile", Napi::Function::New(env, EditorEmbedFile));
  exports.Set("editorApplyPageRedactions", Napi::Function::New(env, EditorApplyPageRedactions));
  exports.Set("editorApplyAllRedactions", Napi::Function::New(env, EditorApplyAllRedactions));
  exports.Set("redactionAdd", Napi::Function::New(env, RedactionAdd));
  exports.Set("redactionCount", Napi::Function::New(env, RedactionCount));
  exports.Set("redactionApply", Napi::Function::New(env, RedactionApply));
  exports.Set("redactionScrubMetadata", Napi::Function::New(env, RedactionScrubMetadata));
  exports.Set("editorRotateAllPages", Napi::Function::New(env, EditorRotateAllPages));
  exports.Set("editorRotatePageBy", Napi::Function::New(env, EditorRotatePageBy));
  exports.Set("editorGetPageMediaBox", Napi::Function::New(env, EditorGetPageMediaBox));
  exports.Set("editorSetPageMediaBox", Napi::Function::New(env, EditorSetPageMediaBox));
  exports.Set("editorGetPageCropBox", Napi::Function::New(env, EditorGetPageCropBox));
  exports.Set("editorSetPageCropBox", Napi::Function::New(env, EditorSetPageCropBox));
  exports.Set("editorEraseRegions", Napi::Function::New(env, EditorEraseRegions));
  exports.Set("editorClearEraseRegions", Napi::Function::New(env, EditorClearEraseRegions));
  exports.Set("editorIsPageMarkedForFlatten", Napi::Function::New(env, EditorIsPageMarkedForFlatten));
  exports.Set("editorUnmarkPageForFlatten", Napi::Function::New(env, EditorUnmarkPageForFlatten));
  exports.Set("editorIsPageMarkedForRedaction", Napi::Function::New(env, EditorIsPageMarkedForRedaction));
  exports.Set("editorUnmarkPageForRedaction", Napi::Function::New(env, EditorUnmarkPageForRedaction));
  exports.Set("editorExtractPagesToBytes", Napi::Function::New(env, EditorExtractPagesToBytes));

  // PDF Document Editing (artifact removal, signing, form data)
  exports.Set("documentEraseArtifacts", Napi::Function::New(env, DocumentEraseArtifacts));
  exports.Set("documentEraseFooter", Napi::Function::New(env, DocumentEraseFooter));
  exports.Set("documentEraseHeader", Napi::Function::New(env, DocumentEraseHeader));
  exports.Set("documentExportFormData", Napi::Function::New(env, DocumentExportFormData));
  exports.Set("documentRemoveArtifacts", Napi::Function::New(env, DocumentRemoveArtifacts));
  exports.Set("documentRemoveFooters", Napi::Function::New(env, DocumentRemoveFooters));
  exports.Set("documentRemoveHeaders", Napi::Function::New(env, DocumentRemoveHeaders));
  exports.Set("documentSign", Napi::Function::New(env, DocumentSign));
  exports.Set("signPdfBytes", Napi::Function::New(env, SignPdfBytes));
  exports.Set("signPdfBytesIntoField", Napi::Function::New(env, SignPdfBytesIntoField));
  exports.Set("certificateFree", Napi::Function::New(env, CertificateFree));
  exports.Set("signPdfBytesPades", Napi::Function::New(env, SignPdfBytesPades));
  exports.Set("signatureGetPadesLevel", Napi::Function::New(env, SignatureGetPadesLevel));
  exports.Set("documentGetDss", Napi::Function::New(env, DocumentGetDss));
  exports.Set("documentHasTimestamp", Napi::Function::New(env, DocumentHasTimestamp));

  // Regional Extraction
  exports.Set("extractImagesInRect", Napi::Function::New(env, ExtractImagesInRect));
  exports.Set("extractLinesInRect", Napi::Function::New(env, ExtractLinesInRect));
  exports.Set("extractPaths", Napi::Function::New(env, ExtractPaths));
  exports.Set("extractTablesInRect", Napi::Function::New(env, ExtractTablesInRect));
  exports.Set("extractTextInRect", Napi::Function::New(env, ExtractTextInRect));
  exports.Set("extractWordsInRect", Napi::Function::New(env, ExtractWordsInRect));
  exports.Set("getPageAnnotations", Napi::Function::New(env, GetPageAnnotations));

  // PDF Creation
  exports.Set("editorImportFdfBytes", Napi::Function::New(env, EditorImportFdfBytes));
  exports.Set("editorImportXfdfBytes", Napi::Function::New(env, EditorImportXfdfBytes));
  exports.Set("pdfFromHtml", Napi::Function::New(env, PdfFromHtml));
  exports.Set("pdfFromImage", Napi::Function::New(env, PdfFromImage));
  exports.Set("pdfFromImageBytes", Napi::Function::New(env, PdfFromImageBytes));
  exports.Set("pdfFromMarkdown", Napi::Function::New(env, PdfFromMarkdown));
  exports.Set("pdfFromText", Napi::Function::New(env, PdfFromText));
  exports.Set("pdfMerge", Napi::Function::New(env, PdfMerge));

  // Saving + lifecycle
  exports.Set("pdfSave", Napi::Function::New(env, PdfSave));
  exports.Set("pdfSaveToBytes", Napi::Function::New(env, PdfSaveToBytes));
  exports.Set("pdfFree", Napi::Function::New(env, [](const Napi::CallbackInfo& info) -> Napi::Value {
    void* handle = TakeOwned(info[0]);
    if (handle) pdf_free(handle);
    return info.Env().Undefined();
  }));
  exports.Set("pdfGetPageCount", Napi::Function::New(env, [](const Napi::CallbackInfo& info) -> Napi::Value {
    void* handle = HandleOf(info[0]);
    int errorCode = 0;
    int32_t count = pdf_get_page_count(handle, &errorCode);
    if (errorCode != 0) {
      Napi::Error::New(info.Env(), "Failed to get page count").ThrowAsJavaScriptException();
      return info.Env().Undefined();
    }
    return Napi::Number::New(info.Env(), count);
  }));

  // Rendering (additional)
  exports.Set("pdfCreateRenderer", Napi::Function::New(env, PdfCreateRenderer));
  exports.Set("pdfGetRenderedImageData", Napi::Function::New(env, PdfGetRenderedImageData));
  exports.Set("pdfGetRenderedImageHeight", Napi::Function::New(env, PdfGetRenderedImageHeight));
  exports.Set("pdfGetRenderedImageWidth", Napi::Function::New(env, PdfGetRenderedImageWidth));
  exports.Set("pdfRendererFree", Napi::Function::New(env, PdfRendererFree));
  exports.Set("pdfRenderPageRegion", Napi::Function::New(env, PdfRenderPageRegion));

  // Barcode (additional)
  exports.Set("barcodeGetConfidence", Napi::Function::New(env, BarcodeGetConfidence));
  exports.Set("barcodeGetData", Napi::Function::New(env, BarcodeGetData));
  exports.Set("barcodeGetFormat", Napi::Function::New(env, BarcodeGetFormat));

  // Timestamp/TSA
  exports.Set("certificateGetValidity", Napi::Function::New(env, CertificateGetValidity));
  exports.Set("certificateLoadFromBytes", Napi::Function::New(env, CertificateLoadFromBytes));
  exports.Set("certificateLoadFromPem", Napi::Function::New(env, CertificateLoadFromPem));
  exports.Set("signatureAddTimestamp", Napi::Function::New(env, SignatureAddTimestamp));
  exports.Set("signatureGetTimestamp", Napi::Function::New(env, SignatureGetTimestamp));
  exports.Set("signatureHasTimestamp", Napi::Function::New(env, SignatureHasTimestamp));
  exports.Set("timestampFree", Napi::Function::New(env, TimestampFree));
  exports.Set("timestampGetHashAlgorithm", Napi::Function::New(env, TimestampGetHashAlgorithm));
  exports.Set("timestampGetMessageImprint", Napi::Function::New(env, TimestampGetMessageImprint));
  exports.Set("timestampGetPolicyOid", Napi::Function::New(env, TimestampGetPolicyOid));
  exports.Set("timestampGetSerial", Napi::Function::New(env, TimestampGetSerial));
  exports.Set("timestampGetTime", Napi::Function::New(env, TimestampGetTime));
  exports.Set("timestampGetToken", Napi::Function::New(env, TimestampGetToken));
  exports.Set("timestampGetTsaName", Napi::Function::New(env, TimestampGetTsaName));
  exports.Set("timestampParse", Napi::Function::New(env, TimestampParse));
  exports.Set("timestampVerify", Napi::Function::New(env, TimestampVerify));
  exports.Set("tsaClientCreate", Napi::Function::New(env, TsaClientCreate));
  exports.Set("tsaClientFree", Napi::Function::New(env, TsaClientFree));
  exports.Set("tsaRequestTimestamp", Napi::Function::New(env, TsaRequestTimestamp));
  exports.Set("tsaRequestTimestampHash", Napi::Function::New(env, TsaRequestTimestampHash));

  // Compliance (additional)
  exports.Set("validatePdfALevel", Napi::Function::New(env, ValidatePdfALevel));
  exports.Set("validatePdfXLevel", Napi::Function::New(env, ValidatePdfXLevel));
  exports.Set("validatePdfUA", Napi::Function::New(env, ValidatePdfUA));
  exports.Set("convertToPdfA", Napi::Function::New(env, ConvertToPdfA));
  exports.Set("documentGetSourceBytes", Napi::Function::New(env, DocumentGetSourceBytes));

  // Page/Element/Accessor
  exports.Set("getPageElements", Napi::Function::New(env, GetPageElements));
  exports.Set("getPageElementsJson", Napi::Function::New(env, GetPageElementsJson));
  exports.Set("getEmbeddedFontsJson", Napi::Function::New(env, GetEmbeddedFontsJson));
  exports.Set("getPageAnnotationsJson", Napi::Function::New(env, GetPageAnnotationsJson));
  exports.Set("searchResultsToJson", Napi::Function::New(env, SearchResultsToJson));
  exports.Set("setMaxOpsPerStream", Napi::Function::New(env, SetMaxOpsPerStream));
  exports.Set("setPreserveUnmappedGlyphs", Napi::Function::New(env, SetPreserveUnmappedGlyphs));
  exports.Set("getPageWidth", Napi::Function::New(env, GetPageWidth));
  exports.Set("getPageHeight", Napi::Function::New(env, GetPageHeight));
  exports.Set("getPageRotation", Napi::Function::New(env, GetPageRotation));
  exports.Set("getEmbeddedFonts", Napi::Function::New(env, GetEmbeddedFonts));
  exports.Set("getEmbeddedImages", Napi::Function::New(env, GetEmbeddedImages));
  exports.Set("pageImageHandles", Napi::Function::New(env, PageImageHandles));

  // Form Fields
  exports.Set("getFormFields", Napi::Function::New(env, GetFormFields));

  // Advanced Extraction
  exports.Set("extractWords", Napi::Function::New(env, ExtractWords));
  exports.Set("extractChars", Napi::Function::New(env, ExtractChars));
  exports.Set("extractTextLines", Napi::Function::New(env, ExtractTextLines));
  exports.Set("extractTables", Napi::Function::New(env, ExtractTables));

  // Full Document Conversion + Properties
  exports.Set("extractAllText", Napi::Function::New(env, ExtractAllText));
  exports.Set("toHtmlAll", Napi::Function::New(env, ToHtmlAll));
  exports.Set("toPlainTextAll", Napi::Function::New(env, ToPlainTextAll));
  exports.Set("toDocxBytes", Napi::Function::New(env, ToDocxBytes));
  exports.Set("toPptxBytes", Napi::Function::New(env, ToPptxBytes));
  exports.Set("toXlsxBytes", Napi::Function::New(env, ToXlsxBytes));
  exports.Set("openFromDocxBytes", Napi::Function::New(env, OpenFromDocxBytes));
  exports.Set("openFromPptxBytes", Napi::Function::New(env, OpenFromPptxBytes));
  exports.Set("openFromXlsxBytes", Napi::Function::New(env, OpenFromXlsxBytes));
  exports.Set("isEncrypted", Napi::Function::New(env, IsEncrypted));
  exports.Set("authenticate", Napi::Function::New(env, Authenticate));
  exports.Set("getPageMediaBox", Napi::Function::New(env, GetPageMediaBox));
  exports.Set("getPageCropBox", Napi::Function::New(env, GetPageCropBox));
  exports.Set("getPageArtBox", Napi::Function::New(env, GetPageArtBox));
  exports.Set("getPageBleedBox", Napi::Function::New(env, GetPageBleedBox));
  exports.Set("getPageTrimBox", Napi::Function::New(env, GetPageTrimBox));
  exports.Set("getPageLabels", Napi::Function::New(env, GetPageLabels));
  exports.Set("getXmpMetadata", Napi::Function::New(env, GetXmpMetadata));
  exports.Set("extractTextWithOptions", Napi::Function::New(env, ExtractTextWithOptions));
  exports.Set("extractStructuredJson", Napi::Function::New(env, ExtractStructuredJson));
  exports.Set("getLayersJson", Napi::Function::New(env, GetLayersJson));
  exports.Set("getPageInksJson", Napi::Function::New(env, GetPageInksJson));
  exports.Set("getDocumentInfoJson", Napi::Function::New(env, GetDocumentInfoJson));
  exports.Set("getViewerSettingsJson", Napi::Function::New(env, GetViewerSettingsJson));
  exports.Set("getOpenActionJson", Napi::Function::New(env, GetOpenActionJson));
  exports.Set("getOutline", Napi::Function::New(env, GetOutline));
  exports.Set("readJson", Napi::Function::New(env, ReadJson));
  exports.Set("convertWithOptions", Napi::Function::New(env, ConvertWithOptions));
  exports.Set("planSplitByBookmarks", Napi::Function::New(env, PlanSplitByBookmarks));

  // XFA Operations
  exports.Set("hasXFA", Napi::Function::New(env, HasXFA));

  // ==========================================================================
  // Write-side API — see end of file for function definitions
  // ==========================================================================
  extern Napi::Value EmbeddedFontFromFile(const Napi::CallbackInfo&);
  extern Napi::Value EmbeddedFontFromBytes(const Napi::CallbackInfo&);
  extern Napi::Value EmbeddedFontFree(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderCreate(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderFree(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderSetTitle(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderSetAuthor(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderSetSubject(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderSetKeywords(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderSetCreator(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderOnOpen(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderTaggedPdfUa1(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderLanguage(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderRoleMap(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderNamedDestination(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderRegisterEmbeddedFont(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderA4Page(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderLetterPage(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderPage(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderFont(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderAt(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderText(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderHeading(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderParagraph(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderSpace(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderHorizontalRule(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderLinkUrl(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderLinkPage(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderLinkNamed(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderLinkJavascript(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderOnOpen(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderOnClose(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderFieldKeystroke(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderFieldFormat(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderFieldValidate(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderFieldCalculate(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderHighlight(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderUnderline(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStrikeout(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderSquiggly(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStickyNote(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStickyNoteAt(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderWatermark(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderWatermarkConfidential(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderWatermarkDraft(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStamp(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderFreetext(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderTextField(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderCheckbox(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderComboBox(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderRadioGroup(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderPushButton(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderSignatureField(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderFootnote(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderColumns(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderInline(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderInlineBold(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderInlineItalic(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderInlineColor(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderNewline(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderBarcode1d(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderBarcodeQr(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderImage(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderImageWithAlt(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderImageArtifact(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderRect(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderFilledRect(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderLine(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStrokeRect(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStrokeLine(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStrokeRectDashed(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStrokeLineDashed(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderTextInRect(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderNewPageSameSize(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderTable(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStreamingTableBeginV2(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStreamingTablePushRow(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStreamingTablePushRowV2(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStreamingTableSetBatchSize(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStreamingTablePendingRowCount(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStreamingTableBatchCount(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStreamingTableFlush(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderStreamingTableFinish(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderDone(const Napi::CallbackInfo&);
  extern Napi::Value PageBuilderFree(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderBuild(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderSave(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderSaveEncrypted(const Napi::CallbackInfo&);
  extern Napi::Value DocumentBuilderToBytesEncrypted(const Napi::CallbackInfo&);
  extern Napi::Value PdfFromHtmlCss(const Napi::CallbackInfo&);
  extern Napi::Value PdfFromHtmlCssWithFonts(const Napi::CallbackInfo&);

  exports.Set("embeddedFontFromFile", Napi::Function::New(env, EmbeddedFontFromFile));
  exports.Set("embeddedFontFromBytes", Napi::Function::New(env, EmbeddedFontFromBytes));
  exports.Set("embeddedFontFree", Napi::Function::New(env, EmbeddedFontFree));
  exports.Set("documentBuilderCreate", Napi::Function::New(env, DocumentBuilderCreate));
  exports.Set("documentBuilderFree", Napi::Function::New(env, DocumentBuilderFree));
  exports.Set("documentBuilderSetTitle", Napi::Function::New(env, DocumentBuilderSetTitle));
  exports.Set("documentBuilderSetAuthor", Napi::Function::New(env, DocumentBuilderSetAuthor));
  exports.Set("documentBuilderSetSubject", Napi::Function::New(env, DocumentBuilderSetSubject));
  exports.Set("documentBuilderSetKeywords", Napi::Function::New(env, DocumentBuilderSetKeywords));
  exports.Set("documentBuilderSetCreator", Napi::Function::New(env, DocumentBuilderSetCreator));
  exports.Set("documentBuilderOnOpen", Napi::Function::New(env, DocumentBuilderOnOpen));
  exports.Set("documentBuilderTaggedPdfUa1", Napi::Function::New(env, DocumentBuilderTaggedPdfUa1));
  exports.Set("documentBuilderLanguage", Napi::Function::New(env, DocumentBuilderLanguage));
  exports.Set("documentBuilderRoleMap", Napi::Function::New(env, DocumentBuilderRoleMap));
  exports.Set("documentBuilderNamedDestination", Napi::Function::New(env, DocumentBuilderNamedDestination));
  exports.Set("documentBuilderRegisterEmbeddedFont", Napi::Function::New(env, DocumentBuilderRegisterEmbeddedFont));
  exports.Set("documentBuilderA4Page", Napi::Function::New(env, DocumentBuilderA4Page));
  exports.Set("documentBuilderLetterPage", Napi::Function::New(env, DocumentBuilderLetterPage));
  exports.Set("documentBuilderPage", Napi::Function::New(env, DocumentBuilderPage));
  exports.Set("pageBuilderFont", Napi::Function::New(env, PageBuilderFont));
  exports.Set("pageBuilderAt", Napi::Function::New(env, PageBuilderAt));
  exports.Set("pageBuilderText", Napi::Function::New(env, PageBuilderText));
  exports.Set("pageBuilderHeading", Napi::Function::New(env, PageBuilderHeading));
  exports.Set("pageBuilderParagraph", Napi::Function::New(env, PageBuilderParagraph));
  exports.Set("pageBuilderSpace", Napi::Function::New(env, PageBuilderSpace));
  exports.Set("pageBuilderHorizontalRule", Napi::Function::New(env, PageBuilderHorizontalRule));
  exports.Set("pageBuilderLinkUrl", Napi::Function::New(env, PageBuilderLinkUrl));
  exports.Set("pageBuilderLinkPage", Napi::Function::New(env, PageBuilderLinkPage));
  exports.Set("pageBuilderLinkNamed", Napi::Function::New(env, PageBuilderLinkNamed));
  exports.Set("pageBuilderLinkJavascript", Napi::Function::New(env, PageBuilderLinkJavascript));
  exports.Set("pageBuilderOnOpen", Napi::Function::New(env, PageBuilderOnOpen));
  exports.Set("pageBuilderOnClose", Napi::Function::New(env, PageBuilderOnClose));
  exports.Set("pageBuilderFieldKeystroke", Napi::Function::New(env, PageBuilderFieldKeystroke));
  exports.Set("pageBuilderFieldFormat", Napi::Function::New(env, PageBuilderFieldFormat));
  exports.Set("pageBuilderFieldValidate", Napi::Function::New(env, PageBuilderFieldValidate));
  exports.Set("pageBuilderFieldCalculate", Napi::Function::New(env, PageBuilderFieldCalculate));
  exports.Set("pageBuilderHighlight", Napi::Function::New(env, PageBuilderHighlight));
  exports.Set("pageBuilderUnderline", Napi::Function::New(env, PageBuilderUnderline));
  exports.Set("pageBuilderStrikeout", Napi::Function::New(env, PageBuilderStrikeout));
  exports.Set("pageBuilderSquiggly", Napi::Function::New(env, PageBuilderSquiggly));
  exports.Set("pageBuilderStickyNote", Napi::Function::New(env, PageBuilderStickyNote));
  exports.Set("pageBuilderStickyNoteAt", Napi::Function::New(env, PageBuilderStickyNoteAt));
  exports.Set("pageBuilderWatermark", Napi::Function::New(env, PageBuilderWatermark));
  exports.Set("pageBuilderWatermarkConfidential", Napi::Function::New(env, PageBuilderWatermarkConfidential));
  exports.Set("pageBuilderWatermarkDraft", Napi::Function::New(env, PageBuilderWatermarkDraft));
  exports.Set("pageBuilderStamp", Napi::Function::New(env, PageBuilderStamp));
  exports.Set("pageBuilderFreetext", Napi::Function::New(env, PageBuilderFreetext));
  exports.Set("pageBuilderTextField", Napi::Function::New(env, PageBuilderTextField));
  exports.Set("pageBuilderCheckbox", Napi::Function::New(env, PageBuilderCheckbox));
  exports.Set("pageBuilderComboBox", Napi::Function::New(env, PageBuilderComboBox));
  exports.Set("pageBuilderRadioGroup", Napi::Function::New(env, PageBuilderRadioGroup));
  exports.Set("pageBuilderPushButton", Napi::Function::New(env, PageBuilderPushButton));
  exports.Set("pageBuilderSignatureField", Napi::Function::New(env, PageBuilderSignatureField));
  exports.Set("pageBuilderFootnote", Napi::Function::New(env, PageBuilderFootnote));
  exports.Set("pageBuilderColumns", Napi::Function::New(env, PageBuilderColumns));
  exports.Set("pageBuilderInline", Napi::Function::New(env, PageBuilderInline));
  exports.Set("pageBuilderInlineBold", Napi::Function::New(env, PageBuilderInlineBold));
  exports.Set("pageBuilderInlineItalic", Napi::Function::New(env, PageBuilderInlineItalic));
  exports.Set("pageBuilderInlineColor", Napi::Function::New(env, PageBuilderInlineColor));
  exports.Set("pageBuilderNewline", Napi::Function::New(env, PageBuilderNewline));
  exports.Set("pageBuilderBarcode1d", Napi::Function::New(env, PageBuilderBarcode1d));
  exports.Set("pageBuilderBarcodeQr", Napi::Function::New(env, PageBuilderBarcodeQr));
  exports.Set("pageBuilderImage", Napi::Function::New(env, PageBuilderImage));
  exports.Set("pageBuilderImageWithAlt", Napi::Function::New(env, PageBuilderImageWithAlt));
  exports.Set("pageBuilderImageArtifact", Napi::Function::New(env, PageBuilderImageArtifact));
  exports.Set("pageBuilderRect", Napi::Function::New(env, PageBuilderRect));
  exports.Set("pageBuilderFilledRect", Napi::Function::New(env, PageBuilderFilledRect));
  exports.Set("pageBuilderLine", Napi::Function::New(env, PageBuilderLine));
  exports.Set("pageBuilderStrokeRect", Napi::Function::New(env, PageBuilderStrokeRect));
  exports.Set("pageBuilderStrokeLine", Napi::Function::New(env, PageBuilderStrokeLine));
  exports.Set("pageBuilderStrokeRectDashed", Napi::Function::New(env, PageBuilderStrokeRectDashed));
  exports.Set("pageBuilderStrokeLineDashed", Napi::Function::New(env, PageBuilderStrokeLineDashed));
  exports.Set("pageBuilderTextInRect", Napi::Function::New(env, PageBuilderTextInRect));
  exports.Set("pageBuilderNewPageSameSize", Napi::Function::New(env, PageBuilderNewPageSameSize));
  exports.Set("pageBuilderTable", Napi::Function::New(env, PageBuilderTable));
  exports.Set("pageBuilderStreamingTableBeginV2", Napi::Function::New(env, PageBuilderStreamingTableBeginV2));
  exports.Set("pageBuilderStreamingTablePushRow", Napi::Function::New(env, PageBuilderStreamingTablePushRow));
  exports.Set("pageBuilderStreamingTablePushRowV2", Napi::Function::New(env, PageBuilderStreamingTablePushRowV2));
  exports.Set("pageBuilderStreamingTableSetBatchSize", Napi::Function::New(env, PageBuilderStreamingTableSetBatchSize));
  exports.Set("pageBuilderStreamingTablePendingRowCount", Napi::Function::New(env, PageBuilderStreamingTablePendingRowCount));
  exports.Set("pageBuilderStreamingTableBatchCount", Napi::Function::New(env, PageBuilderStreamingTableBatchCount));
  exports.Set("pageBuilderStreamingTableFlush", Napi::Function::New(env, PageBuilderStreamingTableFlush));
  exports.Set("pageBuilderStreamingTableFinish", Napi::Function::New(env, PageBuilderStreamingTableFinish));
  exports.Set("pageBuilderDone", Napi::Function::New(env, PageBuilderDone));
  exports.Set("pageBuilderFree", Napi::Function::New(env, PageBuilderFree));
  exports.Set("documentBuilderBuild", Napi::Function::New(env, DocumentBuilderBuild));
  exports.Set("documentBuilderSave", Napi::Function::New(env, DocumentBuilderSave));
  exports.Set("documentBuilderSaveEncrypted", Napi::Function::New(env, DocumentBuilderSaveEncrypted));
  exports.Set("documentBuilderToBytesEncrypted", Napi::Function::New(env, DocumentBuilderToBytesEncrypted));
  exports.Set("pdfFromHtmlCss", Napi::Function::New(env, PdfFromHtmlCss));
  exports.Set("pdfFromHtmlCssWithFonts", Napi::Function::New(env, PdfFromHtmlCssWithFonts));


  return exports;
}

// ============================================================================
// Write-side API implementations
// ============================================================================

namespace {

// --- Small helpers to cut boilerplate --------------------------------------

static void* externPtr(const Napi::CallbackInfo& info, size_t idx, const char* what) {
  if (info.Length() <= idx || !info[idx].IsExternal()) {
    throw Napi::TypeError::New(info.Env(), std::string(what) + " must be an external pointer");
  }
  return HandleOf(info[idx]);
}

// As externPtr, emptying the handle's box: for a free or a consuming call.
static void* externTake(const Napi::CallbackInfo& info, size_t idx, const char* what) {
  if (info.Length() <= idx || !info[idx].IsExternal()) {
    throw Napi::TypeError::New(info.Env(), std::string(what) + " must be an external pointer");
  }
  return TakeOwned(info[idx]);
}

static std::string requireString(const Napi::CallbackInfo& info, size_t idx, const char* name) {
  if (info.Length() <= idx || !info[idx].IsString()) {
    throw Napi::TypeError::New(info.Env(), std::string(name) + " must be a string");
  }
  return info[idx].As<Napi::String>().Utf8Value();
}

static double requireNumber(const Napi::CallbackInfo& info, size_t idx, const char* name) {
  if (info.Length() <= idx || !info[idx].IsNumber()) {
    throw Napi::TypeError::New(info.Env(), std::string(name) + " must be a number");
  }
  return info[idx].As<Napi::Number>().DoubleValue();
}

static void throwOnError(const Napi::Env& env, int errorCode, const char* what) {
  if (errorCode != 0) {
    throw Napi::Error::New(env, std::string(what) + ": " + getErrorMessage(errorCode));
  }
}

}  // namespace

// --- EmbeddedFont ----------------------------------------------------------

Napi::Value EmbeddedFontFromFile(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  std::string path = requireString(info, 0, "path");
  int errorCode = 0;
  void* h = pdf_embedded_font_from_file(path.c_str(), &errorCode);
  throwOnError(env, errorCode, "EmbeddedFont.fromFile");
  if (!h) throw Napi::Error::New(env, "EmbeddedFont.fromFile: null handle");
  return WrapOwned(env, h, pdf_embedded_font_free);
}

Napi::Value EmbeddedFontFromBytes(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsBuffer()) {
    throw Napi::TypeError::New(env, "data must be a Buffer or Uint8Array");
  }
  auto buf = info[0].As<Napi::Buffer<uint8_t>>();
  const char* name = nullptr;
  std::string nameStr;
  if (info.Length() >= 2 && info[1].IsString()) {
    nameStr = info[1].As<Napi::String>().Utf8Value();
    name = nameStr.c_str();
  }
  int errorCode = 0;
  void* h = pdf_embedded_font_from_bytes(buf.Data(), buf.Length(), name, &errorCode);
  throwOnError(env, errorCode, "EmbeddedFont.fromBytes");
  return WrapOwned(env, h, pdf_embedded_font_free);
}

Napi::Value EmbeddedFontFree(const Napi::CallbackInfo& info) {
  if (void* h = externTake(info, 0, "font")) pdf_embedded_font_free(h);
  return info.Env().Undefined();
}

// --- DocumentBuilder -------------------------------------------------------

Napi::Value DocumentBuilderCreate(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  int errorCode = 0;
  void* h = pdf_document_builder_create(&errorCode);
  throwOnError(env, errorCode, "DocumentBuilder.create");
  return WrapOwned(env, h, pdf_document_builder_free);
}

Napi::Value DocumentBuilderFree(const Napi::CallbackInfo& info) {
  if (void* h = externTake(info, 0, "builder")) pdf_document_builder_free(h);
  return info.Env().Undefined();
}

#define BUILDER_SETTER(Fn, rustFn, what)                                                   \
  Napi::Value Fn(const Napi::CallbackInfo& info) {                                         \
    Napi::Env env = info.Env();                                                            \
    void* h = externPtr(info, 0, "builder");                                               \
    std::string s = requireString(info, 1, "value");                                       \
    int errorCode = 0;                                                                     \
    rustFn(h, s.c_str(), &errorCode);                                                      \
    throwOnError(env, errorCode, what);                                                    \
    return env.Undefined();                                                                \
  }

BUILDER_SETTER(DocumentBuilderSetTitle,    pdf_document_builder_set_title,    "DocumentBuilder.title")
BUILDER_SETTER(DocumentBuilderSetAuthor,   pdf_document_builder_set_author,   "DocumentBuilder.author")
BUILDER_SETTER(DocumentBuilderSetSubject,  pdf_document_builder_set_subject,  "DocumentBuilder.subject")
BUILDER_SETTER(DocumentBuilderSetKeywords, pdf_document_builder_set_keywords, "DocumentBuilder.keywords")
BUILDER_SETTER(DocumentBuilderSetCreator,  pdf_document_builder_set_creator,  "DocumentBuilder.creator")
BUILDER_SETTER(DocumentBuilderOnOpen,      pdf_document_builder_on_open,      "DocumentBuilder.onOpen")
BUILDER_SETTER(DocumentBuilderLanguage,    pdf_document_builder_language,     "DocumentBuilder.language")
#undef BUILDER_SETTER

// DocumentBuilder.taggedPdfUa1() — no string arg
Napi::Value DocumentBuilderTaggedPdfUa1(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* h = externPtr(info, 0, "builder");
  int errorCode = 0;
  pdf_document_builder_tagged_pdf_ua1(h, &errorCode);
  throwOnError(env, errorCode, "DocumentBuilder.taggedPdfUa1");
  return env.Undefined();
}

// DocumentBuilder.roleMap(custom, standard)
Napi::Value DocumentBuilderRoleMap(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* h = externPtr(info, 0, "builder");
  std::string custom = requireString(info, 1, "custom");
  std::string standard = requireString(info, 2, "standard");
  int errorCode = 0;
  pdf_document_builder_role_map(h, custom.c_str(), standard.c_str(), &errorCode);
  throwOnError(env, errorCode, "DocumentBuilder.roleMap");
  return env.Undefined();
}

Napi::Value DocumentBuilderNamedDestination(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* h = externPtr(info, 0, "builder");
  std::string name = requireString(info, 1, "name");
  if (info.Length() < 3 || !info[2].IsNumber() || info[2].As<Napi::Number>().DoubleValue() < 0) {
    throw Napi::RangeError::New(env, "pageIndex must be a non-negative number");
  }
  size_t page = static_cast<size_t>(info[2].As<Napi::Number>().Int64Value());
  int errorCode = 0;
  pdf_document_builder_named_destination(h, name.c_str(), page, &errorCode);
  throwOnError(env, errorCode, "DocumentBuilder.namedDestination");
  return env.Undefined();
}

Napi::Value DocumentBuilderRegisterEmbeddedFont(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* builder = externPtr(info, 0, "builder");
  std::string name = requireString(info, 1, "name");
  void* font = externPtr(info, 2, "font");
  int errorCode = 0;
  pdf_document_builder_register_embedded_font(builder, name.c_str(), font, &errorCode);
  // On success the builder owns the font: its box is emptied so it is not
  // freed again (on error the font stays the caller's).
  if (errorCode == 0) TakeOwned(info[2]);
  throwOnError(env, errorCode, "DocumentBuilder.registerEmbeddedFont");
  return env.Undefined();
}

#define BUILDER_OPEN_PAGE(Fn, rustFn)                                                      \
  Napi::Value Fn(const Napi::CallbackInfo& info) {                                         \
    Napi::Env env = info.Env();                                                            \
    void* h = externPtr(info, 0, "builder");                                               \
    int errorCode = 0;                                                                     \
    void* page = rustFn(h, &errorCode);                                                    \
    throwOnError(env, errorCode, "DocumentBuilder.page");                                  \
    if (!page) throw Napi::Error::New(env, "DocumentBuilder.page: null page handle");      \
    return WrapOwned(env, page, pdf_page_builder_free);                                           \
  }

BUILDER_OPEN_PAGE(DocumentBuilderA4Page,     pdf_document_builder_a4_page)
BUILDER_OPEN_PAGE(DocumentBuilderLetterPage, pdf_document_builder_letter_page)
#undef BUILDER_OPEN_PAGE

Napi::Value DocumentBuilderPage(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* h = externPtr(info, 0, "builder");
  float w = static_cast<float>(requireNumber(info, 1, "width"));
  float ht = static_cast<float>(requireNumber(info, 2, "height"));
  int errorCode = 0;
  void* page = pdf_document_builder_page(h, w, ht, &errorCode);
  throwOnError(env, errorCode, "DocumentBuilder.page");
  if (!page) throw Napi::Error::New(env, "DocumentBuilder.page: null page handle");
  return WrapOwned(env, page, pdf_page_builder_free);
}

// --- PageBuilder ------------------------------------------------------------

Napi::Value PageBuilderFont(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  std::string name = requireString(info, 1, "name");
  float size = static_cast<float>(requireNumber(info, 2, "size"));
  int errorCode = 0;
  pdf_page_builder_font(p, name.c_str(), size, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.font");
  return env.Undefined();
}

Napi::Value PageBuilderAt(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  float x = static_cast<float>(requireNumber(info, 1, "x"));
  float y = static_cast<float>(requireNumber(info, 2, "y"));
  int errorCode = 0;
  pdf_page_builder_at(p, x, y, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.at");
  return env.Undefined();
}

#define PAGE_TEXT_OP(Fn, rustFn, what)                                                    \
  Napi::Value Fn(const Napi::CallbackInfo& info) {                                        \
    Napi::Env env = info.Env();                                                           \
    void* p = externPtr(info, 0, "page");                                                 \
    std::string text = requireString(info, 1, "text");                                    \
    int errorCode = 0;                                                                    \
    rustFn(p, text.c_str(), &errorCode);                                                  \
    throwOnError(env, errorCode, what);                                                   \
    return env.Undefined();                                                               \
  }

PAGE_TEXT_OP(PageBuilderText,          pdf_page_builder_text,             "PageBuilder.text")
PAGE_TEXT_OP(PageBuilderParagraph,     pdf_page_builder_paragraph,        "PageBuilder.paragraph")
PAGE_TEXT_OP(PageBuilderLinkUrl,       pdf_page_builder_link_url,         "PageBuilder.linkUrl")
PAGE_TEXT_OP(PageBuilderLinkNamed,     pdf_page_builder_link_named,       "PageBuilder.linkNamed")
PAGE_TEXT_OP(PageBuilderLinkJavascript,   pdf_page_builder_link_javascript,    "PageBuilder.linkJavascript")
PAGE_TEXT_OP(PageBuilderOnOpen,           pdf_page_builder_on_open,            "PageBuilder.onOpen")
PAGE_TEXT_OP(PageBuilderOnClose,          pdf_page_builder_on_close,           "PageBuilder.onClose")
PAGE_TEXT_OP(PageBuilderFieldKeystroke,   pdf_page_builder_field_keystroke,    "PageBuilder.fieldKeystroke")
PAGE_TEXT_OP(PageBuilderFieldFormat,      pdf_page_builder_field_format,       "PageBuilder.fieldFormat")
PAGE_TEXT_OP(PageBuilderFieldValidate,    pdf_page_builder_field_validate,     "PageBuilder.fieldValidate")
PAGE_TEXT_OP(PageBuilderFieldCalculate,   pdf_page_builder_field_calculate,    "PageBuilder.fieldCalculate")
PAGE_TEXT_OP(PageBuilderStickyNote,       pdf_page_builder_sticky_note,        "PageBuilder.stickyNote")
PAGE_TEXT_OP(PageBuilderWatermark,     pdf_page_builder_watermark,        "PageBuilder.watermark")
#undef PAGE_TEXT_OP

Napi::Value PageBuilderHeading(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  uint8_t level = static_cast<uint8_t>(requireNumber(info, 1, "level"));
  std::string text = requireString(info, 2, "text");
  int errorCode = 0;
  pdf_page_builder_heading(p, level, text.c_str(), &errorCode);
  throwOnError(env, errorCode, "PageBuilder.heading");
  return env.Undefined();
}

Napi::Value PageBuilderSpace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  float pts = static_cast<float>(requireNumber(info, 1, "points"));
  int errorCode = 0;
  pdf_page_builder_space(p, pts, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.space");
  return env.Undefined();
}

Napi::Value PageBuilderHorizontalRule(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  int errorCode = 0;
  pdf_page_builder_horizontal_rule(p, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.horizontalRule");
  return env.Undefined();
}

Napi::Value PageBuilderLinkPage(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  size_t target = static_cast<size_t>(requireNumber(info, 1, "pageIndex"));
  int errorCode = 0;
  pdf_page_builder_link_page(p, target, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.linkPage");
  return env.Undefined();
}

#define PAGE_RGB_OP(Fn, rustFn, what)                                                     \
  Napi::Value Fn(const Napi::CallbackInfo& info) {                                        \
    Napi::Env env = info.Env();                                                           \
    void* p = externPtr(info, 0, "page");                                                 \
    float r = static_cast<float>(requireNumber(info, 1, "r"));                            \
    float g = static_cast<float>(requireNumber(info, 2, "g"));                            \
    float b = static_cast<float>(requireNumber(info, 3, "b"));                            \
    int errorCode = 0;                                                                    \
    rustFn(p, r, g, b, &errorCode);                                                       \
    throwOnError(env, errorCode, what);                                                   \
    return env.Undefined();                                                               \
  }

PAGE_RGB_OP(PageBuilderHighlight, pdf_page_builder_highlight, "PageBuilder.highlight")
PAGE_RGB_OP(PageBuilderUnderline, pdf_page_builder_underline, "PageBuilder.underline")
PAGE_RGB_OP(PageBuilderStrikeout, pdf_page_builder_strikeout, "PageBuilder.strikeout")
PAGE_RGB_OP(PageBuilderSquiggly,  pdf_page_builder_squiggly,  "PageBuilder.squiggly")
#undef PAGE_RGB_OP

Napi::Value PageBuilderStickyNoteAt(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  float x = static_cast<float>(requireNumber(info, 1, "x"));
  float y = static_cast<float>(requireNumber(info, 2, "y"));
  std::string text = requireString(info, 3, "text");
  int errorCode = 0;
  pdf_page_builder_sticky_note_at(p, x, y, text.c_str(), &errorCode);
  throwOnError(env, errorCode, "PageBuilder.stickyNoteAt");
  return env.Undefined();
}

Napi::Value PageBuilderWatermarkConfidential(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  int errorCode = 0;
  pdf_page_builder_watermark_confidential(p, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.watermarkConfidential");
  return env.Undefined();
}

Napi::Value PageBuilderWatermarkDraft(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  int errorCode = 0;
  pdf_page_builder_watermark_draft(p, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.watermarkDraft");
  return env.Undefined();
}

Napi::Value PageBuilderStamp(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  std::string name = requireString(info, 1, "typeName");
  int errorCode = 0;
  pdf_page_builder_stamp(p, name.c_str(), &errorCode);
  throwOnError(env, errorCode, "PageBuilder.stamp");
  return env.Undefined();
}

Napi::Value PageBuilderFreetext(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  float x = static_cast<float>(requireNumber(info, 1, "x"));
  float y = static_cast<float>(requireNumber(info, 2, "y"));
  float w = static_cast<float>(requireNumber(info, 3, "w"));
  float h = static_cast<float>(requireNumber(info, 4, "h"));
  std::string text = requireString(info, 5, "text");
  int errorCode = 0;
  pdf_page_builder_freetext(p, x, y, w, h, text.c_str(), &errorCode);
  throwOnError(env, errorCode, "PageBuilder.freeText");
  return env.Undefined();
}

// Form fields
Napi::Value PageBuilderTextField(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  std::string name = requireString(info, 1, "name");
  float x = static_cast<float>(requireNumber(info, 2, "x"));
  float y = static_cast<float>(requireNumber(info, 3, "y"));
  float w = static_cast<float>(requireNumber(info, 4, "w"));
  float h = static_cast<float>(requireNumber(info, 5, "h"));
  const char* defaultValue = nullptr;
  std::string defaultStorage;
  if (info.Length() >= 7 && info[6].IsString()) {
    defaultStorage = info[6].As<Napi::String>().Utf8Value();
    defaultValue = defaultStorage.c_str();
  }
  int errorCode = 0;
  pdf_page_builder_text_field(p, name.c_str(), x, y, w, h, defaultValue, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.textField");
  return env.Undefined();
}

Napi::Value PageBuilderCheckbox(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  std::string name = requireString(info, 1, "name");
  float x = static_cast<float>(requireNumber(info, 2, "x"));
  float y = static_cast<float>(requireNumber(info, 3, "y"));
  float w = static_cast<float>(requireNumber(info, 4, "w"));
  float h = static_cast<float>(requireNumber(info, 5, "h"));
  bool checked = info.Length() >= 7 && info[6].IsBoolean() && info[6].As<Napi::Boolean>().Value();
  int errorCode = 0;
  pdf_page_builder_checkbox(p, name.c_str(), x, y, w, h, checked ? 1 : 0, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.checkbox");
  return env.Undefined();
}

Napi::Value PageBuilderComboBox(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  std::string name = requireString(info, 1, "name");
  float x = static_cast<float>(requireNumber(info, 2, "x"));
  float y = static_cast<float>(requireNumber(info, 3, "y"));
  float w = static_cast<float>(requireNumber(info, 4, "w"));
  float h = static_cast<float>(requireNumber(info, 5, "h"));
  if (info.Length() < 7 || !info[6].IsArray()) {
    throw Napi::TypeError::New(env, "options must be an array of strings");
  }
  auto arr = info[6].As<Napi::Array>();
  size_t n = arr.Length();
  if (n == 0) throw Napi::Error::New(env, "options must be non-empty");
  std::vector<std::string> storage(n);
  std::vector<const char*> ptrs(n);
  for (size_t i = 0; i < n; i++) {
    Napi::Value v = arr.Get(i);
    if (!v.IsString()) throw Napi::TypeError::New(env, "options[i] must be a string");
    storage[i] = v.As<Napi::String>().Utf8Value();
    ptrs[i] = storage[i].c_str();
  }
  const char* selected = nullptr;
  std::string selectedStorage;
  if (info.Length() >= 8 && info[7].IsString()) {
    selectedStorage = info[7].As<Napi::String>().Utf8Value();
    selected = selectedStorage.c_str();
  }
  int errorCode = 0;
  pdf_page_builder_combo_box(p, name.c_str(), x, y, w, h, ptrs.data(), n, selected, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.comboBox");
  return env.Undefined();
}

Napi::Value PageBuilderRadioGroup(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  std::string name = requireString(info, 1, "name");
  if (info.Length() < 3 || !info[2].IsArray()) {
    throw Napi::TypeError::New(env,
        "buttons must be an array of [value, x, y, w, h] tuples");
  }
  auto arr = info[2].As<Napi::Array>();
  size_t n = arr.Length();
  if (n == 0) throw Napi::Error::New(env, "buttons must be non-empty");
  std::vector<std::string> valueStorage(n);
  std::vector<const char*> valuePtrs(n);
  std::vector<float> xs(n), ys(n), ws(n), hs(n);
  for (size_t i = 0; i < n; i++) {
    Napi::Value v = arr.Get(i);
    if (!v.IsArray()) throw Napi::TypeError::New(env, "buttons[i] must be a tuple array");
    auto tup = v.As<Napi::Array>();
    if (tup.Length() != 5) throw Napi::TypeError::New(env, "buttons[i] must have 5 entries");
    valueStorage[i] = tup.Get((uint32_t)0).As<Napi::String>().Utf8Value();
    valuePtrs[i] = valueStorage[i].c_str();
    xs[i] = static_cast<float>(tup.Get((uint32_t)1).As<Napi::Number>().DoubleValue());
    ys[i] = static_cast<float>(tup.Get((uint32_t)2).As<Napi::Number>().DoubleValue());
    ws[i] = static_cast<float>(tup.Get((uint32_t)3).As<Napi::Number>().DoubleValue());
    hs[i] = static_cast<float>(tup.Get((uint32_t)4).As<Napi::Number>().DoubleValue());
  }
  const char* selected = nullptr;
  std::string selectedStorage;
  if (info.Length() >= 4 && info[3].IsString()) {
    selectedStorage = info[3].As<Napi::String>().Utf8Value();
    selected = selectedStorage.c_str();
  }
  int errorCode = 0;
  pdf_page_builder_radio_group(p, name.c_str(), valuePtrs.data(),
      xs.data(), ys.data(), ws.data(), hs.data(), n, selected, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.radioGroup");
  return env.Undefined();
}

Napi::Value PageBuilderPushButton(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  std::string name = requireString(info, 1, "name");
  float x = static_cast<float>(requireNumber(info, 2, "x"));
  float y = static_cast<float>(requireNumber(info, 3, "y"));
  float w = static_cast<float>(requireNumber(info, 4, "w"));
  float h = static_cast<float>(requireNumber(info, 5, "h"));
  std::string caption = requireString(info, 6, "caption");
  int errorCode = 0;
  pdf_page_builder_push_button(p, name.c_str(), x, y, w, h, caption.c_str(), &errorCode);
  throwOnError(env, errorCode, "PageBuilder.pushButton");
  return env.Undefined();
}

Napi::Value PageBuilderSignatureField(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  std::string name = requireString(info, 1, "name");
  float x = static_cast<float>(requireNumber(info, 2, "x"));
  float y = static_cast<float>(requireNumber(info, 3, "y"));
  float w = static_cast<float>(requireNumber(info, 4, "w"));
  float h = static_cast<float>(requireNumber(info, 5, "h"));
  int errorCode = 0;
  pdf_page_builder_signature_field(p, name.c_str(), x, y, w, h, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.signatureField");
  return env.Undefined();
}

Napi::Value PageBuilderFootnote(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  std::string refMark = requireString(info, 1, "refMark");
  std::string noteText = requireString(info, 2, "noteText");
  int errorCode = 0;
  pdf_page_builder_footnote(p, refMark.c_str(), noteText.c_str(), &errorCode);
  throwOnError(env, errorCode, "PageBuilder.footnote");
  return env.Undefined();
}

Napi::Value PageBuilderColumns(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  unsigned int columnCount = static_cast<unsigned int>(requireNumber(info, 1, "columnCount"));
  float gapPt = static_cast<float>(requireNumber(info, 2, "gapPt"));
  std::string text = requireString(info, 3, "text");
  int errorCode = 0;
  pdf_page_builder_columns(p, columnCount, gapPt, text.c_str(), &errorCode);
  throwOnError(env, errorCode, "PageBuilder.columns");
  return env.Undefined();
}

Napi::Value PageBuilderInline(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  std::string text = requireString(info, 1, "text");
  int errorCode = 0;
  pdf_page_builder_inline(p, text.c_str(), &errorCode);
  throwOnError(env, errorCode, "PageBuilder.inline");
  return env.Undefined();
}

Napi::Value PageBuilderInlineBold(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  std::string text = requireString(info, 1, "text");
  int errorCode = 0;
  pdf_page_builder_inline_bold(p, text.c_str(), &errorCode);
  throwOnError(env, errorCode, "PageBuilder.inlineBold");
  return env.Undefined();
}

Napi::Value PageBuilderInlineItalic(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  std::string text = requireString(info, 1, "text");
  int errorCode = 0;
  pdf_page_builder_inline_italic(p, text.c_str(), &errorCode);
  throwOnError(env, errorCode, "PageBuilder.inlineItalic");
  return env.Undefined();
}

Napi::Value PageBuilderInlineColor(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  float r = static_cast<float>(requireNumber(info, 1, "r"));
  float g = static_cast<float>(requireNumber(info, 2, "g"));
  float b = static_cast<float>(requireNumber(info, 3, "b"));
  std::string text = requireString(info, 4, "text");
  int errorCode = 0;
  pdf_page_builder_inline_color(p, r, g, b, text.c_str(), &errorCode);
  throwOnError(env, errorCode, "PageBuilder.inlineColor");
  return env.Undefined();
}

Napi::Value PageBuilderNewline(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  int errorCode = 0;
  pdf_page_builder_newline(p, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.newline");
  return env.Undefined();
}

// Barcode / QR-code placement
Napi::Value PageBuilderBarcode1d(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  int barcodeType = static_cast<int>(requireNumber(info, 1, "barcodeType"));
  std::string data = requireString(info, 2, "data");
  float x = static_cast<float>(requireNumber(info, 3, "x"));
  float y = static_cast<float>(requireNumber(info, 4, "y"));
  float w = static_cast<float>(requireNumber(info, 5, "w"));
  float h = static_cast<float>(requireNumber(info, 6, "h"));
  int errorCode = 0;
  pdf_page_builder_barcode_1d(p, barcodeType, data.c_str(), x, y, w, h, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.barcode1d");
  return env.Undefined();
}

Napi::Value PageBuilderBarcodeQr(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  std::string data = requireString(info, 1, "data");
  float x = static_cast<float>(requireNumber(info, 2, "x"));
  float y = static_cast<float>(requireNumber(info, 3, "y"));
  float size = static_cast<float>(requireNumber(info, 4, "size"));
  int errorCode = 0;
  pdf_page_builder_barcode_qr(p, data.c_str(), x, y, size, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.barcodeQr");
  return env.Undefined();
}

Napi::Value PageBuilderImage(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  if (!info[1].IsBuffer() && !info[1].IsTypedArray()) {
    throw Napi::TypeError::New(env, "image: bytes must be a Buffer or Uint8Array");
  }
  uint8_t* data;
  size_t len;
  if (info[1].IsBuffer()) {
    auto buf = info[1].As<Napi::Buffer<uint8_t>>();
    data = buf.Data(); len = buf.ByteLength();
  } else {
    auto ta = info[1].As<Napi::TypedArray>();
    data = reinterpret_cast<uint8_t*>(
      static_cast<char*>(ta.ArrayBuffer().Data()) + ta.ByteOffset());
    len = ta.ByteLength();
  }
  float x = static_cast<float>(requireNumber(info, 2, "x"));
  float y = static_cast<float>(requireNumber(info, 3, "y"));
  float w = static_cast<float>(requireNumber(info, 4, "w"));
  float h = static_cast<float>(requireNumber(info, 5, "h"));
  int errorCode = 0;
  pdf_page_builder_image(p, data, len, x, y, w, h, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.image");
  return env.Undefined();
}

Napi::Value PageBuilderImageWithAlt(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  if (!info[1].IsBuffer() && !info[1].IsTypedArray()) {
    throw Napi::TypeError::New(env, "imageWithAlt: bytes must be a Buffer or Uint8Array");
  }
  uint8_t* data;
  size_t len;
  if (info[1].IsBuffer()) {
    auto buf = info[1].As<Napi::Buffer<uint8_t>>();
    data = buf.Data(); len = buf.ByteLength();
  } else {
    auto ta = info[1].As<Napi::TypedArray>();
    data = reinterpret_cast<uint8_t*>(
      static_cast<char*>(ta.ArrayBuffer().Data()) + ta.ByteOffset());
    len = ta.ByteLength();
  }
  float x = static_cast<float>(requireNumber(info, 2, "x"));
  float y = static_cast<float>(requireNumber(info, 3, "y"));
  float w = static_cast<float>(requireNumber(info, 4, "w"));
  float h = static_cast<float>(requireNumber(info, 5, "h"));
  std::string alt = requireString(info, 6, "altText");
  int errorCode = 0;
  pdf_page_builder_image_with_alt(p, data, len, x, y, w, h, alt.c_str(), &errorCode);
  throwOnError(env, errorCode, "PageBuilder.imageWithAlt");
  return env.Undefined();
}

Napi::Value PageBuilderImageArtifact(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  if (!info[1].IsBuffer() && !info[1].IsTypedArray()) {
    throw Napi::TypeError::New(env, "imageArtifact: bytes must be a Buffer or Uint8Array");
  }
  uint8_t* data;
  size_t len;
  if (info[1].IsBuffer()) {
    auto buf = info[1].As<Napi::Buffer<uint8_t>>();
    data = buf.Data(); len = buf.ByteLength();
  } else {
    auto ta = info[1].As<Napi::TypedArray>();
    data = reinterpret_cast<uint8_t*>(
      static_cast<char*>(ta.ArrayBuffer().Data()) + ta.ByteOffset());
    len = ta.ByteLength();
  }
  float x = static_cast<float>(requireNumber(info, 2, "x"));
  float y = static_cast<float>(requireNumber(info, 3, "y"));
  float w = static_cast<float>(requireNumber(info, 4, "w"));
  float h = static_cast<float>(requireNumber(info, 5, "h"));
  int errorCode = 0;
  pdf_page_builder_image_artifact(p, data, len, x, y, w, h, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.imageArtifact");
  return env.Undefined();
}

// Low-level graphics primitives (PdfWriter exposure)
Napi::Value PageBuilderRect(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  float x = static_cast<float>(requireNumber(info, 1, "x"));
  float y = static_cast<float>(requireNumber(info, 2, "y"));
  float w = static_cast<float>(requireNumber(info, 3, "w"));
  float h = static_cast<float>(requireNumber(info, 4, "h"));
  int errorCode = 0;
  pdf_page_builder_rect(p, x, y, w, h, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.rect");
  return env.Undefined();
}

Napi::Value PageBuilderFilledRect(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  float x = static_cast<float>(requireNumber(info, 1, "x"));
  float y = static_cast<float>(requireNumber(info, 2, "y"));
  float w = static_cast<float>(requireNumber(info, 3, "w"));
  float h = static_cast<float>(requireNumber(info, 4, "h"));
  float r = static_cast<float>(requireNumber(info, 5, "r"));
  float g = static_cast<float>(requireNumber(info, 6, "g"));
  float b = static_cast<float>(requireNumber(info, 7, "b"));
  int errorCode = 0;
  pdf_page_builder_filled_rect(p, x, y, w, h, r, g, b, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.filledRect");
  return env.Undefined();
}

Napi::Value PageBuilderLine(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  float x1 = static_cast<float>(requireNumber(info, 1, "x1"));
  float y1 = static_cast<float>(requireNumber(info, 2, "y1"));
  float x2 = static_cast<float>(requireNumber(info, 3, "x2"));
  float y2 = static_cast<float>(requireNumber(info, 4, "y2"));
  int errorCode = 0;
  pdf_page_builder_line(p, x1, y1, x2, y2, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.line");
  return env.Undefined();
}

// v0.3.39 — buffered Table surface primitives.

Napi::Value PageBuilderStrokeRect(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  float x = static_cast<float>(requireNumber(info, 1, "x"));
  float y = static_cast<float>(requireNumber(info, 2, "y"));
  float w = static_cast<float>(requireNumber(info, 3, "w"));
  float h = static_cast<float>(requireNumber(info, 4, "h"));
  float width = static_cast<float>(requireNumber(info, 5, "width"));
  float r = static_cast<float>(requireNumber(info, 6, "r"));
  float g = static_cast<float>(requireNumber(info, 7, "g"));
  float b = static_cast<float>(requireNumber(info, 8, "b"));
  int errorCode = 0;
  pdf_page_builder_stroke_rect(p, x, y, w, h, width, r, g, b, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.strokeRect");
  return env.Undefined();
}

Napi::Value PageBuilderStrokeLine(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  float x1 = static_cast<float>(requireNumber(info, 1, "x1"));
  float y1 = static_cast<float>(requireNumber(info, 2, "y1"));
  float x2 = static_cast<float>(requireNumber(info, 3, "x2"));
  float y2 = static_cast<float>(requireNumber(info, 4, "y2"));
  float width = static_cast<float>(requireNumber(info, 5, "width"));
  float r = static_cast<float>(requireNumber(info, 6, "r"));
  float g = static_cast<float>(requireNumber(info, 7, "g"));
  float b = static_cast<float>(requireNumber(info, 8, "b"));
  int errorCode = 0;
  pdf_page_builder_stroke_line(p, x1, y1, x2, y2, width, r, g, b, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.strokeLine");
  return env.Undefined();
}

// strokeRectDashed(page, x, y, w, h, width, r, g, b, dash[], phase)
Napi::Value PageBuilderStrokeRectDashed(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  float x     = static_cast<float>(requireNumber(info, 1, "x"));
  float y     = static_cast<float>(requireNumber(info, 2, "y"));
  float w     = static_cast<float>(requireNumber(info, 3, "w"));
  float h     = static_cast<float>(requireNumber(info, 4, "h"));
  float width = static_cast<float>(requireNumber(info, 5, "width"));
  float r     = static_cast<float>(requireNumber(info, 6, "r"));
  float g     = static_cast<float>(requireNumber(info, 7, "g"));
  float b     = static_cast<float>(requireNumber(info, 8, "b"));
  std::vector<float> dash;
  if (info.Length() > 9 && info[9].IsArray()) {
    auto arr = info[9].As<Napi::Array>();
    for (uint32_t i = 0; i < arr.Length(); i++) {
      dash.push_back(static_cast<float>(arr.Get(i).As<Napi::Number>().DoubleValue()));
    }
  }
  float phase = 0.0f;
  if (info.Length() > 10 && info[10].IsNumber()) {
    phase = static_cast<float>(info[10].As<Napi::Number>().DoubleValue());
  }
  int errorCode = 0;
  pdf_page_builder_stroke_rect_dashed(p, x, y, w, h, width, r, g, b,
      dash.empty() ? nullptr : dash.data(), dash.size(), phase, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.strokeRectDashed");
  return env.Undefined();
}

// strokeLineDashed(page, x1, y1, x2, y2, width, r, g, b, dash[], phase)
Napi::Value PageBuilderStrokeLineDashed(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p  = externPtr(info, 0, "page");
  float x1 = static_cast<float>(requireNumber(info, 1, "x1"));
  float y1 = static_cast<float>(requireNumber(info, 2, "y1"));
  float x2 = static_cast<float>(requireNumber(info, 3, "x2"));
  float y2 = static_cast<float>(requireNumber(info, 4, "y2"));
  float width = static_cast<float>(requireNumber(info, 5, "width"));
  float r  = static_cast<float>(requireNumber(info, 6, "r"));
  float g  = static_cast<float>(requireNumber(info, 7, "g"));
  float b  = static_cast<float>(requireNumber(info, 8, "b"));
  std::vector<float> dash;
  if (info.Length() > 9 && info[9].IsArray()) {
    auto arr = info[9].As<Napi::Array>();
    for (uint32_t i = 0; i < arr.Length(); i++) {
      dash.push_back(static_cast<float>(arr.Get(i).As<Napi::Number>().DoubleValue()));
    }
  }
  float phase = 0.0f;
  if (info.Length() > 10 && info[10].IsNumber()) {
    phase = static_cast<float>(info[10].As<Napi::Number>().DoubleValue());
  }
  int errorCode = 0;
  pdf_page_builder_stroke_line_dashed(p, x1, y1, x2, y2, width, r, g, b,
      dash.empty() ? nullptr : dash.data(), dash.size(), phase, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.strokeLineDashed");
  return env.Undefined();
}

Napi::Value PageBuilderTextInRect(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  float x = static_cast<float>(requireNumber(info, 1, "x"));
  float y = static_cast<float>(requireNumber(info, 2, "y"));
  float w = static_cast<float>(requireNumber(info, 3, "w"));
  float h = static_cast<float>(requireNumber(info, 4, "h"));
  std::string text = requireString(info, 5, "text");
  int align = 0;
  if (info.Length() >= 7 && info[6].IsNumber()) {
    align = info[6].As<Napi::Number>().Int32Value();
  }
  int errorCode = 0;
  pdf_page_builder_text_in_rect(p, x, y, w, h, text.c_str(), align, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.textInRect");
  return env.Undefined();
}

Napi::Value PageBuilderNewPageSameSize(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  int errorCode = 0;
  pdf_page_builder_new_page_same_size(p, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.newPageSameSize");
  return env.Undefined();
}

// table(page, widths[], aligns[], nRows, cells[], hasHeader)
// widths    : number[]  — length = nColumns
// aligns    : number[]  — length = nColumns (0=Left, 1=Center, 2=Right)
// cells     : string[]  — row-major, length = nRows * nColumns
// hasHeader : boolean
Napi::Value PageBuilderTable(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  if (info.Length() < 6 || !info[1].IsArray() || !info[2].IsArray() || !info[4].IsArray()) {
    throw Napi::TypeError::New(env,
        "table(page, widths[], aligns[], nRows, cells[], hasHeader)");
  }
  auto widthsArr = info[1].As<Napi::Array>();
  auto alignsArr = info[2].As<Napi::Array>();
  if (!info[3].IsNumber()) {
    throw Napi::TypeError::New(env, "nRows must be a number");
  }
  size_t nRows = static_cast<size_t>(info[3].As<Napi::Number>().Uint32Value());
  auto cellsArr = info[4].As<Napi::Array>();
  bool hasHeader = info[5].IsBoolean() && info[5].As<Napi::Boolean>().Value();

  size_t nColumns = widthsArr.Length();
  if (nColumns == 0) {
    throw Napi::Error::New(env, "table requires at least one column");
  }
  if (alignsArr.Length() != nColumns) {
    throw Napi::TypeError::New(env, "aligns length must equal widths length");
  }
  size_t expectedCells = nRows * nColumns;
  if (cellsArr.Length() != expectedCells) {
    throw Napi::TypeError::New(env,
        "cells length must equal nRows * nColumns");
  }

  std::vector<float> widths(nColumns);
  std::vector<int>   aligns(nColumns);
  for (size_t i = 0; i < nColumns; i++) {
    Napi::Value wv = widthsArr.Get(i);
    if (!wv.IsNumber()) throw Napi::TypeError::New(env, "widths[i] must be a number");
    widths[i] = static_cast<float>(wv.As<Napi::Number>().DoubleValue());
    Napi::Value av = alignsArr.Get(i);
    if (!av.IsNumber()) throw Napi::TypeError::New(env, "aligns[i] must be a number");
    aligns[i] = av.As<Napi::Number>().Int32Value();
  }

  // Own every cell string for the duration of the FFI call.
  std::vector<std::string> cellStorage;
  cellStorage.reserve(expectedCells);
  std::vector<const char*> cellPtrs(expectedCells);
  for (size_t i = 0; i < expectedCells; i++) {
    Napi::Value cv = cellsArr.Get(i);
    if (cv.IsNull() || cv.IsUndefined()) {
      cellStorage.emplace_back();
    } else if (cv.IsString()) {
      cellStorage.push_back(cv.As<Napi::String>().Utf8Value());
    } else {
      throw Napi::TypeError::New(env, "cells[i] must be string, null, or undefined");
    }
    cellPtrs[i] = cellStorage[i].c_str();
  }

  int errorCode = 0;
  pdf_page_builder_table(p,
                         nColumns,
                         widths.data(),
                         aligns.data(),
                         nRows,
                         cellPtrs.data(),
                         hasHeader ? 1 : 0,
                         &errorCode);
  throwOnError(env, errorCode, "PageBuilder.table");
  return env.Undefined();
}

Napi::Value PageBuilderStreamingTableBeginV2(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  // args: page, headers[], widths[], aligns[], repeatHeader, mode, sampleRows, minW, maxW, maxRowspan
  if (info.Length() < 9 || !info[1].IsArray() || !info[2].IsArray() || !info[3].IsArray()) {
    throw Napi::TypeError::New(env,
        "streamingTableBeginV2(page, headers[], widths[], aligns[], repeatHeader, mode, sampleRows, minW, maxW[, maxRowspan])");
  }
  void* p = externPtr(info, 0, "page");
  auto headersArr = info[1].As<Napi::Array>();
  auto widthsArr  = info[2].As<Napi::Array>();
  auto alignsArr  = info[3].As<Napi::Array>();
  bool repeatHeader = info[4].IsBoolean() && info[4].As<Napi::Boolean>().Value();
  int mode = info[5].IsNumber() ? info[5].As<Napi::Number>().Int32Value() : 0;
  size_t sampleRows = info[6].IsNumber() ? static_cast<size_t>(info[6].As<Napi::Number>().Uint32Value()) : 20;
  float minW = info[7].IsNumber() ? static_cast<float>(info[7].As<Napi::Number>().DoubleValue()) : 0.0f;
  float maxW = info[8].IsNumber() ? static_cast<float>(info[8].As<Napi::Number>().DoubleValue()) : 9999.0f;
  size_t maxRowspan = info.Length() >= 10 && info[9].IsNumber()
                      ? static_cast<size_t>(info[9].As<Napi::Number>().Uint32Value()) : 1;

  size_t nCols = headersArr.Length();
  if (nCols == 0 || widthsArr.Length() != nCols || alignsArr.Length() != nCols) {
    throw Napi::Error::New(env, "streamingTableBeginV2: parallel arrays must be non-empty and equal length");
  }

  std::vector<std::string> headerStorage(nCols);
  std::vector<const char*> headerPtrs(nCols);
  std::vector<float> widths(nCols);
  std::vector<int>   aligns(nCols);
  for (size_t i = 0; i < nCols; i++) {
    Napi::Value hv = headersArr.Get(i);
    headerStorage[i] = hv.IsString() ? hv.As<Napi::String>().Utf8Value() : std::string();
    headerPtrs[i] = headerStorage[i].c_str();
    Napi::Value wv = widthsArr.Get(i);
    widths[i] = wv.IsNumber() ? static_cast<float>(wv.As<Napi::Number>().DoubleValue()) : 0.0f;
    Napi::Value av = alignsArr.Get(i);
    aligns[i] = av.IsNumber() ? av.As<Napi::Number>().Int32Value() : 0;
  }

  int errorCode = 0;
  pdf_page_builder_streaming_table_begin_v2(
      p, nCols,
      headerPtrs.data(), widths.data(), aligns.data(),
      repeatHeader ? 1 : 0,
      mode, sampleRows, minW, maxW,
      maxRowspan,
      &errorCode);
  throwOnError(env, errorCode, "PageBuilder.streamingTableBeginV2");
  return env.Undefined();
}

Napi::Value PageBuilderStreamingTablePushRow(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[1].IsArray()) {
    throw Napi::TypeError::New(env, "streamingTablePushRow(page, cells[])");
  }
  void* p = externPtr(info, 0, "page");
  auto cellsArr = info[1].As<Napi::Array>();
  size_t nCells = cellsArr.Length();

  std::vector<std::string> cellStorage(nCells);
  std::vector<const char*> cellPtrs(nCells);
  for (size_t i = 0; i < nCells; i++) {
    Napi::Value cv = cellsArr.Get(i);
    cellStorage[i] = (cv.IsNull() || cv.IsUndefined()) ? std::string()
                     : cv.IsString() ? cv.As<Napi::String>().Utf8Value()
                     : std::string();
    cellPtrs[i] = cellStorage[i].c_str();
  }

  int errorCode = 0;
  pdf_page_builder_streaming_table_push_row(p, nCells, cellPtrs.data(), &errorCode);
  throwOnError(env, errorCode, "PageBuilder.streamingTablePushRow");
  return env.Undefined();
}

// args: page, cells[] — each element is [text, rowspan]
Napi::Value PageBuilderStreamingTablePushRowV2(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[1].IsArray()) {
    throw Napi::TypeError::New(env, "streamingTablePushRowV2(page, cells[[text,rowspan]])");
  }
  void* p = externPtr(info, 0, "page");
  auto cellsArr = info[1].As<Napi::Array>();
  size_t nCells = cellsArr.Length();

  std::vector<std::string> cellStorage(nCells);
  std::vector<const char*> cellPtrs(nCells);
  std::vector<size_t> rowspans(nCells, 1);
  for (size_t i = 0; i < nCells; i++) {
    Napi::Value cv = cellsArr.Get(i);
    if (cv.IsArray()) {
      auto pair = cv.As<Napi::Array>();
      Napi::Value tv = pair.Get(0u);
      cellStorage[i] = tv.IsString() ? tv.As<Napi::String>().Utf8Value() : std::string();
      Napi::Value rv = pair.Get(1u);
      rowspans[i] = rv.IsNumber() ? static_cast<size_t>(rv.As<Napi::Number>().Uint32Value()) : 1;
    } else {
      cellStorage[i] = cv.IsString() ? cv.As<Napi::String>().Utf8Value() : std::string();
    }
    if (rowspans[i] < 1) rowspans[i] = 1;
    cellPtrs[i] = cellStorage[i].c_str();
  }

  int errorCode = 0;
  pdf_page_builder_streaming_table_push_row_v2(p, nCells, cellPtrs.data(), rowspans.data(), &errorCode);
  throwOnError(env, errorCode, "PageBuilder.streamingTablePushRowV2");
  return env.Undefined();
}

Napi::Value PageBuilderStreamingTableFinish(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  int errorCode = 0;
  pdf_page_builder_streaming_table_finish(p, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.streamingTableFinish");
  return env.Undefined();
}

Napi::Value PageBuilderStreamingTableSetBatchSize(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  size_t batchSize = static_cast<size_t>(requireNumber(info, 1, "batchSize"));
  int errorCode = 0;
  pdf_page_builder_streaming_table_set_batch_size(p, batchSize, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.streamingTableSetBatchSize");
  return env.Undefined();
}

Napi::Value PageBuilderStreamingTablePendingRowCount(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  size_t count = pdf_page_builder_streaming_table_pending_row_count(p);
  return Napi::Number::New(env, static_cast<double>(count));
}

Napi::Value PageBuilderStreamingTableBatchCount(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  size_t count = pdf_page_builder_streaming_table_batch_count(p);
  return Napi::Number::New(env, static_cast<double>(count));
}

Napi::Value PageBuilderStreamingTableFlush(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  int errorCode = 0;
  pdf_page_builder_streaming_table_flush(p, &errorCode);
  throwOnError(env, errorCode, "PageBuilder.streamingTableFlush");
  return env.Undefined();
}

Napi::Value PageBuilderDone(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* p = externPtr(info, 0, "page");
  int errorCode = 0;
  pdf_page_builder_done(p, &errorCode);
  // A finished page is consumed by its builder: its box is emptied so it is
  // not freed again (on error the page stays the caller's).
  if (errorCode == 0) TakeOwned(info[0]);
  throwOnError(env, errorCode, "PageBuilder.done");
  return env.Undefined();
}

Napi::Value PageBuilderFree(const Napi::CallbackInfo& info) {
  if (void* h = externTake(info, 0, "page")) pdf_page_builder_free(h);
  return info.Env().Undefined();
}

// --- Finalisation ----------------------------------------------------------

Napi::Value DocumentBuilderBuild(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* h = externPtr(info, 0, "builder");
  size_t outLen = 0;
  int errorCode = 0;
  uint8_t* data = pdf_document_builder_build(h, &outLen, &errorCode);
  if (!data) {
    throwOnError(env, errorCode, "DocumentBuilder.build");
    throw Napi::Error::New(env, "DocumentBuilder.build: null output");
  }
  return TakeBytes(env, data, outLen);
}

Napi::Value DocumentBuilderSave(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* h = externPtr(info, 0, "builder");
  std::string path = requireString(info, 1, "path");
  int errorCode = 0;
  pdf_document_builder_save(h, path.c_str(), &errorCode);
  throwOnError(env, errorCode, "DocumentBuilder.save");
  return env.Undefined();
}

Napi::Value DocumentBuilderSaveEncrypted(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* h = externPtr(info, 0, "builder");
  std::string path = requireString(info, 1, "path");
  std::string user = requireString(info, 2, "userPassword");
  std::string owner = requireString(info, 3, "ownerPassword");
  int errorCode = 0;
  pdf_document_builder_save_encrypted(h, path.c_str(), user.c_str(), owner.c_str(), &errorCode);
  throwOnError(env, errorCode, "DocumentBuilder.saveEncrypted");
  return env.Undefined();
}

Napi::Value DocumentBuilderToBytesEncrypted(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  void* h = externPtr(info, 0, "builder");
  std::string user = requireString(info, 1, "userPassword");
  std::string owner = requireString(info, 2, "ownerPassword");
  size_t outLen = 0;
  int errorCode = 0;
  uint8_t* data = pdf_document_builder_to_bytes_encrypted(h, user.c_str(), owner.c_str(), &outLen, &errorCode);
  if (!data) {
    throwOnError(env, errorCode, "DocumentBuilder.toBytesEncrypted");
    throw Napi::Error::New(env, "DocumentBuilder.toBytesEncrypted: null output");
  }
  return TakeBytes(env, data, outLen);
}

// --- HTML+CSS pipeline (Phase 2) -------------------------------------------

Napi::Value PdfFromHtmlCss(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  std::string html = requireString(info, 0, "html");
  std::string css = requireString(info, 1, "css");
  if (info.Length() < 3 || !info[2].IsBuffer()) {
    throw Napi::TypeError::New(env, "fontBytes must be a Buffer or Uint8Array");
  }
  auto buf = info[2].As<Napi::Buffer<uint8_t>>();
  int errorCode = 0;
  void* handle = pdf_from_html_css(html.c_str(), css.c_str(), buf.Data(), buf.Length(), &errorCode);
  throwOnError(env, errorCode, "Pdf.fromHtmlCss");
  if (!handle) throw Napi::Error::New(env, "Pdf.fromHtmlCss: null handle");
  return WrapOwned(env, handle, pdf_free);
}

// Phase 2 multi-font cascade: expects (html, css, families[], fontBytes[])
// where families[i] is a JS string and fontBytes[i] is a Buffer/Uint8Array.
Napi::Value PdfFromHtmlCssWithFonts(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  std::string html = requireString(info, 0, "html");
  std::string css = requireString(info, 1, "css");
  if (info.Length() < 4 || !info[2].IsArray() || !info[3].IsArray()) {
    throw Napi::TypeError::New(env, "families and fontBytes must be arrays of equal length");
  }
  auto families = info[2].As<Napi::Array>();
  auto fontArr = info[3].As<Napi::Array>();
  if (families.Length() != fontArr.Length()) {
    throw Napi::TypeError::New(env, "families and fontBytes must be equal-length arrays");
  }
  size_t n = families.Length();
  if (n == 0) {
    throw Napi::Error::New(env, "at least one font must be provided");
  }

  // Own all C strings for the families; font buffers are owned by JS, we
  // just copy their data pointers.
  std::vector<std::string> nameStorage;
  nameStorage.reserve(n);
  std::vector<const char*> namePtrs(n);
  std::vector<const uint8_t*> bytePtrs(n);
  std::vector<size_t> byteLens(n);
  for (size_t i = 0; i < n; i++) {
    Napi::Value nv = families.Get(i);
    if (!nv.IsString()) throw Napi::TypeError::New(env, "families[i] must be a string");
    nameStorage.push_back(nv.As<Napi::String>().Utf8Value());
    namePtrs[i] = nameStorage[i].c_str();
    Napi::Value bv = fontArr.Get(i);
    if (!bv.IsBuffer()) throw Napi::TypeError::New(env, "fontBytes[i] must be a Buffer/Uint8Array");
    auto b = bv.As<Napi::Buffer<uint8_t>>();
    bytePtrs[i] = b.Data();
    byteLens[i] = b.Length();
  }
  int errorCode = 0;
  void* handle = pdf_from_html_css_with_fonts(
      html.c_str(), css.c_str(),
      namePtrs.data(), bytePtrs.data(), byteLens.data(),
      n, &errorCode);
  throwOnError(env, errorCode, "Pdf.fromHtmlCssWithFonts");
  if (!handle) throw Napi::Error::New(env, "Pdf.fromHtmlCssWithFonts: null handle");
  return WrapOwned(env, handle, pdf_free);
}

NODE_API_MODULE(pdf_oxide, Init)
