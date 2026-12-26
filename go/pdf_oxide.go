//go:build cgo

package pdfoxide

// Linking configuration — v0.3.31 onwards.
//
// This file declares only the C function prototypes (the CGo preamble below).
// `#cgo LDFLAGS` directives live in SEPARATE files so we can pick the right
// link path without committing native libraries to the module:
//
//   cgo_dev.go     — built under `//go:build pdf_oxide_dev`. Points at the
//                    Cargo workspace target/ dir. Used inside the monorepo
//                    after `cargo build --release --lib`.
//   cgo_flags.go   — OPTIONAL, generated locally by `cmd/install` for users
//                    who want a committed-per-machine file. Not shipped.
//   (no file)      — consumer exports CGO_CFLAGS / CGO_LDFLAGS after running
//                    `go run github.com/yfedoseev/pdf_oxide/go/cmd/install`.
//                    The installer prints the exact values to export.
//
// Background: static-linking the rustc-produced `libpdf_oxide.a` was adding
// ~310 MB to git history per release (6 platforms × ~50 MB). Shipping the
// archives via GitHub Releases and downloading on demand removes that bloat
// without changing the final binary's runtime characteristics (still a
// self-contained Go binary — no `LD_LIBRARY_PATH` needed).
//
// Regenerate the system-library list per target via:
//   cargo rustc --release --lib --target <triple> -- --print native-static-libs
// The exact list is baked into cmd/install/main.go.
//
// Windows ARM64: still dynamic — must ship pdf_oxide.dll alongside the exe.

/*
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

extern void* pdf_document_open(const char* path, int* error_code);
extern void pdf_document_free(void* handle);
extern int32_t pdf_document_get_page_count(void* handle, int* error_code);
extern void pdf_document_get_version(const void* handle, uint8_t* major, uint8_t* minor);
extern bool pdf_document_has_structure_tree(void* handle);
extern char* pdf_document_extract_text(void* handle, int32_t page_index, int* error_code);
extern char* pdf_document_to_markdown(void* handle, int32_t page_index, int* error_code);
extern char* pdf_document_to_html(void* handle, int32_t page_index, int* error_code);
extern char* pdf_document_to_plain_text(void* handle, int32_t page_index, int* error_code);
extern char* pdf_document_to_markdown_all(void* handle, int* error_code);
extern char* pdf_document_classify_page(void* handle, int32_t page_index, int* error_code);
extern char* pdf_document_classify_document(void* handle, int* error_code);
extern char* pdf_document_structured_warnings(void* handle, int* error_code);
extern char* pdf_document_take_structured_warnings(void* handle, int* error_code);
extern char* pdf_document_extract_text_auto(void* handle, int32_t page_index, int* error_code);
extern char* pdf_document_extract_page_auto(void* handle, int32_t page_index, const char* options_json, int* error_code);
extern char* pdf_document_extract_structured_to_json(void* handle, int32_t page_index, int* error_code);

// Document Editor FFI declarations
extern void* document_editor_open(const char* path, int* error_code);
extern void document_editor_free(void* handle);
extern bool document_editor_is_modified(const void* handle);
extern char* document_editor_get_source_path(const void* handle, int* error_code);
extern void document_editor_get_version(const void* handle, uint8_t* major, uint8_t* minor);
extern int32_t document_editor_get_page_count(void* handle, int* error_code);
extern char* document_editor_get_title(const void* handle, int* error_code);
extern int document_editor_set_title(void* handle, const char* title, int* error_code);
extern char* document_editor_get_author(const void* handle, int* error_code);
extern int document_editor_set_author(void* handle, const char* author, int* error_code);
extern char* document_editor_get_subject(const void* handle, int* error_code);
extern int document_editor_set_subject(void* handle, const char* subject, int* error_code);
extern char* document_editor_get_producer(const void* handle, int* error_code);
extern int document_editor_set_producer(void* handle, const char* producer, int* error_code);
extern char* document_editor_get_creation_date(const void* handle, int* error_code);
extern int document_editor_set_creation_date(void* handle, const char* date_str, int* error_code);
extern int document_editor_save(void* handle, const char* path, int* error_code);

// PDF Creator FFI declarations
extern void* pdf_from_markdown(const char* markdown, int* error_code);
extern void* pdf_from_html(const char* html, int* error_code);
extern void* pdf_from_text(const char* text, int* error_code);
extern int pdf_save(void* handle, const char* path, int* error_code);
extern void* pdf_save_to_bytes(void* handle, int* data_len, int* error_code);
extern int32_t pdf_get_page_count(void* handle, int* error_code);
extern void pdf_free(void* handle);

// Search FFI declarations
extern void* pdf_document_search_page(void* handle, int32_t page_index, const char* search_term, bool case_sensitive, int* error_code);
extern void* pdf_document_search_all(void* handle, const char* search_term, bool case_sensitive, int* error_code);
extern int32_t pdf_document_prepare_search(void* handle, int* error_code);
extern int32_t pdf_document_clear_search_index(void* handle, int* error_code);
extern char* pdf_oxide_search_results_to_json(const void* results, int* error_code);
extern void pdf_oxide_search_result_free(void* handle);

// JSON bulk extractors (one FFI crossing per list, vs N*M per-field calls)
extern char* pdf_oxide_fonts_to_json(const void* fonts, int* error_code);
extern char* pdf_oxide_annotations_to_json(const void* annotations, int* error_code);
extern char* pdf_oxide_elements_to_json(const void* elements, int* error_code);

// Font extraction FFI declarations
extern void* pdf_document_get_embedded_fonts(void* handle, int32_t page_index, int* error_code);
extern void pdf_oxide_font_list_free(void* handle);

// Image extraction FFI declarations
extern void* pdf_document_get_embedded_images(void* handle, int32_t page_index, int* error_code);
extern int32_t pdf_oxide_image_count(const void* images);
extern int32_t pdf_oxide_image_get_width(const void* images, int32_t index, int* error_code);
extern int32_t pdf_oxide_image_get_height(const void* images, int32_t index, int* error_code);
extern char* pdf_oxide_image_get_format(const void* images, int32_t index, int* error_code);
extern char* pdf_oxide_image_get_colorspace(const void* images, int32_t index, int* error_code);
extern int32_t pdf_oxide_image_get_bits_per_component(const void* images, int32_t index, int* error_code);
extern void* pdf_oxide_image_get_data(const void* images, int32_t index, int* data_len, int* error_code);
extern const uint8_t* pdf_oxide_image_get_data_borrowed(const void* images, int32_t index, size_t* data_len, int* error_code);
extern bool pdf_oxide_image_get_bbox(const void* images, int32_t index, float* x, float* y, float* width, float* height, int* error_code);
extern int32_t pdf_oxide_image_get_rotation(const void* images, int32_t index, int* error_code);
extern void pdf_oxide_image_get_matrix(const void* images, int32_t index, float* matrix, int* error_code);
extern void pdf_oxide_image_list_free(void* handle);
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
extern void pdf_oxide_image_handle_list_free(void* handle);

// Annotation extraction FFI declarations
extern void* pdf_document_get_page_annotations(void* handle, int32_t page_index, int* error_code);
extern void pdf_oxide_annotation_list_free(void* handle);

// Page operations FFI declarations
extern float pdf_page_get_width(void* handle, int32_t page_index, int* error_code);
extern float pdf_page_get_height(void* handle, int32_t page_index, int* error_code);
extern int32_t pdf_page_get_rotation(void* handle, int32_t page_index, int* error_code);
extern void pdf_page_get_media_box(void* handle, int32_t page_index, float* x, float* y, float* width, float* height, int* error_code);
extern void pdf_page_get_crop_box(void* handle, int32_t page_index, float* x, float* y, float* width, float* height, int* error_code);
extern void pdf_page_get_art_box(void* handle, int32_t page_index, float* x, float* y, float* width, float* height, int* error_code);
extern void pdf_page_get_bleed_box(void* handle, int32_t page_index, float* x, float* y, float* width, float* height, int* error_code);
extern void pdf_page_get_trim_box(void* handle, int32_t page_index, float* x, float* y, float* width, float* height, int* error_code);
extern void* pdf_page_get_elements(void* handle, int32_t page_index, int* error_code);
extern void pdf_oxide_elements_free(void* handle);

// Advanced annotation FFI declarations

// Barcodes FFI declarations (9 functions)
extern void* pdf_generate_qr_code(const char* data, int error_correction, int32_t size_px, int* error_code);
extern void* pdf_generate_barcode(const char* data, int format, int32_t size_px, int* error_code);
extern uint8_t* pdf_barcode_get_image_png(const void* barcode_handle, int32_t size_px, int32_t* out_len, int* error_code);
extern char* pdf_barcode_get_svg(const void* barcode_handle, int32_t size_px, int* error_code);
extern char* pdf_barcode_get_data(const void* barcode_handle, int* error_code);
extern void pdf_barcode_free(void* handle);

// Signatures FFI declarations (19 functions)
extern void* pdf_certificate_load_from_bytes(const uint8_t* cert_bytes, int32_t cert_len, const char* password, int* error_code);
extern void* pdf_certificate_load_from_pem(const char* cert_pem, const char* key_pem, int* error_code);
extern int32_t pdf_document_get_signature_count(const void* document_handle, int* error_code);
extern void* pdf_document_get_signature(const void* document_handle, int32_t index, int* error_code);
extern int pdf_signature_verify(const void* signature_handle, int* error_code);
extern int pdf_signature_verify_detached(const void* signature_handle, const unsigned char* pdf_data, size_t pdf_len, int* error_code);
extern char* pdf_signature_get_signer_name(const void* signature_handle, int* error_code);
extern int64_t pdf_signature_get_signing_time(const void* signature_handle, int* error_code);
extern char* pdf_signature_get_signing_reason(const void* signature_handle, int* error_code);
extern char* pdf_signature_get_signing_location(const void* signature_handle, int* error_code);
extern char* pdf_certificate_get_subject(const void* certificate_handle, int* error_code);
extern char* pdf_certificate_get_issuer(const void* certificate_handle, int* error_code);
extern char* pdf_certificate_get_serial(const void* certificate_handle, int* error_code);
extern void pdf_certificate_get_validity(const void* certificate_handle, int64_t* not_before, int64_t* not_after, int* error_code);
extern int pdf_certificate_is_valid(const void* certificate_handle, int* error_code);
extern void pdf_signature_free(void* handle);
extern void pdf_certificate_free(void* handle);
extern uint8_t* pdf_sign_bytes(const uint8_t* pdf_data, size_t pdf_len, const void* certificate_handle, const char* reason, const char* location, size_t* out_len, int* error_code);
extern uint8_t* pdf_sign_bytes_into_field(const uint8_t* pdf_data, size_t pdf_len, const void* certificate_handle, const char* field_name, const char* reason, const char* location, size_t* out_len, int* error_code);
extern int pdf_document_sign(void* document_handle, const void* certificate_handle, const char* reason, const char* location, int* error_code);
extern int pdf_document_verify_all_signatures(const void* document_handle, int* error_code);

// PAdES LTV FFI declarations
extern uint8_t* pdf_sign_bytes_pades(const uint8_t* pdf, size_t pdf_len, const void* cert_handle, int32_t level, const char* tsa_url, const char* reason, const char* location, const uint8_t* const* certs, const size_t* cert_lens, size_t n_certs, const uint8_t* const* crls, const size_t* crl_lens, size_t n_crls, const uint8_t* const* ocsps, const size_t* ocsp_lens, size_t n_ocsps, size_t* out_len, int* error_code);
extern int32_t pdf_signature_get_pades_level(const void* sig_handle, int* error_code);
extern void* pdf_document_get_dss(const void* doc_handle, int* error_code);
extern int   pdf_document_has_timestamp(const void* doc_handle, int* error_code);
extern int32_t pdf_dss_cert_count(const void* dss);
extern int32_t pdf_dss_crl_count(const void* dss);
extern int32_t pdf_dss_ocsp_count(const void* dss);
extern int32_t pdf_dss_vri_count(const void* dss);
extern uint8_t* pdf_dss_get_cert(const void* dss, int32_t index, size_t* out_len, int* error_code);
extern uint8_t* pdf_dss_get_crl(const void* dss, int32_t index, size_t* out_len, int* error_code);
extern uint8_t* pdf_dss_get_ocsp(const void* dss, int32_t index, size_t* out_len, int* error_code);
extern void pdf_dss_free(void* dss);

// Rendering FFI declarations (21 functions)
extern void* pdf_render_page(void* document_handle, int32_t page_index, int32_t format, int* error_code);
extern void* pdf_render_page_zoom(void* document_handle, int32_t page_index, float zoom_level, int32_t format, int* error_code);
extern void* pdf_render_page_fit(void* document_handle, int32_t page_index, int32_t fit_width, int32_t fit_height, int32_t format, int* error_code);
extern void* pdf_render_page_thumbnail(void* document_handle, int32_t page_index, int32_t thumbnail_size, int32_t format, int* error_code);
extern void* pdf_render_page_with_options(void* document_handle, int32_t page_index, int32_t dpi, int32_t format, float bg_r, float bg_g, float bg_b, float bg_a, int32_t transparent_background, int32_t render_annotations, int32_t jpeg_quality, int* error_code);
extern int32_t pdf_get_rendered_image_width(const void* image_handle, int* error_code);
extern int32_t pdf_get_rendered_image_height(const void* image_handle, int* error_code);
extern void* pdf_get_rendered_image_data(const void* image_handle, int32_t* data_len, int* error_code);
extern const uint8_t* pdf_get_rendered_image_data_borrowed(const void* image_handle, size_t* data_len, int* error_code);
extern int pdf_save_rendered_image(const void* image_handle, const char* file_path, int* error_code);
extern void pdf_rendered_image_free(void* handle);
extern void* pdf_render_page_raw(void* document_handle, int32_t page_index, int32_t dpi, int32_t* out_width, int32_t* out_height, int* error_code);
extern void* pdf_render_page_region(void* document_handle, int32_t page_index, float crop_x, float crop_y, float crop_width, float crop_height, int32_t format, int* error_code);

// TSA (Time Stamp Authority) FFI declarations
extern void* pdf_timestamp_parse(const uint8_t* bytes, size_t len, int* error_code);
extern void* pdf_tsa_client_create(const char* url, const char* username, const char* password, int32_t timeout, int32_t hash_algo, bool use_nonce, bool cert_req, int* error_code);
extern void pdf_tsa_client_free(void* client);
extern void* pdf_tsa_request_timestamp(const void* client, const uint8_t* data, size_t data_len, int* error_code);
extern void* pdf_tsa_request_timestamp_hash(const void* client, const uint8_t* hash, size_t hash_len, int32_t hash_algo, int* error_code);
extern int64_t pdf_timestamp_get_time(const void* timestamp, int* error_code);
extern char* pdf_timestamp_get_serial(const void* timestamp, int* error_code);
extern char* pdf_timestamp_get_tsa_name(const void* timestamp, int* error_code);
extern char* pdf_timestamp_get_policy_oid(const void* timestamp, int* error_code);
extern int32_t pdf_timestamp_get_hash_algorithm(const void* timestamp, int* error_code);
extern const uint8_t* pdf_timestamp_get_message_imprint(const void* timestamp, size_t* out_len, int* error_code);
extern bool pdf_timestamp_verify(const void* timestamp, int* error_code);
extern void pdf_timestamp_free(void* timestamp);

// PDF/UA Validation FFI declarations
extern void* pdf_validate_pdf_ua(const void* document, int32_t level, int* error_code);
extern bool pdf_pdf_ua_is_accessible(const void* results, int* error_code);
extern int32_t pdf_pdf_ua_error_count(const void* results);
extern char* pdf_pdf_ua_get_error(const void* results, int32_t index, int* error_code);
extern void pdf_pdf_ua_results_free(void* results);

// FDF/XFDF Import/Export FFI declarations
extern uint8_t* pdf_document_export_form_data_to_bytes(const void* document, int32_t format_type, size_t* out_len, int* error_code);

// New FFI functions (v0.3.24)
extern void* pdf_document_open_from_bytes(const uint8_t* data, size_t len, int* error_code);
extern void* pdf_document_open_with_password(const char* path, const char* password, int* error_code);
extern bool pdf_document_is_encrypted(const void* handle);
extern bool pdf_document_authenticate(void* handle, const char* password, int* error_code);
extern char* pdf_document_extract_all_text(void* handle, int* error_code);
extern char* pdf_document_to_html_all(void* handle, int* error_code);
extern char* pdf_document_to_plain_text_all(void* handle, int* error_code);

// Granular extraction
extern void* pdf_document_extract_chars(void* handle, int32_t page_index, int* error_code);
extern int32_t pdf_oxide_char_count(const void* chars);
extern uint32_t pdf_oxide_char_get_char(const void* chars, int32_t index, int* error_code);
extern void pdf_oxide_char_get_bbox(const void* chars, int32_t index, float* x, float* y, float* w, float* h, int* error_code);
extern char* pdf_oxide_char_get_font_name(const void* chars, int32_t index, int* error_code);
extern float pdf_oxide_char_get_font_size(const void* chars, int32_t index, int* error_code);
extern bool pdf_oxide_char_get_synthetic(const void* chars, int32_t index, int* error_code);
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
extern void* pdf_document_extract_chars_with_options(void* handle, int32_t page_index, int32_t reading_order, bool use_to_unicode, int* error_code);
extern void* pdf_page_get_elements_with_reading_order(void* handle, int32_t page_index, int32_t reading_order, int* error_code);
extern char* pdf_document_read_json(void* handle, const char* name, int32_t page_index, const char* arg, int* error_code);
extern char* pdf_document_to_markdown_with_options(void* handle, int32_t page_index, const char* options_json, int* error_code);
extern char* pdf_document_to_html_with_options(void* handle, int32_t page_index, const char* options_json, int* error_code);
extern char* pdf_document_to_plain_text_with_options(void* handle, int32_t page_index, const char* options_json, int* error_code);
extern char* pdf_document_to_markdown_all_with_options(void* handle, const char* options_json, int* error_code);
extern char* pdf_document_to_html_all_with_options(void* handle, const char* options_json, int* error_code);
extern char* pdf_document_to_plain_text_all_with_options(void* handle, const char* options_json, int* error_code);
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

extern void* pdf_document_extract_tables(void* handle, int32_t page_index, int* error_code);
extern void pdf_oxide_table_list_free(void* handle);

// Whole-list records: every item of a word, character, line or table list in
// one call, its strings borrowed from the list until the list is freed. The
// layouts are the C ABI's (PdfOxide*Record in pdf_oxide.h).
typedef struct { const char* ptr; uintptr_t len; } PdfOxideStr;
typedef struct {
	int64_t sequence; PdfOxideStr text; PdfOxideStr font_name;
	float x, y, width, height, font_size, rotation_degrees; uint8_t is_bold;
} PdfOxideWordRecord;
typedef struct {
	uint64_t sequence; PdfOxideStr font_name; uint32_t character;
	float x, y, width, height, font_size, ascent, descent, rendered_advance;
	float matrix[6]; float font_ascent, font_descent;
	uint8_t synthetic, has_matrix, has_font_ascent, has_font_descent;
	float color[3]; float stroke_color[3];
	uint8_t render_mode, has_stroke_color;
} PdfOxideCharRecord;
typedef struct { PdfOxideStr text; float x, y, width, height; int32_t word_count; } PdfOxideLineRecord;
typedef struct { const PdfOxideStr* cells; int32_t row_count, col_count; uint8_t has_header; } PdfOxideTableRecord;
extern const PdfOxideWordRecord* pdf_oxide_word_list_records(const void* words, int32_t* count, int* error_code);
extern const PdfOxideCharRecord* pdf_oxide_char_list_records(const void* chars, int32_t* count, int* error_code);
extern const PdfOxideLineRecord* pdf_oxide_line_list_records(const void* lines, int32_t* count, int* error_code);
extern const PdfOxideTableRecord* pdf_oxide_table_list_records(const void* tables, int32_t* count, int* error_code);
extern int32_t pdf_oxide_table_count(const void* tables);
extern int32_t pdf_oxide_table_get_row_count(const void* tables, int32_t index, int* error_code);
extern int32_t pdf_oxide_table_get_col_count(const void* tables, int32_t index, int* error_code);
extern char* pdf_oxide_table_get_cell_text(const void* tables, int32_t table_index, int32_t row, int32_t col, int* error_code);
extern bool pdf_oxide_table_has_header(const void* tables, int32_t index, int* error_code);

// Region extraction
extern char* pdf_document_extract_text_in_rect(void* handle, int32_t page_index, float x, float y, float w, float h, int* error_code);
extern void* pdf_document_extract_words_in_rect(void* handle, int32_t page_index, float x, float y, float w, float h, int* error_code);
extern void* pdf_document_extract_images_in_rect(void* handle, int32_t page_index, float x, float y, float w, float h, int* error_code);

// Forms
extern void* pdf_document_get_form_fields(void* handle, int* error_code);
extern int32_t pdf_oxide_form_field_count(const void* fields);
extern char* pdf_oxide_form_field_get_name(const void* fields, int32_t index, int* error_code);
extern char* pdf_oxide_form_field_get_type(const void* fields, int32_t index, int* error_code);
extern char* pdf_oxide_form_field_get_value(const void* fields, int32_t index, int* error_code);
extern bool pdf_oxide_form_field_is_readonly(const void* fields, int32_t index, int* error_code);
extern bool pdf_oxide_form_field_is_required(const void* fields, int32_t index, int* error_code);
extern void pdf_oxide_form_field_list_free(void* handle);
extern bool pdf_document_has_xfa(void* handle);

// Artifact removal
extern int32_t pdf_document_remove_headers(void* handle, float threshold, int* error_code);
extern int32_t pdf_document_remove_footers(void* handle, float threshold, int* error_code);
extern int32_t pdf_document_remove_artifacts(void* handle, float threshold, int* error_code);
extern int pdf_document_erase_header(void* handle, int32_t page_index, int* error_code);
extern int pdf_document_erase_footer(void* handle, int32_t page_index, int* error_code);
extern int pdf_document_erase_artifacts(void* handle, int32_t page_index, int* error_code);

// Editor: page operations
extern int32_t document_editor_delete_page(void* handle, int32_t page_index, int* error_code);
extern int32_t document_editor_move_page(void* handle, int32_t from, int32_t to, int* error_code);
extern int32_t document_editor_get_page_rotation(void* handle, int32_t page, int* error_code);
extern int32_t document_editor_set_page_rotation(void* handle, int32_t page, int32_t degrees, int* error_code);
extern int32_t document_editor_erase_region(void* handle, int32_t page, float x, float y, float w, float h, int* error_code);
extern int32_t document_editor_flatten_annotations(void* handle, int32_t page, int* error_code);
extern int32_t document_editor_flatten_all_annotations(void* handle, int* error_code);
extern int32_t document_editor_crop_margins(void* handle, float left, float right, float top, float bottom, int* error_code);
extern int32_t document_editor_merge_from(void* handle, const char* source_path, int* error_code);
extern int32_t document_editor_save_encrypted(void* handle, const char* path, const char* user_password, const char* owner_password, int* error_code);

// Editor: new functions (v0.3.39)
extern void* document_editor_open_from_bytes(const uint8_t* data, size_t len, int* error_code);
extern uint8_t* document_editor_save_to_bytes(void* handle, size_t* out_len, int* error_code);
extern uint8_t* document_editor_save_to_bytes_with_options(void* handle, bool compress, bool garbage_collect, bool linearize, size_t* out_len, int* error_code);

// Editor: v0.3.40 additions
extern void* document_editor_extract_pages_to_bytes(void* handle, int32_t* pages, size_t count, size_t* out_len, int* error_code);
extern int document_editor_convert_to_pdf_a(void* handle, int32_t level, int* error_code);
extern void* document_editor_save_encrypted_to_bytes(void* handle, const char* user_password, const char* owner_password, size_t* out_len, int* error_code);
extern char* document_editor_get_keywords(const void* handle, int* error_code);
extern int   document_editor_set_keywords(void* handle, const char* keywords, int* error_code);
extern int32_t document_editor_merge_from_bytes(void* handle, const uint8_t* data, size_t len, int* error_code);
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

// PDF creation extras
extern void* pdf_from_image(const char* path, int* error_code);
extern void* pdf_from_image_bytes(const uint8_t* data, int32_t data_len, int* error_code);
extern void* pdf_merge(const char** paths, int32_t path_count, int32_t* data_len, int* error_code);

// Compliance
extern void* pdf_validate_pdf_a_level(void* document, int32_t level, int* error_code);
extern bool pdf_pdf_a_is_compliant(const void* results, int* error_code);
extern int32_t pdf_pdf_a_error_count(const void* results);
extern int32_t pdf_pdf_a_warning_count(const void* results);
extern char* pdf_pdf_a_get_error(const void* results, int32_t index, int* error_code);
extern char* pdf_pdf_a_get_warning(const void* results, int32_t index, int* error_code);
extern void pdf_pdf_a_results_free(void* results);

extern void* pdf_validate_pdf_x_level(void* document, int32_t level, int* error_code);
extern bool pdf_pdf_x_is_compliant(const void* results, int* error_code);
extern int32_t pdf_pdf_x_error_count(const void* results);
extern char* pdf_pdf_x_get_error(const void* results, int32_t index, int* error_code);
extern void pdf_pdf_x_results_free(void* results);
extern int32_t pdf_pdf_x_warning_count(const void* results);
extern char* pdf_pdf_x_get_warning(const void* results, int32_t index, int* error_code);
extern int32_t pdf_pdf_x_unchecked_rule_count(const void* results);
extern char* pdf_pdf_x_get_unchecked_rule(const void* results, int32_t index, int* error_code);

// Paths, labels, XMP, outline
extern void* pdf_document_extract_paths(void* handle, int32_t page_index, int* error_code);
extern int32_t pdf_oxide_path_count(const void* paths);
extern void pdf_oxide_path_get_bbox(const void* paths, int32_t index, float* x, float* y, float* w, float* h, int* error_code);
extern void pdf_oxide_path_get_rendered_bbox(const void* paths, int32_t index, float* x, float* y, float* w, float* h, int* error_code);
extern float pdf_oxide_path_get_stroke_width(const void* paths, int32_t index, int* error_code);
extern bool pdf_oxide_path_has_stroke(const void* paths, int32_t index, int* error_code);
extern bool pdf_oxide_path_has_fill(const void* paths, int32_t index, int* error_code);
extern int32_t pdf_oxide_path_get_operation_count(const void* paths, int32_t index, int* error_code);
extern void pdf_oxide_path_list_free(void* handle);
extern char* pdf_document_get_page_labels(void* handle, int* error_code);
extern char* pdf_document_get_xmp_metadata(void* handle, int* error_code);
extern char* pdf_document_get_info_json(void* handle, int* error_code);
extern char* pdf_document_get_viewer_settings(void* handle, int* error_code);
extern char* pdf_document_get_open_action(void* handle, int* error_code);
extern char* pdf_document_get_outline(void* handle, int* error_code);
extern char* pdf_document_plan_split_by_bookmarks(void* handle, const char* options_json, int* error_code);

// Form mutation + flatten
extern int32_t pdf_editor_import_fdf_bytes(const void* document, const uint8_t* data, size_t data_len, int* error_code);
extern int32_t pdf_editor_import_xfdf_bytes(const void* document, const uint8_t* data, size_t data_len, int* error_code);
extern int32_t document_editor_set_form_field_value(void* handle, const char* name, const char* value, int* error_code);
extern int32_t document_editor_flatten_forms(void* handle, int* error_code);
extern int32_t document_editor_flatten_forms_on_page(void* handle, int32_t page_index, int* error_code);
extern int32_t document_editor_flatten_warnings_count(const void* handle);
extern char*   document_editor_flatten_warning(const void* handle, int32_t index, int* error_code);

// Region extraction extras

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

// OCR (v0.3.27 — FFI bridge wrapping src/ocr::OcrEngine)
// Returns _ERR_UNSUPPORTED when the Rust crate was built without --features ocr.
extern void* pdf_ocr_engine_create(const char* det_model_path, const char* rec_model_path, const char* dict_path, int* error_code);
extern void pdf_ocr_engine_free(void* engine);
extern bool pdf_ocr_page_needs_ocr(void* document, int32_t page_index, int* error_code);
extern char* pdf_ocr_extract_text(void* document, int32_t page_index, const void* engine, int* error_code);

extern void free_string(char* ptr);
extern char* pdf_oxide_last_error_message(void);
extern void free_bytes(void* ptr);

// Office format import (v0.3.41)
extern uint8_t* pdf_document_to_docx(void* handle, size_t* out_len, int* error_code);
extern uint8_t* pdf_document_to_pptx(void* handle, size_t* out_len, int* error_code);
extern uint8_t* pdf_document_to_xlsx(void* handle, size_t* out_len, int* error_code);
extern void* pdf_document_open_from_docx_bytes(const uint8_t* data, size_t len, int* error_code);
extern void* pdf_document_open_from_pptx_bytes(const uint8_t* data, size_t len, int* error_code);
extern void* pdf_document_open_from_xlsx_bytes(const uint8_t* data, size_t len, int* error_code);

// PDF/A conversion + source-byte readback (v0.3.68 coverage)
extern bool pdf_convert_to_pdf_a(void* document, int32_t level, int* error_code);
extern uint8_t* pdf_document_get_source_bytes(void* document, size_t* out_len, int* error_code);

// Search result accessors (v0.3.68 coverage)
extern int32_t pdf_oxide_search_result_count(const void* results);
extern char* pdf_oxide_search_result_get_text(const void* results, int32_t index, int* error_code);
extern int32_t pdf_oxide_search_result_get_page(const void* results, int32_t index, int* error_code);
extern void pdf_oxide_search_result_get_bbox(const void* results, int32_t index, float* x, float* y, float* width, float* height, int* error_code);
extern int32_t pdf_oxide_search_result_get_span_box_count(const void* results, int32_t index, int* error_code);
extern void pdf_oxide_search_result_get_span_box(const void* results, int32_t index, int32_t box_index, float* x, float* y, float* width, float* height, int* error_code);
extern bool pdf_oxide_search_result_get_bbox_from_glyphs(const void* results, int32_t index, int* error_code);

// Global tunables (v0.3.68 coverage)
extern int64_t pdf_oxide_set_max_ops_per_stream(int64_t limit);
extern int32_t pdf_oxide_set_preserve_unmapped_glyphs(int32_t preserve);

// Extended render with excluded-layer list (v0.3.68 coverage)
extern void* pdf_render_page_with_options_ex(void* document_handle, int32_t page_index, int32_t dpi, int32_t format, float bg_r, float bg_g, float bg_b, float bg_a, int32_t transparent_background, int32_t render_annotations, int32_t jpeg_quality, const char* const* excluded_layers, size_t excluded_layers_count, int* error_code);

// PAdES signing via #[repr(C)] options struct (v0.3.68 coverage)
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
*/
import "C"

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"runtime"
	"strings"
	"sync"
	"time"
	"unsafe"
)

// PdfDocument represents an open PDF document.
//
// A *PdfDocument is safe to share across goroutines. Reads take a shared lock
// and run concurrently: the native document is safe to share across threads,
// and the "parse error (code 5)" that once forced an exclusive lock here was a
// split-lock race in the native object reader, fixed in v0.3.79. Close, and
// the few calls whose C ABI functions take the document mutably, take the
// exclusive lock.
type PdfDocument struct {
	mu     sync.RWMutex
	handle unsafe.Pointer
	closed bool
}

// ffiError wraps a C.int FFI error code into a fully populated *Error. It is
// the canonical cgo-backend constructor for every error returned from the FFI
// boundary. Sentinels, Error struct, and sentinelForCode live in types.go.
func ffiError(errorCode C.int) error {
	return newFFIError(int(errorCode), 3)
}

// nativeReason is the reason the core gave for the last failure on this OS
// thread, or "" when it gave none.
func nativeReason() string {
	reason := C.pdf_oxide_last_error_message()
	if reason == nil {
		return ""
	}
	defer C.free_string(reason)
	return C.GoString(reason)
}

// Open opens a PDF document from file path
func Open(path string) (*PdfDocument, error) {
	defer lockOSThread()()
	if err := checkNoNUL(path); err != nil {
		return nil, err
	}
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))

	var errorCode C.int
	handle := C.pdf_document_open(cPath, &errorCode)

	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}

	if handle == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to open document: %w", ErrInternal)
	}

	return newPdfDocument(handle), nil
}

// newPdfDocument wraps an open native handle. The finalizer is only a backstop
// for a forgotten Close; callers should still close the document themselves.
func newPdfDocument(handle unsafe.Pointer) *PdfDocument {
	doc := &PdfDocument{handle: handle}
	runtime.SetFinalizer(doc, finalizeDocument)
	return doc
}

// finalizeDocument closes a document its owner forgot to close.
func finalizeDocument(doc *PdfDocument) { _ = doc.Close() }

// newDocumentEditor wraps an open native editor handle, with the same finalizer
// backstop as newPdfDocument.
func newDocumentEditor(handle unsafe.Pointer) *DocumentEditor {
	editor := &DocumentEditor{handle: handle}
	runtime.SetFinalizer(editor, finalizeEditor)
	return editor
}

// finalizeEditor closes an editor its owner forgot to close.
func finalizeEditor(editor *DocumentEditor) { editor.Close() }

// Close closes the document and releases resources.
// It is safe to call Close multiple times.
func (doc *PdfDocument) Close() error {
	doc.mu.Lock()
	defer doc.mu.Unlock()
	if !doc.closed && doc.handle != nil {
		C.pdf_document_free(doc.handle)
		doc.closed = true
		doc.handle = nil
	}
	return nil
}

// acquireRead takes the shared lock and checks the document is open. Caller
// must call doc.mu.RUnlock() when done. Readers run concurrently: the native
// document is safe to share across threads (its C ABI hands out a shared
// reference, and its caches are internally locked).
func (doc *PdfDocument) acquireRead() error {
	doc.mu.RLock()
	if doc.closed {
		doc.mu.RUnlock()
		return ErrDocumentClosed
	}
	return nil
}

// acquireWrite takes the exclusive lock and checks the document is open, for
// the calls whose C ABI functions take the document mutably (signing, the
// signature and form-data exporters, the source bytes). Caller must call
// doc.mu.Unlock() when done.
func (doc *PdfDocument) acquireWrite() error {
	doc.mu.Lock()
	if doc.closed {
		doc.mu.Unlock()
		return ErrDocumentClosed
	}
	return nil
}

// PageCount returns the number of pages in the document
func (doc *PdfDocument) PageCount() (int, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return 0, err
	}
	defer doc.mu.RUnlock()

	var errorCode C.int
	count := C.pdf_document_get_page_count(doc.handle, &errorCode)

	if errorCode != 0 {
		return 0, ffiError(errorCode)
	}

	return int(count), nil
}

// Version returns the PDF version as (major, minor). It returns an error
// (wrapping ErrDocumentClosed) if the document has been closed.
func (doc *PdfDocument) Version() (major, minor uint8, err error) {
	if err := doc.acquireRead(); err != nil {
		return 0, 0, err
	}
	defer doc.mu.RUnlock()
	var cmajor, cminor C.uint8_t
	C.pdf_document_get_version(doc.handle, &cmajor, &cminor)
	return uint8(cmajor), uint8(cminor), nil
}

// HasStructureTree reports whether the document has a Tagged PDF structure
// tree. It returns an error (wrapping ErrDocumentClosed) if the document has
// been closed.
func (doc *PdfDocument) HasStructureTree() (bool, error) {
	if err := doc.acquireRead(); err != nil {
		return false, err
	}
	defer doc.mu.RUnlock()
	return bool(C.pdf_document_has_structure_tree(doc.handle)), nil
}

// ExtractText extracts plain text from a page
func (doc *PdfDocument) ExtractText(pageIndex int) (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()

	if pageIndex < 0 {
		return "", ErrInvalidPageIndex
	}

	var errorCode C.int
	cText := C.pdf_document_extract_text(doc.handle, C.int32_t(pageIndex), &errorCode)

	if errorCode != 0 {
		return "", ffiError(errorCode)
	}

	if cText == nil {
		return "", ErrInternal
	}

	text := C.GoString(cText)
	C.free_string(cText)

	return text, nil
}

// ClassifyPage returns a cheap per-page text-vs-OCR classification as a
// JSON PageClassification string (— the frozen cross-binding
// envelope; json.Unmarshal it). No OCR/rasterisation.
func (doc *PdfDocument) ClassifyPage(pageIndex int) (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()
	if pageIndex < 0 {
		return "", ErrInvalidPageIndex
	}
	var errorCode C.int
	c := C.pdf_document_classify_page(doc.handle, C.int32_t(pageIndex), &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	if c == nil {
		return "", ErrInternal
	}
	s := C.GoString(c)
	C.free_string(c)
	return s, nil
}

// ClassifyDocument returns a JSON DocumentClassification string
// (per-page kinds + pages_needing_ocr + summary).
func (doc *PdfDocument) ClassifyDocument() (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	c := C.pdf_document_classify_document(doc.handle, &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	if c == nil {
		return "", ErrInternal
	}
	s := C.GoString(c)
	C.free_string(c)
	return s, nil
}

// StructuredWarningsJSON returns the document's structured diagnostics as the
// raw C-ABI JSON array ("[]" when there are none). Prefer StructuredWarnings,
// which returns records; this is here for callers forwarding the wire format
// verbatim. Non-destructive: a later call returns the same entries plus any
// raised since.
//
// Each entry carries a snake_case "category" token; new tokens are added in
// minor releases, so callers must tolerate ones they do not know.
func (doc *PdfDocument) StructuredWarningsJSON() (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	c := C.pdf_document_structured_warnings(doc.handle, &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	if c == nil {
		return "", ErrInternal
	}
	s := C.GoString(c)
	C.free_string(c)
	return s, nil
}

// TakeStructuredWarningsJSON is StructuredWarningsJSON but draining: the returned
// entries are removed, so a batch pipeline can read per document without the
// sink growing across the run.
func (doc *PdfDocument) TakeStructuredWarningsJSON() (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	c := C.pdf_document_take_structured_warnings(doc.handle, &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	if c == nil {
		return "", ErrInternal
	}
	s := C.GoString(c)
	C.free_string(c)
	return s, nil
}

// ExtractTextAuto auto-routes text-vs-OCR per page with graceful native
// fallback (never an opaque OCR error — an earlier report).
func (doc *PdfDocument) ExtractTextAuto(pageIndex int) (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()
	if pageIndex < 0 {
		return "", ErrInvalidPageIndex
	}
	var errorCode C.int
	c := C.pdf_document_extract_text_auto(doc.handle, C.int32_t(pageIndex), &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	if c == nil {
		return "", ErrInternal
	}
	s := C.GoString(c)
	C.free_string(c)
	return s, nil
}

// ExtractPageAuto returns a JSON PageExtraction string (per-region bbox
// + typed reason; never bare-empty). Configure via functional options
// (the idiomatic Go surface — WithMode, WithImageTables, …).
func (doc *PdfDocument) ExtractPageAuto(pageIndex int, opts ...AutoOption) (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()
	if pageIndex < 0 {
		return "", ErrInvalidPageIndex
	}
	cOpts := C.CString(autoOptionsJSON(opts))
	defer C.free(unsafe.Pointer(cOpts))
	var errorCode C.int
	c := C.pdf_document_extract_page_auto(doc.handle, C.int32_t(pageIndex), cOpts, &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	if c == nil {
		return "", ErrInternal
	}
	s := C.GoString(c)
	C.free_string(c)
	return s, nil
}

// ExtractStructured returns a structure-tree-ordered extraction of the page
// as a JSON StructuredPage string ({page_index, page_width, page_height,
// regions:[{kind, text, bbox, spans, column_index}]}). Callers unmarshal the
// JSON themselves.
func (doc *PdfDocument) ExtractStructured(page int) (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()

	if page < 0 {
		return "", ErrInvalidPageIndex
	}

	var errorCode C.int
	cText := C.pdf_document_extract_structured_to_json(doc.handle, C.int32_t(page), &errorCode)

	if errorCode != 0 {
		return "", ffiError(errorCode)
	}

	if cText == nil {
		return "", ErrInternal
	}

	text := C.GoString(cText)
	C.free_string(cText)

	return text, nil
}

// ToMarkdown converts a page to Markdown format
func (doc *PdfDocument) ToMarkdown(pageIndex int) (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()

	var errorCode C.int
	cMarkdown := C.pdf_document_to_markdown(doc.handle, C.int32_t(pageIndex), &errorCode)

	if errorCode != 0 {
		return "", ffiError(errorCode)
	}

	markdown := C.GoString(cMarkdown)
	C.free_string(cMarkdown)

	return markdown, nil
}

// ToHtml converts a page to HTML format
func (doc *PdfDocument) ToHtml(pageIndex int) (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()

	var errorCode C.int
	cHtml := C.pdf_document_to_html(doc.handle, C.int32_t(pageIndex), &errorCode)

	if errorCode != 0 {
		return "", ffiError(errorCode)
	}

	html := C.GoString(cHtml)
	C.free_string(cHtml)

	return html, nil
}

// ToPlainText converts a page to plain text format
func (doc *PdfDocument) ToPlainText(pageIndex int) (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()

	var errorCode C.int
	cText := C.pdf_document_to_plain_text(doc.handle, C.int32_t(pageIndex), &errorCode)

	if errorCode != 0 {
		return "", ffiError(errorCode)
	}

	text := C.GoString(cText)
	C.free_string(cText)

	return text, nil
}

// ToMarkdownAll converts all pages to Markdown format
func (doc *PdfDocument) ToMarkdownAll() (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()

	var errorCode C.int
	cMarkdown := C.pdf_document_to_markdown_all(doc.handle, &errorCode)

	if errorCode != 0 {
		return "", ffiError(errorCode)
	}

	markdown := C.GoString(cMarkdown)
	C.free_string(cMarkdown)

	return markdown, nil
}

// ToDocxBytes converts the entire PDF to DOCX bytes.
func (doc *PdfDocument) ToDocxBytes() ([]byte, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()

	var outLen C.size_t
	var errorCode C.int
	ptr := C.pdf_document_to_docx(doc.handle, &outLen, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if ptr == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to convert to DOCX: %w", ErrInternal)
	}
	result, err := copyNativeBytes(unsafe.Pointer(ptr), outLen)
	C.free_bytes(unsafe.Pointer(ptr))
	if err != nil {
		return nil, err
	}
	return result, nil
}

// ToPptxBytes converts the entire PDF to PPTX bytes.
func (doc *PdfDocument) ToPptxBytes() ([]byte, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()

	var outLen C.size_t
	var errorCode C.int
	ptr := C.pdf_document_to_pptx(doc.handle, &outLen, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if ptr == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to convert to PPTX: %w", ErrInternal)
	}
	result, err := copyNativeBytes(unsafe.Pointer(ptr), outLen)
	C.free_bytes(unsafe.Pointer(ptr))
	if err != nil {
		return nil, err
	}
	return result, nil
}

// ToXlsxBytes converts the entire PDF to XLSX bytes.
func (doc *PdfDocument) ToXlsxBytes() ([]byte, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()

	var outLen C.size_t
	var errorCode C.int
	ptr := C.pdf_document_to_xlsx(doc.handle, &outLen, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if ptr == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to convert to XLSX: %w", ErrInternal)
	}
	result, err := copyNativeBytes(unsafe.Pointer(ptr), outLen)
	C.free_bytes(unsafe.Pointer(ptr))
	if err != nil {
		return nil, err
	}
	return result, nil
}

// ConvertToPdfA converts the open document to PDF/A in place. level selects
// the conformance level (the integer code accepted by the Rust core; e.g.
// PDF/A-2B). Returns true on success. Requires the cgo build with the
// conversion feature; otherwise an FFI error is returned.
func (doc *PdfDocument) ConvertToPdfA(level int) (bool, error) {
	defer lockOSThread()()
	// The conversion replaces the document: no read may run beside it.
	if err := doc.acquireWrite(); err != nil {
		return false, err
	}
	defer doc.mu.Unlock()

	var errorCode C.int
	ok := C.pdf_convert_to_pdf_a(doc.handle, C.int32_t(level), &errorCode)
	if errorCode != 0 {
		return false, ffiError(errorCode)
	}
	return bool(ok), nil
}

// SourceBytes returns a copy of the document's current source bytes, after
// any in-place conversion (such as ConvertToPdfA). The returned slice is
// owned by Go.
func (doc *PdfDocument) SourceBytes() ([]byte, error) {
	defer lockOSThread()()
	if err := doc.acquireWrite(); err != nil {
		return nil, err
	}
	defer doc.mu.Unlock()

	var outLen C.size_t
	var errorCode C.int
	ptr := C.pdf_document_get_source_bytes(doc.handle, &outLen, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if ptr == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to read source bytes: %w", ErrInternal)
	}
	result, err := copyNativeBytes(unsafe.Pointer(ptr), outLen)
	C.free_bytes(unsafe.Pointer(ptr))
	if err != nil {
		return nil, err
	}
	return result, nil
}

// OpenFromDocxBytes opens a PDF document converted from DOCX bytes.
func OpenFromDocxBytes(data []byte) (*PdfDocument, error) {
	defer lockOSThread()()
	if len(data) == 0 {
		return nil, ErrEmptyContent
	}
	var errorCode C.int
	handle := C.pdf_document_open_from_docx_bytes((*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(len(data)), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	return newPdfDocument(handle), nil
}

// OpenFromPptxBytes opens a PDF document converted from PPTX bytes.
func OpenFromPptxBytes(data []byte) (*PdfDocument, error) {
	defer lockOSThread()()
	if len(data) == 0 {
		return nil, ErrEmptyContent
	}
	var errorCode C.int
	handle := C.pdf_document_open_from_pptx_bytes((*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(len(data)), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	return newPdfDocument(handle), nil
}

// OpenFromXlsxBytes opens a PDF document converted from XLSX bytes.
func OpenFromXlsxBytes(data []byte) (*PdfDocument, error) {
	defer lockOSThread()()
	if len(data) == 0 {
		return nil, ErrEmptyContent
	}
	var errorCode C.int
	handle := C.pdf_document_open_from_xlsx_bytes((*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(len(data)), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	return newPdfDocument(handle), nil
}

// IsClosed returns whether the document is closed
func (doc *PdfDocument) IsClosed() bool {
	doc.mu.RLock()
	defer doc.mu.RUnlock()
	return doc.closed
}

// DocumentEditor represents a PDF document editor for modifying metadata and
// properties. It is safe for concurrent use by multiple goroutines — all
// public methods acquire an internal RWMutex.
type DocumentEditor struct {
	mu     sync.RWMutex
	handle unsafe.Pointer
	closed bool
}

// acquireRead takes the editor's exclusive lock and verifies the editor
// is not closed. It is named for the calls that do not change the document,
// but it is exclusive on purpose: the native editor is reached through a
// mutable reference on every call, so even its getters must not overlap. On success the caller MUST defer editor.mu.Unlock(). On
// failure the lock is released automatically and an error is returned.
func (editor *DocumentEditor) acquireRead() error {
	editor.mu.Lock()
	if editor.closed {
		editor.mu.Unlock()
		return ErrEditorClosed
	}
	return nil
}

// acquireWrite takes the editor's write lock and verifies the editor is not
// closed. On success the caller MUST defer editor.mu.Unlock().
func (editor *DocumentEditor) acquireWrite() error {
	editor.mu.Lock()
	if editor.closed {
		editor.mu.Unlock()
		return ErrEditorClosed
	}
	return nil
}

// OpenEditor opens a PDF document for editing metadata
func OpenEditor(path string) (*DocumentEditor, error) {
	defer lockOSThread()()
	if err := checkNoNUL(path); err != nil {
		return nil, err
	}
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))

	var errorCode C.int
	handle := C.document_editor_open(cPath, &errorCode)

	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}

	if handle == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to open document editor: %w", ErrInternal)
	}

	return newDocumentEditor(handle), nil
}

// Close closes the editor and releases resources. Safe to call multiple times.
func (editor *DocumentEditor) Close() {
	editor.mu.Lock()
	defer editor.mu.Unlock()
	if !editor.closed && editor.handle != nil {
		C.document_editor_free(editor.handle)
		editor.closed = true
		editor.handle = nil
	}
}

// IsModified reports whether the document has been modified since opening.
// It returns an error (wrapping ErrEditorClosed) if the editor has been closed.
func (editor *DocumentEditor) IsModified() (bool, error) {
	if err := editor.acquireRead(); err != nil {
		return false, err
	}
	defer editor.mu.Unlock()
	return bool(C.document_editor_is_modified(editor.handle)), nil
}

// SourcePath returns the source file path of the document.
func (editor *DocumentEditor) SourcePath() (string, error) {
	defer lockOSThread()()
	if err := editor.acquireRead(); err != nil {
		return "", err
	}
	defer editor.mu.Unlock()

	var errorCode C.int
	cPath := C.document_editor_get_source_path(editor.handle, &errorCode)

	if errorCode != 0 {
		return "", ffiError(errorCode)
	}

	path := C.GoString(cPath)
	C.free_string(cPath)
	return path, nil
}

// Version returns the PDF version as (major, minor). It returns an error
// (wrapping ErrEditorClosed) if the editor has been closed.
func (editor *DocumentEditor) Version() (major, minor uint8, err error) {
	if err := editor.acquireRead(); err != nil {
		return 0, 0, err
	}
	defer editor.mu.Unlock()
	var cmajor, cminor C.uint8_t
	C.document_editor_get_version(editor.handle, &cmajor, &cminor)
	return uint8(cmajor), uint8(cminor), nil
}

// PageCount returns the number of pages in the document
func (editor *DocumentEditor) PageCount() (int, error) {
	defer lockOSThread()()
	if err := editor.acquireRead(); err != nil {
		return 0, err
	}
	defer editor.mu.Unlock()

	var errorCode C.int
	count := C.document_editor_get_page_count(editor.handle, &errorCode)

	if errorCode != 0 {
		return 0, ffiError(errorCode)
	}

	return int(count), nil
}

// Title returns the document title
func (editor *DocumentEditor) Title() (string, error) {
	defer lockOSThread()()
	if err := editor.acquireRead(); err != nil {
		return "", err
	}
	defer editor.mu.Unlock()

	var errorCode C.int
	cTitle := C.document_editor_get_title(editor.handle, &errorCode)

	if errorCode != 0 {
		return "", ffiError(errorCode)
	}

	if cTitle == nil {
		return "", nil
	}

	title := C.GoString(cTitle)
	C.free_string(cTitle)
	return title, nil
}

// SetTitle sets the document title
func (editor *DocumentEditor) SetTitle(title string) error {
	defer lockOSThread()()
	if err := checkNoNUL(title); err != nil {
		return err
	}
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()

	cTitle := C.CString(title)
	defer C.free(unsafe.Pointer(cTitle))

	var errorCode C.int
	C.document_editor_set_title(editor.handle, cTitle, &errorCode)

	if errorCode != 0 {
		return ffiError(errorCode)
	}

	return nil
}

// Author returns the document author
func (editor *DocumentEditor) Author() (string, error) {
	defer lockOSThread()()
	if err := editor.acquireRead(); err != nil {
		return "", err
	}
	defer editor.mu.Unlock()

	var errorCode C.int
	cAuthor := C.document_editor_get_author(editor.handle, &errorCode)

	if errorCode != 0 {
		return "", ffiError(errorCode)
	}

	if cAuthor == nil {
		return "", nil
	}

	author := C.GoString(cAuthor)
	C.free_string(cAuthor)
	return author, nil
}

// SetAuthor sets the document author
func (editor *DocumentEditor) SetAuthor(author string) error {
	defer lockOSThread()()
	if err := checkNoNUL(author); err != nil {
		return err
	}
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()

	cAuthor := C.CString(author)
	defer C.free(unsafe.Pointer(cAuthor))

	var errorCode C.int
	C.document_editor_set_author(editor.handle, cAuthor, &errorCode)

	if errorCode != 0 {
		return ffiError(errorCode)
	}

	return nil
}

// Subject returns the document subject
func (editor *DocumentEditor) Subject() (string, error) {
	defer lockOSThread()()
	if err := editor.acquireRead(); err != nil {
		return "", err
	}
	defer editor.mu.Unlock()

	var errorCode C.int
	cSubject := C.document_editor_get_subject(editor.handle, &errorCode)

	if errorCode != 0 {
		return "", ffiError(errorCode)
	}

	if cSubject == nil {
		return "", nil
	}

	subject := C.GoString(cSubject)
	C.free_string(cSubject)
	return subject, nil
}

// SetSubject sets the document subject
func (editor *DocumentEditor) SetSubject(subject string) error {
	defer lockOSThread()()
	if err := checkNoNUL(subject); err != nil {
		return err
	}
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()

	cSubject := C.CString(subject)
	defer C.free(unsafe.Pointer(cSubject))

	var errorCode C.int
	C.document_editor_set_subject(editor.handle, cSubject, &errorCode)

	if errorCode != 0 {
		return ffiError(errorCode)
	}

	return nil
}

// Producer returns the document producer
func (editor *DocumentEditor) Producer() (string, error) {
	defer lockOSThread()()
	if err := editor.acquireRead(); err != nil {
		return "", err
	}
	defer editor.mu.Unlock()

	var errorCode C.int
	cProducer := C.document_editor_get_producer(editor.handle, &errorCode)

	if errorCode != 0 {
		return "", ffiError(errorCode)
	}

	if cProducer == nil {
		return "", nil
	}

	producer := C.GoString(cProducer)
	C.free_string(cProducer)
	return producer, nil
}

// SetProducer sets the document producer
func (editor *DocumentEditor) SetProducer(producer string) error {
	defer lockOSThread()()
	if err := checkNoNUL(producer); err != nil {
		return err
	}
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()

	cProducer := C.CString(producer)
	defer C.free(unsafe.Pointer(cProducer))

	var errorCode C.int
	C.document_editor_set_producer(editor.handle, cProducer, &errorCode)

	if errorCode != 0 {
		return ffiError(errorCode)
	}

	return nil
}

// CreationDate returns the document creation date
func (editor *DocumentEditor) CreationDate() (string, error) {
	defer lockOSThread()()
	if err := editor.acquireRead(); err != nil {
		return "", err
	}
	defer editor.mu.Unlock()

	var errorCode C.int
	cDate := C.document_editor_get_creation_date(editor.handle, &errorCode)

	if errorCode != 0 {
		return "", ffiError(errorCode)
	}

	if cDate == nil {
		return "", nil
	}

	date := C.GoString(cDate)
	C.free_string(cDate)
	return date, nil
}

// SetCreationDate sets the document creation date
func (editor *DocumentEditor) SetCreationDate(dateStr string) error {
	defer lockOSThread()()
	if err := checkNoNUL(dateStr); err != nil {
		return err
	}
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()

	cDate := C.CString(dateStr)
	defer C.free(unsafe.Pointer(cDate))

	var errorCode C.int
	C.document_editor_set_creation_date(editor.handle, cDate, &errorCode)

	if errorCode != 0 {
		return ffiError(errorCode)
	}

	return nil
}

// Save saves the edited document to a file
func (editor *DocumentEditor) Save(path string) error {
	defer lockOSThread()()
	if err := checkNoNUL(path); err != nil {
		return err
	}
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()

	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))

	var errorCode C.int
	C.document_editor_save(editor.handle, cPath, &errorCode)

	if errorCode != 0 {
		return ffiError(errorCode)
	}

	return nil
}

// PdfCreator represents a PDF document being created or built
type PdfCreator struct {
	// Calls hold mu shared while they use the handle; Close holds it
	// exclusively, so a close never frees a handle a call is still using.
	mu     sync.RWMutex
	handle unsafe.Pointer
	closed bool
}

// newPdfCreator wraps a handle the library returned; one that is never closed is
// freed when collected.
func newPdfCreator(h unsafe.Pointer) *PdfCreator {
	x := &PdfCreator{handle: h}
	runtime.SetFinalizer(x, (*PdfCreator).Close)
	return x
}

// FromMarkdown creates a new PDF from markdown content
//
// The returned PdfCreator must be closed with Close() when done.
//
// Example:
//
//	pdf, err := FromMarkdown("# Hello World\n\nThis is a PDF from markdown.")
//	if err != nil {
//		log.Fatal(err)
//	}
//	defer pdf.Close()
//
//	err = pdf.Save("output.pdf")
func FromMarkdown(markdown string) (*PdfCreator, error) {
	defer lockOSThread()()
	if err := checkNoNUL(markdown); err != nil {
		return nil, err
	}
	cMarkdown := C.CString(markdown)
	defer C.free(unsafe.Pointer(cMarkdown))

	var errorCode C.int
	handle := C.pdf_from_markdown(cMarkdown, &errorCode)

	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}

	if handle == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to create PDF from markdown: %w", ErrInternal)
	}

	return newPdfCreator(handle), nil
}

// FromHtml creates a new PDF from HTML content
//
// The returned PdfCreator must be closed with Close() when done.
//
// Example:
//
//	pdf, err := FromHtml("<h1>Hello World</h1><p>This is a PDF from HTML.</p>")
//	if err != nil {
//		log.Fatal(err)
//	}
//	defer pdf.Close()
//
//	err = pdf.Save("output.pdf")
func FromHtml(html string) (*PdfCreator, error) {
	defer lockOSThread()()
	if err := checkNoNUL(html); err != nil {
		return nil, err
	}
	cHtml := C.CString(html)
	defer C.free(unsafe.Pointer(cHtml))

	var errorCode C.int
	handle := C.pdf_from_html(cHtml, &errorCode)

	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}

	if handle == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to create PDF from HTML: %w", ErrInternal)
	}

	return newPdfCreator(handle), nil
}

// FromText creates a new PDF from plain text content
//
// The returned PdfCreator must be closed with Close() when done.
//
// Example:
//
//	pdf, err := FromText("Hello World\n\nThis is a PDF from plain text.")
//	if err != nil {
//		log.Fatal(err)
//	}
//	defer pdf.Close()
//
//	err = pdf.Save("output.pdf")
func FromText(text string) (*PdfCreator, error) {
	defer lockOSThread()()
	if err := checkNoNUL(text); err != nil {
		return nil, err
	}
	cText := C.CString(text)
	defer C.free(unsafe.Pointer(cText))

	var errorCode C.int
	handle := C.pdf_from_text(cText, &errorCode)

	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}

	if handle == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to create PDF from text: %w", ErrInternal)
	}

	return newPdfCreator(handle), nil
}

// Save writes the PDF to a file
//
// Returns an error if the file cannot be written or the PDF is invalid.
func (pdf *PdfCreator) Save(path string) error {
	if err := checkNoNUL(path); err != nil {
		return err
	}
	// The native calls take the Pdf mutably: one call at a time.
	pdf.mu.Lock()
	defer pdf.mu.Unlock()
	defer lockOSThread()()
	if pdf.closed {
		return ErrCreatorClosed
	}

	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))

	var errorCode C.int
	C.pdf_save(pdf.handle, cPath, &errorCode)

	if errorCode != 0 {
		return ffiError(errorCode)
	}

	return nil
}

// SaveToBytes returns the PDF as a byte slice
//
// The caller is responsible for managing the returned byte slice.
func (pdf *PdfCreator) SaveToBytes() ([]byte, error) {
	// The native calls take the Pdf mutably: one call at a time.
	pdf.mu.Lock()
	defer pdf.mu.Unlock()
	defer lockOSThread()()
	if pdf.closed {
		return nil, ErrCreatorClosed
	}

	var dataLen C.int
	var errorCode C.int

	ptr := C.pdf_save_to_bytes(pdf.handle, &dataLen, &errorCode)

	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}

	if ptr == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to save PDF to bytes: %w", ErrInternal)
	}

	// Convert C bytes to Go slice
	bytes := C.GoBytes(ptr, dataLen)
	// Make a copy since we'll free the original
	result := make([]byte, len(bytes))
	copy(result, bytes)

	// Free the original buffer
	C.free_bytes(ptr)

	return result, nil
}

// PageCount returns the number of pages in the PDF
func (pdf *PdfCreator) PageCount() (int, error) {
	// The native calls take the Pdf mutably: one call at a time.
	pdf.mu.Lock()
	defer pdf.mu.Unlock()
	defer lockOSThread()()
	if pdf.closed {
		return 0, ErrCreatorClosed
	}

	var errorCode C.int
	count := C.pdf_get_page_count(pdf.handle, &errorCode)

	if errorCode != 0 {
		return 0, ffiError(errorCode)
	}

	return int(count), nil
}

// Close releases the resources associated with the PDF
//
// After calling Close(), the PdfCreator cannot be used.
func (pdf *PdfCreator) Close() {
	pdf.mu.Lock()
	defer pdf.mu.Unlock()
	if pdf.closed {
		return
	}

	if pdf.handle != nil {
		C.pdf_free(pdf.handle)
		pdf.handle = nil
	}

	pdf.closed = true
	runtime.SetFinalizer(pdf, nil)
}

// SearchResult, Font, Annotation, Element structs live in types.go so
// both the cgo and purego backends share them.

// SearchPage searches for text on a specific page and returns all matches.
// All marshaling logic lives on the Rust side in `pdf_oxide_search_results_to_json`;
// the Go layer makes exactly one FFI call per search.
func (doc *PdfDocument) SearchPage(pageIndex int, searchTerm string, caseSensitive bool) ([]SearchResult, error) {
	defer lockOSThread()()
	if err := checkNoNUL(searchTerm); err != nil {
		return nil, err
	}
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()

	cSearchTerm := C.CString(searchTerm)
	defer C.free(unsafe.Pointer(cSearchTerm))

	var errorCode C.int
	handle := C.pdf_document_search_page(doc.handle, C.int32_t(pageIndex), cSearchTerm, C.bool(caseSensitive), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, ErrInternal
	}
	defer C.pdf_oxide_search_result_free(handle)

	return decodeSearchResults(handle)
}

// SearchAll searches for text across the entire document and returns all matches.
func (doc *PdfDocument) SearchAll(searchTerm string, caseSensitive bool) ([]SearchResult, error) {
	defer lockOSThread()()
	if err := checkNoNUL(searchTerm); err != nil {
		return nil, err
	}
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()

	cSearchTerm := C.CString(searchTerm)
	defer C.free(unsafe.Pointer(cSearchTerm))

	var errorCode C.int
	handle := C.pdf_document_search_all(doc.handle, cSearchTerm, C.bool(caseSensitive), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, ErrInternal
	}
	defer C.pdf_oxide_search_result_free(handle)

	return decodeSearchResults(handle)
}

// PrepareSearch builds the search index for every page up front, instead
// of the lazy per-page build SearchPage/SearchAll otherwise do on first use.
func (doc *PdfDocument) PrepareSearch() error {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return err
	}
	defer doc.mu.RUnlock()

	var errorCode C.int
	C.pdf_document_prepare_search(doc.handle, &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// ClearSearchIndex drops the cached search index, if any, freeing its
// memory. SearchPage/SearchAll rebuild it lazily on next use.
func (doc *PdfDocument) ClearSearchIndex() error {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return err
	}
	defer doc.mu.RUnlock()

	var errorCode C.int
	C.pdf_document_clear_search_index(doc.handle, &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

func decodeSearchResults(handle unsafe.Pointer) ([]SearchResult, error) {
	defer lockOSThread()()
	var errorCode C.int
	cJSON := C.pdf_oxide_search_results_to_json(handle, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if cJSON == nil {
		return []SearchResult{}, nil
	}
	defer C.free_string(cJSON)

	var results []SearchResult
	if err := json.Unmarshal([]byte(C.GoString(cJSON)), &results); err != nil {
		return nil, fmt.Errorf("pdf_oxide: failed to decode search results: %w", err)
	}
	return results, nil
}

// decodeSearchResultsViaAccessors reads a search-results handle field-by-field
// through the per-result accessor FFI (count/text/page/bbox) instead of the
// bulk JSON path. Equivalent output; primarily exercises the scalar accessors.
func decodeSearchResultsViaAccessors(handle unsafe.Pointer) ([]SearchResult, error) {
	defer lockOSThread()()
	count := int(C.pdf_oxide_search_result_count(handle))
	if count <= 0 {
		return []SearchResult{}, nil
	}
	out := make([]SearchResult, 0, count)
	for i := 0; i < count; i++ {
		var errorCode C.int
		cText := C.pdf_oxide_search_result_get_text(handle, C.int32_t(i), &errorCode)
		if errorCode != 0 {
			return nil, ffiError(errorCode)
		}
		text := ""
		if cText != nil {
			text = C.GoString(cText)
			C.free_string(cText)
		}
		page := int(C.pdf_oxide_search_result_get_page(handle, C.int32_t(i), &errorCode))
		if errorCode != 0 {
			return nil, ffiError(errorCode)
		}
		var x, y, w, h C.float
		C.pdf_oxide_search_result_get_bbox(handle, C.int32_t(i), &x, &y, &w, &h, &errorCode)
		if errorCode != 0 {
			return nil, ffiError(errorCode)
		}
		n := int(C.pdf_oxide_search_result_get_span_box_count(handle, C.int32_t(i), &errorCode))
		if errorCode != 0 {
			return nil, ffiError(errorCode)
		}
		boxes := make([]SearchBox, 0, n)
		for b := 0; b < n; b++ {
			var bx, by, bw, bh C.float
			C.pdf_oxide_search_result_get_span_box(handle, C.int32_t(i), C.int32_t(b), &bx, &by, &bw, &bh, &errorCode)
			if errorCode != 0 {
				return nil, ffiError(errorCode)
			}
			boxes = append(boxes, SearchBox{X: float32(bx), Y: float32(by), Width: float32(bw), Height: float32(bh)})
		}
		measured := bool(C.pdf_oxide_search_result_get_bbox_from_glyphs(handle, C.int32_t(i), &errorCode))
		if errorCode != 0 {
			return nil, ffiError(errorCode)
		}
		out = append(out, SearchResult{
			Text:           text,
			Page:           page,
			X:              float32(x),
			Y:              float32(y),
			Width:          float32(w),
			Height:         float32(h),
			SpanBoxes:      boxes,
			BboxFromGlyphs: measured,
		})
	}
	return out, nil
}

// SearchAllVerbose searches the whole document and returns matches decoded via
// the scalar per-result accessors (count/text/page/bbox) rather than the bulk
// JSON path. Output matches SearchAll.
//
// Deprecated: it returns exactly what SearchAll returns; use SearchAll.
// Removed in 0.4.0.
func (doc *PdfDocument) SearchAllVerbose(searchTerm string, caseSensitive bool) ([]SearchResult, error) {
	return doc.searchAllViaAccessors(searchTerm, caseSensitive)
}

// searchAllViaAccessors is SearchAll decoded through the per-result accessors
// instead of the bulk JSON path; tests compare the two.
func (doc *PdfDocument) searchAllViaAccessors(searchTerm string, caseSensitive bool) ([]SearchResult, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()

	cSearchTerm := C.CString(searchTerm)
	defer C.free(unsafe.Pointer(cSearchTerm))

	var errorCode C.int
	handle := C.pdf_document_search_all(doc.handle, cSearchTerm, C.bool(caseSensitive), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, ErrInternal
	}
	defer C.pdf_oxide_search_result_free(handle)

	return decodeSearchResultsViaAccessors(handle)
}

// Fonts returns all fonts used or embedded in the given page. Marshaling is
// done entirely on the Rust side via `pdf_oxide_fonts_to_json`; the Go layer
// makes exactly one FFI call per page.
func (doc *PdfDocument) Fonts(pageIndex int) ([]Font, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()

	var errorCode C.int
	handle := C.pdf_document_get_embedded_fonts(doc.handle, C.int32_t(pageIndex), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to get fonts: %w", ErrInternal)
	}
	defer C.pdf_oxide_font_list_free(handle)

	var jsonErr C.int
	cJSON := C.pdf_oxide_fonts_to_json(handle, &jsonErr)
	if jsonErr != 0 {
		return nil, ffiError(jsonErr)
	}
	if cJSON == nil {
		return []Font{}, nil
	}
	defer C.free_string(cJSON)

	var fonts []Font
	if err := json.Unmarshal([]byte(C.GoString(cJSON)), &fonts); err != nil {
		return nil, fmt.Errorf("pdf_oxide: failed to decode fonts: %w", err)
	}
	return fonts, nil
}

// Image represents an image embedded in a PDF page.
type Image struct {
	Width            int
	Height           int
	Format           string
	Colorspace       string
	BitsPerComponent int
	Data             []byte
	// BBox is where the image is drawn on the page, in PDF user space;
	// nil when the image has no placement.
	BBox *Rect
	// Rotation is the image's rotation on the page in degrees, taken from
	// its placement matrix; 0 for an image drawn upright.
	Rotation int
	// Matrix is the transformation matrix [a b c d e f] in force when the
	// image was painted.
	Matrix [6]float32
}

// Images returns all images embedded in the given page.
func (doc *PdfDocument) Images(pageIndex int) ([]Image, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()

	var errorCode C.int
	handle := C.pdf_document_get_embedded_images(doc.handle, C.int32_t(pageIndex), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to get images: %w", ErrInternal)
	}
	defer C.pdf_oxide_image_list_free(handle)

	count := int(C.pdf_oxide_image_count(handle))
	images := make([]Image, 0, count)
	for i := 0; i < count; i++ {
		img, err := readImageAt(handle, C.int32_t(i))
		if err != nil {
			return nil, err
		}
		images = append(images, img)
	}
	return images, nil
}

// ImageHandle is what PageImageHandles reads of one image without
// decoding it: the size, colour space and depth its dictionary declares, and
// where the page paints it.
type ImageHandle struct {
	Width            int
	Height           int
	Colorspace       string
	BitsPerComponent int
	// BBox is where the image is drawn on the page, in PDF user space.
	BBox Rect
	// Rotation is the image's rotation on the page in degrees, taken from
	// its matrix; 0 for an image drawn upright.
	Rotation int
	// Matrix is the transformation matrix [a b c d e f] the image is
	// painted under, composed through any form XObjects around it.
	Matrix [6]float32
	// IsInline is true for an inline image (BI ... EI).
	IsInline bool
}

// PageImageHandles lists the images the given page paints, in paint order,
// without decoding any of them: measuring how much of a page images cover
// costs no image's pixels. The fields carry the values Images gives for the
// same image, except that an Indexed image reports the colour space
// "Indexed" and that images Images leaves out as too small are listed.
func (doc *PdfDocument) PageImageHandles(pageIndex int) ([]ImageHandle, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()

	var errorCode C.int
	handle := C.pdf_document_get_image_handles(doc.handle, C.int32_t(pageIndex), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to list images: %w", ErrInternal)
	}
	defer C.pdf_oxide_image_handle_list_free(handle)

	count := int(C.pdf_oxide_image_handle_count(handle))
	out := make([]ImageHandle, 0, count)
	for i := 0; i < count; i++ {
		idx := C.int32_t(i)
		var p ImageHandle
		var e C.int
		p.Width = int(C.pdf_oxide_image_handle_get_width(handle, idx, &e))
		if e != 0 {
			return nil, ffiError(e)
		}
		p.Height = int(C.pdf_oxide_image_handle_get_height(handle, idx, &e))
		if e != 0 {
			return nil, ffiError(e)
		}
		cs := C.pdf_oxide_image_handle_get_colorspace(handle, idx, &e)
		if e != 0 {
			return nil, ffiError(e)
		}
		p.Colorspace = C.GoString(cs)
		C.free_string(cs)
		p.BitsPerComponent = int(C.pdf_oxide_image_handle_get_bits_per_component(handle, idx, &e))
		if e != 0 {
			return nil, ffiError(e)
		}
		var bx, by, bw, bh C.float
		C.pdf_oxide_image_handle_get_bbox(handle, idx, &bx, &by, &bw, &bh, &e)
		if e != 0 {
			return nil, ffiError(e)
		}
		p.BBox = Rect{X: float32(bx), Y: float32(by), Width: float32(bw), Height: float32(bh)}
		p.Rotation = int(C.pdf_oxide_image_handle_get_rotation(handle, idx, &e))
		if e != 0 {
			return nil, ffiError(e)
		}
		var m [6]C.float
		C.pdf_oxide_image_handle_get_matrix(handle, idx, &m[0], &e)
		if e != 0 {
			return nil, ffiError(e)
		}
		for j, v := range m {
			p.Matrix[j] = float32(v)
		}
		p.IsInline = bool(C.pdf_oxide_image_handle_is_inline(handle, idx, &e))
		if e != 0 {
			return nil, ffiError(e)
		}
		out = append(out, p)
	}
	return out, nil
}

func readImageAt(handle unsafe.Pointer, index C.int32_t) (Image, error) {
	defer lockOSThread()()
	var wErr C.int
	width := int(C.pdf_oxide_image_get_width(handle, index, &wErr))
	if wErr != 0 {
		return Image{}, ffiError(wErr)
	}

	var hErr C.int
	height := int(C.pdf_oxide_image_get_height(handle, index, &hErr))
	if hErr != 0 {
		return Image{}, ffiError(hErr)
	}

	var fErr C.int
	cFormat := C.pdf_oxide_image_get_format(handle, index, &fErr)
	if fErr != 0 {
		return Image{}, ffiError(fErr)
	}
	defer C.free_string(cFormat)

	var csErr C.int
	cColorspace := C.pdf_oxide_image_get_colorspace(handle, index, &csErr)
	if csErr != 0 {
		return Image{}, ffiError(csErr)
	}
	defer C.free_string(cColorspace)

	var bpcErr C.int
	bits := int(C.pdf_oxide_image_get_bits_per_component(handle, index, &bpcErr))
	if bpcErr != 0 {
		return Image{}, ffiError(bpcErr)
	}

	// The bytes are borrowed from the list and copied once, into Go memory.
	var dataLen C.size_t
	var dataErr C.int
	dataPtr := C.pdf_oxide_image_get_data_borrowed(handle, index, &dataLen, &dataErr)
	if dataErr != 0 {
		return Image{}, ffiError(dataErr)
	}
	if uint64(dataLen) > math.MaxInt32 {
		// The copying getter, whose length is an int32, refused such an
		// image too.
		return Image{}, ffiError(1)
	}
	imageCopy := make([]byte, int(dataLen))
	if dataPtr != nil {
		copy(imageCopy, unsafe.Slice((*byte)(unsafe.Pointer(dataPtr)), int(dataLen)))
	}

	var bbox *Rect
	var bx, by, bw, bh C.float
	var bboxErr C.int
	hasBBox := bool(C.pdf_oxide_image_get_bbox(handle, index, &bx, &by, &bw, &bh, &bboxErr))
	if bboxErr != 0 {
		return Image{}, ffiError(bboxErr)
	}
	if hasBBox {
		bbox = &Rect{X: float32(bx), Y: float32(by), Width: float32(bw), Height: float32(bh)}
	}

	var rotErr C.int
	rotation := int(C.pdf_oxide_image_get_rotation(handle, index, &rotErr))
	if rotErr != 0 {
		return Image{}, ffiError(rotErr)
	}

	var cMatrix [6]C.float
	var matErr C.int
	C.pdf_oxide_image_get_matrix(handle, index, &cMatrix[0], &matErr)
	if matErr != 0 {
		return Image{}, ffiError(matErr)
	}
	var matrix [6]float32
	for i, v := range cMatrix {
		matrix[i] = float32(v)
	}

	return Image{
		Width:            width,
		Height:           height,
		Format:           C.GoString(cFormat),
		Colorspace:       C.GoString(cColorspace),
		BitsPerComponent: bits,
		Data:             imageCopy,
		BBox:             bbox,
		Rotation:         rotation,
		Matrix:           matrix,
	}, nil
}

// Annotations returns all annotations on the given page with full details.
// Marshaling is done entirely on the Rust side via `pdf_oxide_annotations_to_json`.
func (doc *PdfDocument) Annotations(pageIndex int) ([]Annotation, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()

	var errorCode C.int
	handle := C.pdf_document_get_page_annotations(doc.handle, C.int32_t(pageIndex), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to get annotations: %w", ErrInternal)
	}
	defer C.pdf_oxide_annotation_list_free(handle)

	var jsonErr C.int
	cJSON := C.pdf_oxide_annotations_to_json(handle, &jsonErr)
	if jsonErr != 0 {
		return nil, ffiError(jsonErr)
	}
	if cJSON == nil {
		return []Annotation{}, nil
	}
	defer C.free_string(cJSON)

	var anns []Annotation
	if err := json.Unmarshal([]byte(C.GoString(cJSON)), &anns); err != nil {
		return nil, fmt.Errorf("pdf_oxide: failed to decode annotations: %w", err)
	}
	return anns, nil
}

// Rect represents a rectangular region.
type Rect struct {
	X      float32
	Y      float32
	Width  float32
	Height float32
}

// PageInfo contains information about a PDF page.
type PageInfo struct {
	Width    float32
	Height   float32
	Rotation int
	MediaBox Rect
	CropBox  Rect
	ArtBox   Rect
	BleedBox Rect
	TrimBox  Rect
}

// PageInfo retrieves dimensions and boxes for a specific page.
func (doc *PdfDocument) PageInfo(pageIndex int) (*PageInfo, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()

	var errorCode C.int

	width := float32(C.pdf_page_get_width(doc.handle, C.int32_t(pageIndex), &errorCode))
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	height := float32(C.pdf_page_get_height(doc.handle, C.int32_t(pageIndex), &errorCode))
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	rotation := int(C.pdf_page_get_rotation(doc.handle, C.int32_t(pageIndex), &errorCode))
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}

	var mbX, mbY, mbW, mbH C.float
	C.pdf_page_get_media_box(doc.handle, C.int32_t(pageIndex), &mbX, &mbY, &mbW, &mbH, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}

	var cbX, cbY, cbW, cbH C.float
	C.pdf_page_get_crop_box(doc.handle, C.int32_t(pageIndex), &cbX, &cbY, &cbW, &cbH, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}

	var abX, abY, abW, abH C.float
	C.pdf_page_get_art_box(doc.handle, C.int32_t(pageIndex), &abX, &abY, &abW, &abH, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}

	var blbX, blbY, blbW, blbH C.float
	C.pdf_page_get_bleed_box(doc.handle, C.int32_t(pageIndex), &blbX, &blbY, &blbW, &blbH, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}

	var tbX, tbY, tbW, tbH C.float
	C.pdf_page_get_trim_box(doc.handle, C.int32_t(pageIndex), &tbX, &tbY, &tbW, &tbH, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}

	return &PageInfo{
		Width:    width,
		Height:   height,
		Rotation: rotation,
		MediaBox: Rect{X: float32(mbX), Y: float32(mbY), Width: float32(mbW), Height: float32(mbH)},
		CropBox:  Rect{X: float32(cbX), Y: float32(cbY), Width: float32(cbW), Height: float32(cbH)},
		ArtBox:   Rect{X: float32(abX), Y: float32(abY), Width: float32(abW), Height: float32(abH)},
		BleedBox: Rect{X: float32(blbX), Y: float32(blbY), Width: float32(blbW), Height: float32(blbH)},
		TrimBox:  Rect{X: float32(tbX), Y: float32(tbY), Width: float32(tbW), Height: float32(tbH)},
	}, nil
}

// PageElements returns all text-span elements on the given page. Marshaling
// is done entirely on the Rust side via `pdf_oxide_elements_to_json`.
func (doc *PdfDocument) PageElements(pageIndex int) ([]Element, error) {
	return doc.PageElementsWithReadingOrder(pageIndex, ReadingOrderTopToBottom)
}

// PageElementsWithReadingOrder returns a page's text-span elements in the
// given order; ReadingOrderContentStream gives one span per text run,
// unmerged, in drawing order (each Element's Sequence).
func (doc *PdfDocument) PageElementsWithReadingOrder(pageIndex int, order ReadingOrder) ([]Element, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()

	var errorCode C.int
	handle := C.pdf_page_get_elements_with_reading_order(doc.handle, C.int32_t(pageIndex), C.int32_t(order), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to get elements: %w", ErrInternal)
	}
	defer C.pdf_oxide_elements_free(handle)

	var jsonErr C.int
	cJSON := C.pdf_oxide_elements_to_json(handle, &jsonErr)
	if jsonErr != 0 {
		return nil, ffiError(jsonErr)
	}
	if cJSON == nil {
		return []Element{}, nil
	}
	defer C.free_string(cJSON)

	var elements []Element
	if err := json.Unmarshal([]byte(C.GoString(cJSON)), &elements); err != nil {
		return nil, fmt.Errorf("pdf_oxide: failed to decode elements: %w", err)
	}
	return elements, nil
}

// Metadata holds document metadata fields that ApplyMetadata can set in one
// call. Empty string fields are treated as "do not change". Use the individual
// SetTitle/SetAuthor/... setters if you need to distinguish empty-but-set from
// not-set semantics.
type Metadata struct {
	Title        string
	Author       string
	Subject      string
	Producer     string
	CreationDate string
}

// ApplyMetadata writes every non-empty field of m to the document. If any
// underlying setter returns an error, ApplyMetadata stops and returns it —
// previously applied fields are not rolled back.
func (editor *DocumentEditor) ApplyMetadata(m Metadata) error {
	if m.Title != "" {
		if err := editor.SetTitle(m.Title); err != nil {
			return err
		}
	}
	if m.Author != "" {
		if err := editor.SetAuthor(m.Author); err != nil {
			return err
		}
	}
	if m.Subject != "" {
		if err := editor.SetSubject(m.Subject); err != nil {
			return err
		}
	}
	if m.Producer != "" {
		if err := editor.SetProducer(m.Producer); err != nil {
			return err
		}
	}
	if m.CreationDate != "" {
		if err := editor.SetCreationDate(m.CreationDate); err != nil {
			return err
		}
	}
	return nil
}

// ================================================================
// New v0.3.24 methods
// ================================================================

// OpenFromBytes opens a PDF document from a byte slice
func OpenFromBytes(data []byte) (*PdfDocument, error) {
	defer lockOSThread()()
	if len(data) == 0 {
		return nil, ErrEmptyContent
	}
	var errorCode C.int
	handle := C.pdf_document_open_from_bytes((*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(len(data)), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, ErrInternal
	}
	return newPdfDocument(handle), nil
}

// OpenWithPassword opens a PDF document with a password. It returns
// ErrInvalidPassword, and no document, for a password that does not open it.
func OpenWithPassword(path, password string) (*PdfDocument, error) {
	defer lockOSThread()()
	if err := checkNoNUL(path, password); err != nil {
		return nil, err
	}
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	cPwd := C.CString(password)
	defer C.free(unsafe.Pointer(cPwd))
	var errorCode C.int
	handle := C.pdf_document_open_with_password(cPath, cPwd, &errorCode)
	if errorCode == 1 {
		// The library refuses a password that opens the document with
		// neither its user nor its owner password with code 1.
		return nil, fmt.Errorf("%w: %w", ErrInvalidPassword, ffiError(errorCode))
	}
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, ErrInternal
	}
	doc := newPdfDocument(handle)
	accepted, err := doc.Authenticate(password)
	if err != nil {
		return nil, errors.Join(err, doc.Close())
	}
	if !accepted {
		return nil, errors.Join(ErrInvalidPassword, doc.Close())
	}
	return doc, nil
}

// IsEncrypted checks if the document is encrypted
func (doc *PdfDocument) IsEncrypted() bool {
	if err := doc.acquireRead(); err != nil {
		return false
	}
	defer doc.mu.RUnlock()
	return bool(C.pdf_document_is_encrypted(doc.handle))
}

// Authenticate authenticates with a password
func (doc *PdfDocument) Authenticate(password string) (bool, error) {
	defer lockOSThread()()
	if err := checkNoNUL(password); err != nil {
		return false, err
	}
	if err := doc.acquireRead(); err != nil {
		return false, err
	}
	defer doc.mu.RUnlock()
	cPwd := C.CString(password)
	defer C.free(unsafe.Pointer(cPwd))
	var errorCode C.int
	ok := C.pdf_document_authenticate(doc.handle, cPwd, &errorCode)
	if errorCode != 0 {
		return false, ffiError(errorCode)
	}
	return bool(ok), nil
}

// ExtractAllText extracts text from all pages
func (doc *PdfDocument) ExtractAllText() (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	cText := C.pdf_document_extract_all_text(doc.handle, &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	text := C.GoString(cText)
	C.free_string(cText)
	return text, nil
}

// ToHtmlAll converts all pages to HTML
func (doc *PdfDocument) ToHtmlAll() (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	cText := C.pdf_document_to_html_all(doc.handle, &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	text := C.GoString(cText)
	C.free_string(cText)
	return text, nil
}

// ToPlainTextAll converts all pages to plain text
func (doc *PdfDocument) ToPlainTextAll() (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	cText := C.pdf_document_to_plain_text_all(doc.handle, &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	text := C.GoString(cText)
	C.free_string(cText)
	return text, nil
}

// Word represents a word with position info
type Word struct {
	Text                string
	X, Y, Width, Height float32
	FontName            string
	FontSize            float32
	IsBold              bool
	// Sequence is the word's content-stream emission order (the order its
	// originating span was drawn during the Tj/TJ walk). Adjacent values mean
	// the words were drawn consecutively, independent of reading order.
	Sequence int64
	// RotationDegrees is the rotation of the word's glyph run in degrees,
	// snapped to a quadrant (0 / 90 / 180 / -90). 90 means the text reads
	// bottom-to-top on an unrotated page — a landscape table typeset on a
	// portrait page — so callers can transform coordinates into the reading
	// frame.
	RotationDegrees float32
}

// borrowedString copies a string borrowed from a native list into Go memory;
// "" for an absent one.
func borrowedString(s C.PdfOxideStr) string {
	if s.ptr == nil || s.len == 0 {
		return ""
	}
	return C.GoStringN(s.ptr, C.int(s.len))
}

// wordRecords reads every word of a native word list in one call.
func wordRecords(handle unsafe.Pointer) ([]Word, error) {
	if handle == nil {
		return []Word{}, nil
	}
	var count C.int32_t
	var errorCode C.int
	p := C.pdf_oxide_word_list_records(handle, &count, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	words := make([]Word, 0, int(count))
	if count == 0 {
		return words, nil
	}
	for _, r := range unsafe.Slice(p, int(count)) {
		words = append(words, Word{
			Text: borrowedString(r.text), X: float32(r.x), Y: float32(r.y),
			Width: float32(r.width), Height: float32(r.height),
			FontName:        borrowedString(r.font_name),
			FontSize:        float32(r.font_size),
			IsBold:          r.is_bold != 0,
			Sequence:        int64(r.sequence),
			RotationDegrees: float32(r.rotation_degrees),
		})
	}
	return words, nil
}

// lineRecords reads every line of a native text-line list in one call.
func lineRecords(handle unsafe.Pointer) ([]TextLine, error) {
	if handle == nil {
		return []TextLine{}, nil
	}
	var count C.int32_t
	var errorCode C.int
	p := C.pdf_oxide_line_list_records(handle, &count, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	lines := make([]TextLine, 0, int(count))
	if count == 0 {
		return lines, nil
	}
	for _, r := range unsafe.Slice(p, int(count)) {
		lines = append(lines, TextLine{
			Text: borrowedString(r.text), X: float32(r.x), Y: float32(r.y),
			Width: float32(r.width), Height: float32(r.height),
			WordCount: int(r.word_count),
		})
	}
	return lines, nil
}

// tableRecords reads every table of a native table list, cells included, in
// one call. A cell past the end of its row reads as "".
func tableRecords(handle unsafe.Pointer) ([]Table, error) {
	if handle == nil {
		return []Table{}, nil
	}
	var count C.int32_t
	var errorCode C.int
	p := C.pdf_oxide_table_list_records(handle, &count, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	tables := make([]Table, 0, int(count))
	if count == 0 {
		return tables, nil
	}
	for _, r := range unsafe.Slice(p, int(count)) {
		rows, cols := int(r.row_count), int(r.col_count)
		var all []C.PdfOxideStr
		if r.cells != nil && rows > 0 && cols > 0 {
			all = unsafe.Slice(r.cells, rows*cols)
		}
		cells := make([][]string, rows)
		for row := 0; row < rows; row++ {
			cells[row] = make([]string, cols)
			if all == nil {
				continue
			}
			for col := 0; col < cols; col++ {
				cells[row][col] = borrowedString(all[row*cols+col])
			}
		}
		tables = append(tables, Table{RowCount: rows, ColCount: cols, HasHeader: r.has_header != 0, cells: cells})
	}
	return tables, nil
}

// ExtractWords extracts words with bounding boxes from a page
func (doc *PdfDocument) ExtractWords(pageIndex int) ([]Word, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	handle := C.pdf_document_extract_words(doc.handle, C.int32_t(pageIndex), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	defer C.pdf_oxide_word_list_free(handle)
	return wordRecords(unsafe.Pointer(handle))
}

// TextLine represents a line of text
type TextLine struct {
	Text                string
	X, Y, Width, Height float32
	WordCount           int
}

// ExtractTextLines extracts text lines from a page
func (doc *PdfDocument) ExtractTextLines(pageIndex int) ([]TextLine, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	handle := C.pdf_document_extract_text_lines(doc.handle, C.int32_t(pageIndex), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	defer C.pdf_oxide_line_list_free(handle)
	return lineRecords(unsafe.Pointer(handle))
}

// Table represents an extracted table
type Table struct {
	RowCount  int
	ColCount  int
	HasHeader bool
	cells     [][]string
}

// ExtractTables extracts tables from a page. The cell texts are read before the
// call returns and the native table list is freed, so a Table holds no native
// memory.
func (doc *PdfDocument) ExtractTables(pageIndex int) ([]Table, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	handle := C.pdf_document_extract_tables(doc.handle, C.int32_t(pageIndex), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, nil
	}
	defer C.pdf_oxide_table_list_free(handle)
	return tableRecords(unsafe.Pointer(handle))
}

// CellText returns the text of a cell at (row, col), or "" outside the table.
func (t *Table) CellText(row, col int) string {
	if row < 0 || row >= len(t.cells) || col < 0 || col >= len(t.cells[row]) {
		return ""
	}
	return t.cells[row][col]
}

// ExtractTextInRect extracts text from a rectangular region
func (doc *PdfDocument) ExtractTextInRect(pageIndex int, x, y, w, h float32) (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	cText := C.pdf_document_extract_text_in_rect(doc.handle, C.int32_t(pageIndex), C.float(x), C.float(y), C.float(w), C.float(h), &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	text := C.GoString(cText)
	C.free_string(cText)
	return text, nil
}

// FormField represents a form field
type FormField struct {
	Name     string
	Type     string
	Value    string
	ReadOnly bool
	Required bool
}

// FormFields returns all form fields in the document.
func (doc *PdfDocument) FormFields() ([]FormField, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	handle := C.pdf_document_get_form_fields(doc.handle, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	defer C.pdf_oxide_form_field_list_free(handle)
	count := int(C.pdf_oxide_form_field_count(handle))
	fields := make([]FormField, 0, count)
	for i := 0; i < count; i++ {
		cName := C.pdf_oxide_form_field_get_name(handle, C.int32_t(i), &errorCode)
		name := C.GoString(cName)
		C.free_string(cName)
		cType := C.pdf_oxide_form_field_get_type(handle, C.int32_t(i), &errorCode)
		ftype := C.GoString(cType)
		C.free_string(cType)
		cVal := C.pdf_oxide_form_field_get_value(handle, C.int32_t(i), &errorCode)
		val := ""
		if cVal != nil {
			val = C.GoString(cVal)
			C.free_string(cVal)
		}
		fields = append(fields, FormField{
			Name: name, Type: ftype, Value: val,
			ReadOnly: bool(C.pdf_oxide_form_field_is_readonly(handle, C.int32_t(i), &errorCode)),
			Required: bool(C.pdf_oxide_form_field_is_required(handle, C.int32_t(i), &errorCode)),
		})
	}
	return fields, nil
}

// HasXfa checks if the document has XFA forms
func (doc *PdfDocument) HasXfa() bool {
	if err := doc.acquireRead(); err != nil {
		return false
	}
	defer doc.mu.RUnlock()
	return bool(C.pdf_document_has_xfa(doc.handle))
}

// OcrEngine wraps the Rust OcrEngine for text recognition.
// Requires the Rust crate to be built with --features ocr;
// when the feature is off, NewOcrEngine returns ErrUnsupported.
type OcrEngine struct {
	mu     sync.RWMutex // calls hold it shared while they use the handle; Close holds it exclusively
	handle unsafe.Pointer
}

// NewOcrEngine creates an OCR engine from model file paths.
// detModelPath: DBNet++ detection model (.onnx)
// recModelPath: SVTR recognition model (.onnx)
// dictPath:     character dictionary (.txt)
func NewOcrEngine(detModelPath, recModelPath, dictPath string) (*OcrEngine, error) {
	defer lockOSThread()()
	if err := checkNoNUL(detModelPath, recModelPath, dictPath); err != nil {
		return nil, err
	}
	cDet := C.CString(detModelPath)
	cRec := C.CString(recModelPath)
	cDict := C.CString(dictPath)
	defer C.free(unsafe.Pointer(cDet))
	defer C.free(unsafe.Pointer(cRec))
	defer C.free(unsafe.Pointer(cDict))
	var errorCode C.int
	handle := C.pdf_ocr_engine_create(cDet, cRec, cDict, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, ErrInternal
	}
	e := &OcrEngine{handle: handle}
	// One that is never closed is freed when collected.
	runtime.SetFinalizer(e, (*OcrEngine).Close)
	return e, nil
}

// Close frees the OCR engine resources.
func (e *OcrEngine) Close() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.handle != nil {
		C.pdf_ocr_engine_free(e.handle)
		e.handle = nil
	}
}

// NeedsOcr checks whether a page would benefit from OCR
// (e.g. scanned image with no text layer).
func (doc *PdfDocument) NeedsOcr(pageIndex int) (bool, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return false, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	result := bool(C.pdf_ocr_page_needs_ocr(doc.handle, C.int32_t(pageIndex), &errorCode))
	if errorCode != 0 {
		return false, ffiError(errorCode)
	}
	return result, nil
}

// ExtractTextWithOcr runs OCR on a page and returns the recognized text.
// engine may be nil, in which case the Rust side returns an error.
func (doc *PdfDocument) ExtractTextWithOcr(pageIndex int, engine *OcrEngine) (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()
	var enginePtr unsafe.Pointer
	if engine != nil {
		engine.mu.RLock()
		defer engine.mu.RUnlock()
		enginePtr = engine.handle
	}
	var errorCode C.int
	cText := C.pdf_ocr_extract_text(doc.handle, C.int32_t(pageIndex), enginePtr, &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	if cText == nil {
		return "", nil
	}
	text := C.GoString(cText)
	C.free_string(cText)
	return text, nil
}

// RemoveHeaders removes repeated headers. Returns count removed.
func (doc *PdfDocument) RemoveHeaders(threshold float32) (int, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return 0, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	n := C.pdf_document_remove_headers(doc.handle, C.float(threshold), &errorCode)
	if errorCode != 0 {
		return 0, ffiError(errorCode)
	}
	return int(n), nil
}

// RemoveFooters removes repeated footers. Returns count removed.
func (doc *PdfDocument) RemoveFooters(threshold float32) (int, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return 0, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	n := C.pdf_document_remove_footers(doc.handle, C.float(threshold), &errorCode)
	if errorCode != 0 {
		return 0, ffiError(errorCode)
	}
	return int(n), nil
}

// RemoveArtifacts removes headers and footers. Returns count removed.
func (doc *PdfDocument) RemoveArtifacts(threshold float32) (int, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return 0, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	n := C.pdf_document_remove_artifacts(doc.handle, C.float(threshold), &errorCode)
	if errorCode != 0 {
		return 0, ffiError(errorCode)
	}
	return int(n), nil
}

// EraseHeader erases the header region of one page (0-based) in the open
// document, so later extraction of that page leaves it out.
func (doc *PdfDocument) EraseHeader(pageIndex int) error {
	return doc.erasePageRegion(pageIndex, 0)
}

// EraseFooter erases the footer region of one page (0-based).
func (doc *PdfDocument) EraseFooter(pageIndex int) error {
	return doc.erasePageRegion(pageIndex, 1)
}

// EraseArtifacts erases the header and footer regions of one page (0-based).
func (doc *PdfDocument) EraseArtifacts(pageIndex int) error {
	return doc.erasePageRegion(pageIndex, 2)
}

func (doc *PdfDocument) erasePageRegion(pageIndex int, which int) error {
	defer lockOSThread()()
	if err := doc.acquireWrite(); err != nil {
		return err
	}
	defer doc.mu.Unlock()
	var errorCode C.int
	switch which {
	case 0:
		C.pdf_document_erase_header(doc.handle, C.int32_t(pageIndex), &errorCode)
	case 1:
		C.pdf_document_erase_footer(doc.handle, C.int32_t(pageIndex), &errorCode)
	default:
		C.pdf_document_erase_artifacts(doc.handle, C.int32_t(pageIndex), &errorCode)
	}
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// ExportFormData exports form data as FDF (format=0) or XFDF (format=1)
func (doc *PdfDocument) ExportFormData(format int) ([]byte, error) {
	defer lockOSThread()()
	if err := doc.acquireWrite(); err != nil {
		return nil, err
	}
	defer doc.mu.Unlock()
	var errorCode C.int
	var outLen C.size_t
	data := C.pdf_document_export_form_data_to_bytes(doc.handle, C.int32_t(format), &outLen, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if data == nil {
		return []byte{}, nil
	}
	bytes, err := copyNativeBytes(unsafe.Pointer(data), outLen)
	C.free_bytes(unsafe.Pointer(data))
	if err != nil {
		return nil, err
	}
	return bytes, nil
}

// --- DocumentEditor new methods ---

// DeletePage removes a page by index
func (editor *DocumentEditor) DeletePage(pageIndex int) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_delete_page(editor.handle, C.int32_t(pageIndex), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// MovePage moves a page from one index to another
func (editor *DocumentEditor) MovePage(from, to int) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_move_page(editor.handle, C.int32_t(from), C.int32_t(to), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// PageRotation returns the rotation of a page in degrees
func (editor *DocumentEditor) PageRotation(pageIndex int) (int, error) {
	defer lockOSThread()()
	if err := editor.acquireRead(); err != nil {
		return 0, err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	r := C.document_editor_get_page_rotation(editor.handle, C.int32_t(pageIndex), &errorCode)
	if errorCode != 0 {
		return 0, ffiError(errorCode)
	}
	return int(r), nil
}

// SetPageRotation sets page rotation (0, 90, 180, 270)
func (editor *DocumentEditor) SetPageRotation(pageIndex, degrees int) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_set_page_rotation(editor.handle, C.int32_t(pageIndex), C.int32_t(degrees), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// EraseRegion erases a rectangular region on a page
func (editor *DocumentEditor) EraseRegion(pageIndex int, x, y, w, h float32) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_erase_region(editor.handle, C.int32_t(pageIndex), C.float(x), C.float(y), C.float(w), C.float(h), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// FlattenAnnotations flattens annotations on a specific page
func (editor *DocumentEditor) FlattenAnnotations(pageIndex int) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_flatten_annotations(editor.handle, C.int32_t(pageIndex), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// FlattenAllAnnotations flattens all annotations
func (editor *DocumentEditor) FlattenAllAnnotations() error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_flatten_all_annotations(editor.handle, &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// CropMargins crops margins on all pages
func (editor *DocumentEditor) CropMargins(left, right, top, bottom float32) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_crop_margins(editor.handle, C.float(left), C.float(right), C.float(top), C.float(bottom), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// MergeFrom merges pages from another PDF. Returns pages added.
func (editor *DocumentEditor) MergeFrom(sourcePath string) (int, error) {
	defer lockOSThread()()
	if err := checkNoNUL(sourcePath); err != nil {
		return 0, err
	}
	if err := editor.acquireWrite(); err != nil {
		return 0, err
	}
	defer editor.mu.Unlock()
	cPath := C.CString(sourcePath)
	defer C.free(unsafe.Pointer(cPath))
	var errorCode C.int
	n := C.document_editor_merge_from(editor.handle, cPath, &errorCode)
	if errorCode != 0 {
		return 0, ffiError(errorCode)
	}
	return int(n), nil
}

// SaveEncrypted saves the document with AES-256 encryption
func (editor *DocumentEditor) SaveEncrypted(path, userPassword, ownerPassword string) error {
	defer lockOSThread()()
	if err := checkNoNUL(path, userPassword, ownerPassword); err != nil {
		return err
	}
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	cUser := C.CString(userPassword)
	defer C.free(unsafe.Pointer(cUser))
	cOwner := C.CString(ownerPassword)
	defer C.free(unsafe.Pointer(cOwner))
	var errorCode C.int
	C.document_editor_save_encrypted(editor.handle, cPath, cUser, cOwner, &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// OpenEditorFromBytes opens a PDF for editing from an in-memory byte slice.
func OpenEditorFromBytes(data []byte) (*DocumentEditor, error) {
	defer lockOSThread()()
	if len(data) == 0 {
		return nil, fmt.Errorf("pdf_oxide: data must not be empty: %w", ErrInvalidPath)
	}
	var errorCode C.int
	handle := C.document_editor_open_from_bytes((*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(len(data)), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to open editor from bytes: %w", ErrInternal)
	}
	return newDocumentEditor(handle), nil
}

// SaveToBytes saves the edited document to an in-memory byte slice.
func (editor *DocumentEditor) SaveToBytes() ([]byte, error) {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return nil, err
	}
	defer editor.mu.Unlock()
	var outLen C.size_t
	var errorCode C.int
	ptr := C.document_editor_save_to_bytes(editor.handle, &outLen, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if ptr == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to save editor to bytes: %w", ErrInternal)
	}
	result, err := copyNativeBytes(unsafe.Pointer(ptr), outLen)
	C.free_bytes(unsafe.Pointer(ptr))
	if err != nil {
		return nil, err
	}
	return result, nil
}

// SaveToBytesWithOptions saves the edited document to bytes with compression / GC / linearize flags.
func (editor *DocumentEditor) SaveToBytesWithOptions(compress, garbageCollect, linearize bool) ([]byte, error) {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return nil, err
	}
	defer editor.mu.Unlock()
	var outLen C.size_t
	var errorCode C.int
	ptr := C.document_editor_save_to_bytes_with_options(
		editor.handle,
		C.bool(compress),
		C.bool(garbageCollect),
		C.bool(linearize),
		&outLen,
		&errorCode,
	)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if ptr == nil {
		return nil, fmt.Errorf("pdf_oxide: failed to save editor to bytes with options: %w", ErrInternal)
	}
	result, err := copyNativeBytes(unsafe.Pointer(ptr), outLen)
	C.free_bytes(unsafe.Pointer(ptr))
	if err != nil {
		return nil, err
	}
	return result, nil
}

// ExtractPagesToBytes returns a new PDF containing only the specified 0-based page indices.
func (editor *DocumentEditor) ExtractPagesToBytes(pageIndices []int) ([]byte, error) {
	defer lockOSThread()()
	if len(pageIndices) == 0 {
		return nil, fmt.Errorf("pdf_oxide: ExtractPagesToBytes: no pages specified")
	}
	if err := editor.acquireWrite(); err != nil {
		return nil, err
	}
	defer editor.mu.Unlock()
	pages := make([]C.int32_t, len(pageIndices))
	for i, p := range pageIndices {
		pages[i] = C.int32_t(p)
	}
	var outLen C.size_t
	var errorCode C.int
	ptr := C.document_editor_extract_pages_to_bytes(editor.handle, &pages[0], C.size_t(len(pages)), &outLen, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if ptr == nil {
		return nil, fmt.Errorf("pdf_oxide: ExtractPagesToBytes failed: %w", ErrInternal)
	}
	result, err := copyNativeBytes(unsafe.Pointer(ptr), outLen)
	C.free_bytes(unsafe.Pointer(ptr))
	if err != nil {
		return nil, err
	}
	return result, nil
}

// ConvertToPdfA converts the document to PDF/A in-place.
// level: 0=A1b 1=A1a 2=A2b 3=A2a 4=A2u 5=A3b 6=A3a 7=A3u
func (editor *DocumentEditor) ConvertToPdfA(level int) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_convert_to_pdf_a(editor.handle, C.int32_t(level), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// SaveEncryptedToBytes saves the document with AES-256 encryption and returns the bytes.
// ownerPassword defaults to userPassword if empty.
func (editor *DocumentEditor) SaveEncryptedToBytes(userPassword, ownerPassword string) ([]byte, error) {
	defer lockOSThread()()
	if err := checkNoNUL(userPassword, ownerPassword); err != nil {
		return nil, err
	}
	if ownerPassword == "" {
		ownerPassword = userPassword
	}
	if err := editor.acquireWrite(); err != nil {
		return nil, err
	}
	defer editor.mu.Unlock()
	cUser := C.CString(userPassword)
	defer C.free(unsafe.Pointer(cUser))
	cOwner := C.CString(ownerPassword)
	defer C.free(unsafe.Pointer(cOwner))
	var outLen C.size_t
	var errorCode C.int
	ptr := C.document_editor_save_encrypted_to_bytes(editor.handle, cUser, cOwner, &outLen, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if ptr == nil {
		return nil, fmt.Errorf("pdf_oxide: SaveEncryptedToBytes failed: %w", ErrInternal)
	}
	result, err := copyNativeBytes(unsafe.Pointer(ptr), outLen)
	C.free_bytes(unsafe.Pointer(ptr))
	if err != nil {
		return nil, err
	}
	return result, nil
}

// Keywords returns the document keywords metadata.
func (editor *DocumentEditor) Keywords() (string, error) {
	defer lockOSThread()()
	if err := editor.acquireRead(); err != nil {
		return "", err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	cKw := C.document_editor_get_keywords(editor.handle, &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	if cKw == nil {
		return "", nil
	}
	s := C.GoString(cKw)
	C.free_string(cKw)
	return s, nil
}

// SetKeywords sets the document keywords metadata.
func (editor *DocumentEditor) SetKeywords(keywords string) error {
	defer lockOSThread()()
	if err := checkNoNUL(keywords); err != nil {
		return err
	}
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	cKw := C.CString(keywords)
	defer C.free(unsafe.Pointer(cKw))
	var errorCode C.int
	C.document_editor_set_keywords(editor.handle, cKw, &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// MergeFromBytes merges pages from an in-memory PDF byte slice. Returns pages added.
func (editor *DocumentEditor) MergeFromBytes(data []byte) (int, error) {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return 0, err
	}
	defer editor.mu.Unlock()
	if len(data) == 0 {
		return 0, fmt.Errorf("pdf_oxide: data must not be empty: %w", ErrInvalidPath)
	}
	var errorCode C.int
	n := C.document_editor_merge_from_bytes(
		editor.handle,
		(*C.uint8_t)(unsafe.Pointer(&data[0])),
		C.size_t(len(data)),
		&errorCode,
	)
	if errorCode != 0 {
		return 0, ffiError(errorCode)
	}
	return int(n), nil
}

// EmbedFile embeds a file attachment into the document.
func (editor *DocumentEditor) EmbedFile(name string, data []byte) error {
	defer lockOSThread()()
	if err := checkNoNUL(name); err != nil {
		return err
	}
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	cName := C.CString(name)
	defer C.free(unsafe.Pointer(cName))
	var dataPtr *C.uint8_t
	if len(data) > 0 {
		dataPtr = (*C.uint8_t)(unsafe.Pointer(&data[0]))
	}
	var errorCode C.int
	C.document_editor_embed_file(editor.handle, cName, dataPtr, C.size_t(len(data)), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// ApplyPageRedactions applies the redactions of a single page when the document
// is saved: what they cover is removed from the file.
func (editor *DocumentEditor) ApplyPageRedactions(page int) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_apply_page_redactions(editor.handle, C.size_t(page), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// ApplyAllRedactions applies the redactions of every page when the document is
// saved: what they cover is removed from the file.
func (editor *DocumentEditor) ApplyAllRedactions() error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_apply_all_redactions(editor.handle, &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// AddRedaction queues an explicit destructive redaction rectangle (page
// user space). The content is physically removed by ApplyRedactions —
// not a cosmetic overlay (ISO 32000-1:2008 §12.5.6.23). fill is an
// optional DeviceRGB [r,g,b]; nil uses black.
func (editor *DocumentEditor) AddRedaction(page int, rect [4]float64, fill *[3]float64) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	r, g, b := 0.0, 0.0, 0.0
	if fill != nil {
		r, g, b = fill[0], fill[1], fill[2]
	}
	var errorCode C.int
	C.pdf_redaction_add(editor.handle, C.size_t(page),
		C.double(rect[0]), C.double(rect[1]), C.double(rect[2]), C.double(rect[3]),
		C.double(r), C.double(g), C.double(b), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// RedactionCount returns the number of redaction regions queued for a
// page (annotations + programmatic rectangles).
func (editor *DocumentEditor) RedactionCount(page int) (int, error) {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return 0, err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	n := C.pdf_redaction_count(editor.handle, C.size_t(page), &errorCode)
	if errorCode != 0 {
		return 0, ffiError(errorCode)
	}
	return int(n), nil
}

// ApplyRedactions destructively applies all queued redactions (true
// content removal). Returns the number of glyphs physically removed.
func (editor *DocumentEditor) ApplyRedactions(scrubMetadata bool) (int, error) {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return 0, err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	removed := C.pdf_redaction_apply(editor.handle, C.bool(scrubMetadata),
		C.double(0), C.double(0), C.double(0), &errorCode)
	if errorCode != 0 {
		return 0, ffiError(errorCode)
	}
	return int(removed), nil
}

// SanitizeDocument performs standalone document sanitization (no
// geometric redaction): it strips the /Info dictionary, the catalog
// XMP /Metadata stream, document JavaScript (/OpenAction, /AA,
// /Names/JavaScript) and /Names/EmbeddedFiles, hard-excluding the
// removed object subtrees from the rewritten file. Returns the number
// of annotations removed (ISO 32000 §12.5.6.23; an earlier report).
func (editor *DocumentEditor) SanitizeDocument() (int, error) {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return 0, err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	removed := C.pdf_redaction_scrub_metadata(editor.handle, &errorCode)
	if errorCode != 0 {
		return 0, ffiError(errorCode)
	}
	return int(removed), nil
}

// RotateAllPages rotates every page by degrees (additive, not absolute).
func (editor *DocumentEditor) RotateAllPages(degrees int) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_rotate_all_pages(editor.handle, C.int32_t(degrees), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// RotatePageBy rotates a single page by degrees (additive, not absolute).
func (editor *DocumentEditor) RotatePageBy(page, degrees int) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_rotate_page_by(editor.handle, C.size_t(page), C.int32_t(degrees), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// GetPageMediaBox returns the MediaBox of a page as [x, y, w, h].
func (editor *DocumentEditor) GetPageMediaBox(page int) (x, y, w, h float64, err error) {
	defer lockOSThread()()
	if err = editor.acquireWrite(); err != nil {
		return
	}
	defer editor.mu.Unlock()
	var cx, cy, cw, ch C.double
	var errorCode C.int
	C.document_editor_get_page_media_box(editor.handle, C.size_t(page), &cx, &cy, &cw, &ch, &errorCode)
	if errorCode != 0 {
		err = ffiError(errorCode)
		return
	}
	return float64(cx), float64(cy), float64(cw), float64(ch), nil
}

// SetPageMediaBox sets the MediaBox of a page.
func (editor *DocumentEditor) SetPageMediaBox(page int, x, y, w, h float64) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_set_page_media_box(editor.handle, C.size_t(page), C.double(x), C.double(y), C.double(w), C.double(h), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// GetPageCropBox returns the CropBox of a page as [x, y, w, h]. Returns zeros if no CropBox is set.
func (editor *DocumentEditor) GetPageCropBox(page int) (x, y, w, h float64, err error) {
	defer lockOSThread()()
	if err = editor.acquireWrite(); err != nil {
		return
	}
	defer editor.mu.Unlock()
	var cx, cy, cw, ch C.double
	var errorCode C.int
	C.document_editor_get_page_crop_box(editor.handle, C.size_t(page), &cx, &cy, &cw, &ch, &errorCode)
	if errorCode != 0 {
		err = ffiError(errorCode)
		return
	}
	return float64(cx), float64(cy), float64(cw), float64(ch), nil
}

// SetPageCropBox sets the CropBox of a page.
func (editor *DocumentEditor) SetPageCropBox(page int, x, y, w, h float64) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_set_page_crop_box(editor.handle, C.size_t(page), C.double(x), C.double(y), C.double(w), C.double(h), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// EraseRegions erases multiple rectangular regions on a page.
// Each element of rects is [x, y, w, h] in PDF user space.
func (editor *DocumentEditor) EraseRegions(page int, rects [][4]float64) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	if len(rects) == 0 {
		return nil
	}
	flat := make([]C.double, len(rects)*4)
	for i, r := range rects {
		flat[i*4+0] = C.double(r[0])
		flat[i*4+1] = C.double(r[1])
		flat[i*4+2] = C.double(r[2])
		flat[i*4+3] = C.double(r[3])
	}
	var errorCode C.int
	C.document_editor_erase_regions(editor.handle, C.size_t(page), &flat[0], C.size_t(len(rects)), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// ClearEraseRegions removes all pending erase-region entries for a page.
func (editor *DocumentEditor) ClearEraseRegions(page int) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_clear_erase_regions(editor.handle, C.size_t(page), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// IsPageMarkedForFlatten returns true if the page is marked for annotation-flatten.
func (editor *DocumentEditor) IsPageMarkedForFlatten(page int) bool {
	if err := editor.acquireRead(); err != nil {
		return false
	}
	defer editor.mu.Unlock()
	return C.document_editor_is_page_marked_for_flatten(editor.handle, C.size_t(page)) == 1
}

// UnmarkPageForFlatten removes the flatten mark from a page.
func (editor *DocumentEditor) UnmarkPageForFlatten(page int) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_unmark_page_for_flatten(editor.handle, C.size_t(page), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// IsPageMarkedForRedaction returns true if the page is marked for redaction.
func (editor *DocumentEditor) IsPageMarkedForRedaction(page int) bool {
	if err := editor.acquireRead(); err != nil {
		return false
	}
	defer editor.mu.Unlock()
	return C.document_editor_is_page_marked_for_redaction(editor.handle, C.size_t(page)) == 1
}

// UnmarkPageForRedaction removes the redaction mark from a page.
func (editor *DocumentEditor) UnmarkPageForRedaction(page int) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_unmark_page_for_redaction(editor.handle, C.size_t(page), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// PdfAResult holds PDF/A compliance validation results.
type PdfAResult struct {
	Compliant bool
	Errors    []string
	Warnings  []string
}

// ValidatePdfA validates PDF/A compliance. Level: 0=A1b, 1=A1a, 2=A2b, 3=A2a, 4=A2u, 5=A3b
func (doc *PdfDocument) ValidatePdfA(level int) (*PdfAResult, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	results := C.pdf_validate_pdf_a_level(doc.handle, C.int32_t(level), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	defer C.pdf_pdf_a_results_free(results)

	result := &PdfAResult{
		Compliant: bool(C.pdf_pdf_a_is_compliant(results, &errorCode)),
	}

	errCount := int(C.pdf_pdf_a_error_count(results))
	result.Errors = make([]string, 0, errCount)
	for i := 0; i < errCount; i++ {
		cErr := C.pdf_pdf_a_get_error(results, C.int32_t(i), &errorCode)
		if cErr == nil {
			return nil, ffiError(errorCode)
		}
		result.Errors = append(result.Errors, C.GoString(cErr))
		C.free_string(cErr)
	}

	warnCount := int(C.pdf_pdf_a_warning_count(results))
	result.Warnings = make([]string, 0, warnCount)
	for i := 0; i < warnCount; i++ {
		cWarn := C.pdf_pdf_a_get_warning(results, C.int32_t(i), &errorCode)
		if cWarn == nil {
			return nil, ffiError(errorCode)
		}
		result.Warnings = append(result.Warnings, C.GoString(cWarn))
		C.free_string(cWarn)
	}

	return result, nil
}

// ValidatePdfUa validates PDF/UA accessibility
func (doc *PdfDocument) ValidatePdfUa() (bool, []string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return false, nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	results := C.pdf_validate_pdf_ua(doc.handle, C.int32_t(1), &errorCode)
	if errorCode != 0 {
		return false, nil, ffiError(errorCode)
	}
	defer C.pdf_pdf_ua_results_free(results)
	compliant := bool(C.pdf_pdf_ua_is_accessible(results, &errorCode))
	errCount := int(C.pdf_pdf_ua_error_count(results))
	errors := make([]string, 0, errCount)
	for i := 0; i < errCount; i++ {
		cErr := C.pdf_pdf_ua_get_error(results, C.int32_t(i), &errorCode)
		if cErr != nil {
			errors = append(errors, C.GoString(cErr))
			C.free_string(cErr)
		}
	}
	return compliant, errors, nil
}

// ExtractChars extracts individual characters from a page, top to bottom.
func (doc *PdfDocument) ExtractChars(pageIndex int) ([]Char, error) {
	return doc.ExtractCharsWithReadingOrder(pageIndex, ReadingOrderTopToBottom)
}

// ExtractCharsWithReadingOrder extracts a page's characters in order:
// ReadingOrderTopToBottom or ReadingOrderContentStream (sorted by Sequence).
// Any other order is an error: characters have no column or structure order.
func (doc *PdfDocument) ExtractCharsWithReadingOrder(pageIndex int, order ReadingOrder) ([]Char, error) {
	return doc.ExtractCharsWithOptions(pageIndex, CharReadOptions{ReadingOrder: order})
}

// ExtractCharsWithOptions extracts a page's characters as options says.
func (doc *PdfDocument) ExtractCharsWithOptions(pageIndex int, options CharReadOptions) ([]Char, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	handle := C.pdf_document_extract_chars_with_options(doc.handle, C.int32_t(pageIndex), C.int32_t(options.ReadingOrder), C.bool(!options.IgnoreToUnicode), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return []Char{}, nil
	}
	defer C.pdf_oxide_char_list_free(handle)
	var count C.int32_t
	p := C.pdf_oxide_char_list_records(unsafe.Pointer(handle), &count, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	chars := make([]Char, 0, int(count))
	if count == 0 {
		return chars, nil
	}
	for _, r := range unsafe.Slice(p, int(count)) {
		c := Char{
			Char: rune(r.character), X: float32(r.x), Y: float32(r.y), Width: float32(r.width), Height: float32(r.height),
			FontName: borrowedString(r.font_name), FontSize: float32(r.font_size),
			Synthetic:       r.synthetic != 0,
			Ascent:          float32(r.ascent),
			Descent:         float32(r.descent),
			RenderedAdvance: float32(r.rendered_advance),
			Sequence:        uint64(r.sequence),
		}
		c.HasMatrix = r.has_matrix != 0
		for k := range r.matrix {
			c.Matrix[k] = float32(r.matrix[k])
		}
		if r.has_font_ascent != 0 {
			f := float32(r.font_ascent)
			c.FontAscent = &f
		}
		if r.has_font_descent != 0 {
			f := float32(r.font_descent)
			c.FontDescent = &f
		}
		for k := range r.color {
			c.Color[k] = float32(r.color[k])
		}
		if r.has_stroke_color != 0 {
			var sc [3]float32
			for k := range r.stroke_color {
				sc[k] = float32(r.stroke_color[k])
			}
			c.StrokeColor = &sc
		}
		c.RenderMode = uint8(r.render_mode)
		chars = append(chars, c)
	}
	return chars, nil
}

// readJSON answers one read of pdf_document_read_json, decoded.
func (doc *PdfDocument) readJSON(name string, pageIndex int, arg *string) (any, error) {
	defer lockOSThread()()
	if arg != nil {
		if err := checkNoNUL(*arg); err != nil {
			return nil, err
		}
	}
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	cName := C.CString(name)
	defer C.free(unsafe.Pointer(cName))
	var cArg *C.char
	if arg != nil {
		cArg = C.CString(*arg)
		defer C.free(unsafe.Pointer(cArg))
	}
	var errorCode C.int
	cText := C.pdf_document_read_json(doc.handle, cName, C.int32_t(pageIndex), cArg, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	text := C.GoString(cText)
	C.free_string(cText)
	var value any
	if err := json.Unmarshal([]byte(text), &value); err != nil {
		return nil, fmt.Errorf("pdf_oxide: parse %s JSON: %w", name, err)
	}
	return value, nil
}

// convertWithOptions runs one _with_options conversion of page pageIndex, or
// with all the _all form; a negative page is refused, never read as every
// page.
func (doc *PdfDocument) convertWithOptions(kind conversion, all bool, pageIndex int, opts ConversionOptions) (string, error) {
	if !all && pageIndex < 0 {
		return "", fmt.Errorf("pdf_oxide: page index %d is negative: %w", pageIndex, ErrInvalidArgument)
	}
	text, err := conversionOptionsJSON(opts)
	if err != nil {
		return "", err
	}
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()
	cOpts := C.CString(text)
	defer C.free(unsafe.Pointer(cOpts))
	var errorCode C.int
	var out *C.char
	page := C.int32_t(pageIndex)
	switch {
	case kind == convMarkdown && !all:
		out = C.pdf_document_to_markdown_with_options(doc.handle, page, cOpts, &errorCode)
	case kind == convHTML && !all:
		out = C.pdf_document_to_html_with_options(doc.handle, page, cOpts, &errorCode)
	case kind == convPlainText && !all:
		out = C.pdf_document_to_plain_text_with_options(doc.handle, page, cOpts, &errorCode)
	case kind == convMarkdown:
		out = C.pdf_document_to_markdown_all_with_options(doc.handle, cOpts, &errorCode)
	case kind == convHTML:
		out = C.pdf_document_to_html_all_with_options(doc.handle, cOpts, &errorCode)
	default:
		out = C.pdf_document_to_plain_text_all_with_options(doc.handle, cOpts, &errorCode)
	}
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	result := C.GoString(out)
	C.free_string(out)
	return result, nil
}

// Path represents a vector path/shape
type Path struct {
	X, Y, W, H float32
	// RenderedX/Y/W/H are the rendered extents of the path: the geometric
	// bbox inflated by the stroke (half the line width straddles each side
	// of the path), reporting the mark the reader sees — e.g. a thin table
	// rule stroked as wide as the table is tall. Identical to
	// X/Y/W/H for unstroked paths.
	RenderedX, RenderedY, RenderedW, RenderedH float32
	StrokeWidth                                float32
	HasStroke                                  bool
	HasFill                                    bool
	OperationCount                             int
}

// ExtractPaths extracts vector paths from a page
func (doc *PdfDocument) ExtractPaths(pageIndex int) ([]Path, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	handle := C.pdf_document_extract_paths(doc.handle, C.int32_t(pageIndex), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	defer C.pdf_oxide_path_list_free(handle)
	count := int(C.pdf_oxide_path_count(handle))
	paths := make([]Path, 0, count)
	for i := 0; i < count; i++ {
		var x, y, w, h C.float
		C.pdf_oxide_path_get_bbox(handle, C.int32_t(i), &x, &y, &w, &h, &errorCode)
		var rx, ry, rw, rh C.float
		C.pdf_oxide_path_get_rendered_bbox(handle, C.int32_t(i), &rx, &ry, &rw, &rh, &errorCode)
		paths = append(paths, Path{
			X: float32(x), Y: float32(y), W: float32(w), H: float32(h),
			RenderedX: float32(rx), RenderedY: float32(ry), RenderedW: float32(rw), RenderedH: float32(rh),
			StrokeWidth:    float32(C.pdf_oxide_path_get_stroke_width(handle, C.int32_t(i), &errorCode)),
			HasStroke:      bool(C.pdf_oxide_path_has_stroke(handle, C.int32_t(i), &errorCode)),
			HasFill:        bool(C.pdf_oxide_path_has_fill(handle, C.int32_t(i), &errorCode)),
			OperationCount: int(C.pdf_oxide_path_get_operation_count(handle, C.int32_t(i), &errorCode)),
		})
	}
	return paths, nil
}

// PageLabels returns the document's page-label map serialised as a JSON string.
func (doc *PdfDocument) PageLabels() (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	cText := C.pdf_document_get_page_labels(doc.handle, &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	text := C.GoString(cText)
	C.free_string(cText)
	return text, nil
}

// XmpMetadata returns the document's XMP metadata serialised as a JSON string.
func (doc *PdfDocument) XmpMetadata() (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	cText := C.pdf_document_get_xmp_metadata(doc.handle, &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	text := C.GoString(cText)
	C.free_string(cText)
	return text, nil
}

// DocumentInfo returns the document information dictionary (/Info).
// Fields the document does not carry are nil.
func (doc *PdfDocument) DocumentInfo() (*DocumentInfo, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	cText := C.pdf_document_get_info_json(doc.handle, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	text := C.GoString(cText)
	C.free_string(cText)
	var info DocumentInfo
	if err := json.Unmarshal([]byte(text), &info); err != nil {
		return nil, fmt.Errorf("pdf_oxide: parse document info JSON: %w", err)
	}
	return &info, nil
}

// ViewerSettings returns the catalog's viewer settings (page mode and
// layout, viewer preferences, URI base, NeedsRendering, requirements,
// permissions, legal attestation, collection) as decoded JSON: keys
// "page_mode", "page_layout", "preferences" ("hide_toolbar", "fit_window",
// "right_to_left", ...), "uri_base", "needs_rendering", "requirements",
// "permissions", "legal" and "collection". An entry the document leaves out
// reads as its default.
func (doc *PdfDocument) ViewerSettings() (map[string]any, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	cText := C.pdf_document_get_viewer_settings(doc.handle, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	text := C.GoString(cText)
	C.free_string(cText)
	var settings map[string]any
	if err := json.Unmarshal([]byte(text), &settings); err != nil {
		return nil, fmt.Errorf("pdf_oxide: parse viewer settings JSON: %w", err)
	}
	return settings, nil
}

// OpenAction returns what the document does when opened (the catalog's
// /OpenAction) as decoded JSON, or nil when it has none: "kind" is
// "destination" (with a "destination": "type" "explicit" with a 0-based
// "page", "fit" and "params", or "type" "named" with a "name") or "action"
// (with an "action" whose "type" is the PDF action name, e.g. "URI").
func (doc *PdfDocument) OpenAction() (map[string]any, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	cText := C.pdf_document_get_open_action(doc.handle, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	text := C.GoString(cText)
	C.free_string(cText)
	var action map[string]any
	if err := json.Unmarshal([]byte(text), &action); err != nil {
		return nil, fmt.Errorf("pdf_oxide: parse open action JSON: %w", err)
	}
	return action, nil
}

// Outline returns the document outline / bookmarks serialised as a JSON string.
func (doc *PdfDocument) Outline() (string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return "", err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	cText := C.pdf_document_get_outline(doc.handle, &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	text := C.GoString(cText)
	C.free_string(cText)
	return text, nil
}

// SplitSegment is one planned output segment of a bookmark split.
type SplitSegment struct {
	Index     int     `json:"index"`
	StartPage int     `json:"start_page"`
	EndPage   int     `json:"end_page"`
	Title     *string `json:"title"`
	FileStem  string  `json:"file_stem"`
	PageLabel *string `json:"page_label"`
}

// SplitByBookmarksOptions controls a bookmark split. Level: 0 = all
// depths, 1 = top-level only (default), n = up to depth n.
type SplitByBookmarksOptions struct {
	TitlePrefix        *string
	IgnoreCase         bool
	Level              int
	IncludeFrontMatter bool
}

// PlanSplitByBookmarks plans (does not produce) a split of the document
// at outline/bookmark boundaries, mirroring the core
// plan_split_by_bookmarks. Returns the planned segments or an error
// (e.g. the document has no outline / nothing resolved).
func (doc *PdfDocument) PlanSplitByBookmarks(opts SplitByBookmarksOptions) ([]SplitSegment, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()

	optJSON, err := json.Marshal(map[string]interface{}{
		"title_prefix":         opts.TitlePrefix,
		"ignore_case":          opts.IgnoreCase,
		"level":                opts.Level,
		"include_front_matter": opts.IncludeFrontMatter,
	})
	if err != nil {
		return nil, fmt.Errorf("pdf_oxide: marshal split options: %w", err)
	}
	cOpts := C.CString(string(optJSON))
	defer C.free(unsafe.Pointer(cOpts))

	var errorCode C.int
	cText := C.pdf_document_plan_split_by_bookmarks(doc.handle, cOpts, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	text := C.GoString(cText)
	C.free_string(cText)

	var segs []SplitSegment
	if err := json.Unmarshal([]byte(text), &segs); err != nil {
		return nil, fmt.Errorf("pdf_oxide: parse split plan JSON: %w", err)
	}
	return segs, nil
}

// FromImage creates a PDF from an image file
func FromImage(path string) (*PdfCreator, error) {
	defer lockOSThread()()
	if err := checkNoNUL(path); err != nil {
		return nil, err
	}
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	var errorCode C.int
	handle := C.pdf_from_image(cPath, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	return newPdfCreator(handle), nil
}

// Merge merges multiple PDF files. Returns the merged PDF bytes.
func Merge(paths []string) ([]byte, error) {
	defer lockOSThread()()
	if err := checkNoNUL(paths...); err != nil {
		return nil, err
	}
	if len(paths) == 0 {
		return nil, ErrEmptyContent
	}
	cPaths := make([]*C.char, len(paths))
	for i, p := range paths {
		cPaths[i] = C.CString(p)
		defer C.free(unsafe.Pointer(cPaths[i]))
	}
	var errorCode C.int
	var dataLen C.int32_t
	data := C.pdf_merge((**C.char)(unsafe.Pointer(&cPaths[0])), C.int32_t(len(paths)), &dataLen, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if data == nil {
		return []byte{}, nil
	}
	bytes := C.GoBytes(unsafe.Pointer(data), C.int(dataLen))
	C.free_bytes(unsafe.Pointer(data))
	return bytes, nil
}

// ValidatePdfX validates PDF/X compliance. Level: 0=X1a2001, 1=X32002, 2=X4
func (doc *PdfDocument) ValidatePdfX(level int) (bool, []string, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return false, nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	results := C.pdf_validate_pdf_x_level(doc.handle, C.int32_t(level), &errorCode)
	if errorCode != 0 {
		return false, nil, ffiError(errorCode)
	}
	defer C.pdf_pdf_x_results_free(results)
	compliant := bool(C.pdf_pdf_x_is_compliant(results, &errorCode))
	errCount := int(C.pdf_pdf_x_error_count(results))
	errors := make([]string, 0, errCount)
	for i := 0; i < errCount; i++ {
		cErr := C.pdf_pdf_x_get_error(results, C.int32_t(i), &errorCode)
		if cErr != nil {
			errors = append(errors, C.GoString(cErr))
			C.free_string(cErr)
		}
	}
	return compliant, errors, nil
}

// PdfXReport is a PDF/X validation result with its warnings and the rules
// the validator did not check: their absence from Errors is no pass.
type PdfXReport struct {
	Compliant      bool
	Errors         []string
	Warnings       []string
	UncheckedRules []string
}

// ValidatePdfXReport validates PDF/X compliance as ValidatePdfX does, and
// also returns the warnings and the unchecked rules.
// Level: 0=X1a2001, 1=X32002, 2=X4
func (doc *PdfDocument) ValidatePdfXReport(level int) (PdfXReport, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return PdfXReport{}, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	results := C.pdf_validate_pdf_x_level(doc.handle, C.int32_t(level), &errorCode)
	if errorCode != 0 {
		return PdfXReport{}, ffiError(errorCode)
	}
	defer C.pdf_pdf_x_results_free(results)
	compliant := bool(C.pdf_pdf_x_is_compliant(results, &errorCode))
	if errorCode != 0 {
		return PdfXReport{}, ffiError(errorCode)
	}
	read := func(n C.int32_t, get func(C.int32_t, *C.int) *C.char) ([]string, error) {
		out := make([]string, 0, int(n))
		for i := C.int32_t(0); i < n; i++ {
			var code C.int
			s := get(i, &code)
			if code != 0 {
				return nil, ffiError(code)
			}
			if s != nil {
				out = append(out, C.GoString(s))
				C.free_string(s)
			}
		}
		return out, nil
	}
	errs, err := read(C.pdf_pdf_x_error_count(results), func(i C.int32_t, c *C.int) *C.char {
		return C.pdf_pdf_x_get_error(results, i, c)
	})
	if err != nil {
		return PdfXReport{}, err
	}
	warnings, err := read(C.pdf_pdf_x_warning_count(results), func(i C.int32_t, c *C.int) *C.char {
		return C.pdf_pdf_x_get_warning(results, i, c)
	})
	if err != nil {
		return PdfXReport{}, err
	}
	unchecked, err := read(C.pdf_pdf_x_unchecked_rule_count(results), func(i C.int32_t, c *C.int) *C.char {
		return C.pdf_pdf_x_get_unchecked_rule(results, i, c)
	})
	if err != nil {
		return PdfXReport{}, err
	}
	return PdfXReport{Compliant: compliant, Errors: errs, Warnings: warnings, UncheckedRules: unchecked}, nil
}

// copyNativeBytes copies n bytes the library returned at p into a Go slice.
// A length the platform's int cannot hold is refused, never truncated: the
// caller still frees the native buffer.
func copyNativeBytes(p unsafe.Pointer, n C.size_t) ([]byte, error) {
	size, err := nativeLen(uint64(n))
	if err != nil {
		return nil, err
	}
	if size == 0 {
		return []byte{}, nil
	}
	return append([]byte(nil), unsafe.Slice((*byte)(p), size)...), nil
}

// FromImageBytes creates a PDF from image bytes
func FromImageBytes(data []byte) (*PdfCreator, error) {
	defer lockOSThread()()
	if len(data) == 0 {
		return nil, ErrEmptyContent
	}
	var errorCode C.int
	if err := checkInputLen(len(data)); err != nil {
		return nil, err
	}
	handle := C.pdf_from_image_bytes((*C.uint8_t)(unsafe.Pointer(&data[0])), C.int32_t(len(data)), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	return newPdfCreator(handle), nil
}

// ExtractWordsInRect extracts words from a rectangular region
func (doc *PdfDocument) ExtractWordsInRect(pageIndex int, x, y, w, h float32) ([]Word, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	handle := C.pdf_document_extract_words_in_rect(doc.handle, C.int32_t(pageIndex), C.float(x), C.float(y), C.float(w), C.float(h), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	defer C.pdf_oxide_word_list_free(handle)
	words, err := wordRecords(unsafe.Pointer(handle))
	if err != nil {
		return nil, err
	}
	// A region read answers a word's text, box, sequence and rotation, not
	// its font.
	for i := range words {
		words[i].FontName, words[i].FontSize, words[i].IsBold = "", 0, false
	}
	return words, nil
}

// ExtractImagesInRect extracts images from a rectangular region
func (doc *PdfDocument) ExtractImagesInRect(pageIndex int, x, y, w, h float32) (int, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return 0, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	handle := C.pdf_document_extract_images_in_rect(doc.handle, C.int32_t(pageIndex), C.float(x), C.float(y), C.float(w), C.float(h), &errorCode)
	if errorCode != 0 {
		return 0, ffiError(errorCode)
	}
	count := int(C.pdf_oxide_image_count(handle))
	C.pdf_oxide_image_list_free(handle)
	return count, nil
}

// SetFormFieldValue sets a form field value on the editor
func (editor *DocumentEditor) SetFormFieldValue(name, value string) error {
	defer lockOSThread()()
	if err := checkNoNUL(name, value); err != nil {
		return err
	}
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	cName := C.CString(name)
	defer C.free(unsafe.Pointer(cName))
	cVal := C.CString(value)
	defer C.free(unsafe.Pointer(cVal))
	var errorCode C.int
	C.document_editor_set_form_field_value(editor.handle, cName, cVal, &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// ImportFDF fills the form fields the FDF file names. Fields the form does not
// have are skipped; a value a field refuses, or bytes that are not FDF, return
// an error (the fields before it stay filled).
func (editor *DocumentEditor) ImportFDF(data []byte) error {
	return editor.importFormData(data, false)
}

// ImportXFDF is ImportFDF for XFDF (the XML form of FDF).
func (editor *DocumentEditor) ImportXFDF(data []byte) error {
	return editor.importFormData(data, true)
}

func (editor *DocumentEditor) importFormData(data []byte, xfdf bool) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	var ptr *C.uint8_t
	if len(data) > 0 {
		ptr = (*C.uint8_t)(unsafe.Pointer(&data[0]))
	}
	var rc C.int32_t
	if xfdf {
		rc = C.pdf_editor_import_xfdf_bytes(editor.handle, ptr, C.size_t(len(data)), &errorCode)
	} else {
		rc = C.pdf_editor_import_fdf_bytes(editor.handle, ptr, C.size_t(len(data)), &errorCode)
	}
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	if rc != 0 {
		return ErrInternal
	}
	return nil
}

// FlattenForms flattens all form fields into page content
func (editor *DocumentEditor) FlattenForms() error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_flatten_forms(editor.handle, &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// FlattenFormsOnPage flattens form fields on a specific page
func (editor *DocumentEditor) FlattenFormsOnPage(pageIndex int) error {
	defer lockOSThread()()
	if err := editor.acquireWrite(); err != nil {
		return err
	}
	defer editor.mu.Unlock()
	var errorCode C.int
	C.document_editor_flatten_forms_on_page(editor.handle, C.int32_t(pageIndex), &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// FlattenWarnings returns warnings collected during the last form-flattening
// save. Each entry names a widget that had no /AP appearance stream; flattening
// it produces a blank rectangle.
func (editor *DocumentEditor) FlattenWarnings() []string {
	if err := editor.acquireRead(); err != nil {
		return nil
	}
	defer editor.mu.RUnlock()
	count := int(C.document_editor_flatten_warnings_count(editor.handle))
	if count <= 0 {
		return nil
	}
	result := make([]string, 0, count)
	for i := 0; i < count; i++ {
		var errorCode C.int
		ptr := C.document_editor_flatten_warning(editor.handle, C.int32_t(i), &errorCode)
		if ptr != nil {
			result = append(result, C.GoString(ptr))
			C.free_string(ptr)
		}
	}
	return result
}

// ================================================================
// Rendering
// ================================================================

// RenderedImage holds a rendered page image
type RenderedImage struct {
	mu     sync.RWMutex // calls hold it shared while they use the handle; Close holds it exclusively
	handle unsafe.Pointer
	Width  int
	Height int
}

// newRenderedImage wraps a rendered image the library returned; one that is
// never closed is freed when collected.
func newRenderedImage(h unsafe.Pointer, w, height int) *RenderedImage {
	img := &RenderedImage{handle: h, Width: w, Height: height}
	runtime.SetFinalizer(img, (*RenderedImage).Close)
	return img
}

// RenderFormat selects the output image format.
type RenderFormat int32

const (
	// RenderFormatPng selects PNG output (supports transparency).
	RenderFormatPng RenderFormat = 0
	// RenderFormatJpeg selects JPEG output (honours JpegQuality).
	RenderFormatJpeg RenderFormat = 1
)

// RenderOptions mirrors Rust's RenderOptions
// (src/rendering/page_renderer.rs:41). Fields are individually
// zero-safe: a zero-value RenderOptions{} renders at 150 DPI PNG with
// an opaque white background, annotations on, JPEG quality 85 (same
// defaults as Rust).
type RenderOptions struct {
	// Dpi is the resolution in dots per inch. 0 => default 150.
	Dpi int
	// Format selects PNG or JPEG. Zero = PNG.
	Format RenderFormat
	// Background is RGBA in [0.0, 1.0]. Zero value is the alpha-0
	// transparent (unusual default); if all four channels are zero
	// we substitute the Rust default of opaque white so Go callers
	// get intuitive behaviour without having to fill the struct.
	Background [4]float32
	// TransparentBackground drops the background fill entirely.
	// When true, overrides Background and matches Rust's
	// `Option::None` on the background field.
	TransparentBackground bool
	// RenderAnnotations toggles the annotation layer. Zero value
	// (false) maps to Rust's default of true.
	RenderAnnotations bool
	// JpegQuality is 1..=100. 0 => default 85. Only applies when
	// Format is RenderFormatJpeg.
	JpegQuality int
	// renderAnnotationsSet is an internal sentinel letting callers
	// set RenderAnnotations=false deliberately without having to
	// pass the whole struct through a constructor.
	renderAnnotationsSet bool
}

// WithAnnotationsOff returns a copy of opts with annotation rendering
// disabled. Use this instead of setting RenderAnnotations=false
// directly, otherwise a zero-value struct cannot be distinguished
// from an unspecified field.
func (opts RenderOptions) WithAnnotationsOff() RenderOptions {
	opts.RenderAnnotations = false
	opts.renderAnnotationsSet = true
	return opts
}

// WithAnnotationsOn mirrors WithAnnotationsOff.
func (opts RenderOptions) WithAnnotationsOn() RenderOptions {
	opts.RenderAnnotations = true
	opts.renderAnnotationsSet = true
	return opts
}

// RenderPageWithOptions renders a page with the full RenderOptions
// surface — DPI, format, background colour or transparency,
// annotation toggle, and JPEG quality. Mirrors Python's expanded
// `render_page` keywords and the C#
// `RenderPage(int, RenderOptions)` overload.
//
// Returns an error (wrapping ErrInvalidPath or equivalent) on bad
// options, matching other Go FFI error paths.
func (doc *PdfDocument) RenderPageWithOptions(pageIndex int, opts RenderOptions) (*RenderedImage, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()

	dpi := opts.Dpi
	if dpi == 0 {
		dpi = 150
	}
	jpegQuality := opts.JpegQuality
	if jpegQuality == 0 {
		jpegQuality = 85
	}
	// Apply "zero-value means Rust default (opaque white)" trick.
	bg := opts.Background
	if bg == [4]float32{0, 0, 0, 0} && !opts.TransparentBackground {
		bg = [4]float32{1, 1, 1, 1}
	}
	renderAnnots := int32(1)
	if opts.renderAnnotationsSet {
		if !opts.RenderAnnotations {
			renderAnnots = 0
		}
	}
	transparent := int32(0)
	if opts.TransparentBackground {
		transparent = 1
	}

	var errorCode C.int
	handle := C.pdf_render_page_with_options(
		doc.handle,
		C.int32_t(pageIndex),
		C.int32_t(dpi),
		C.int32_t(opts.Format),
		C.float(bg[0]), C.float(bg[1]), C.float(bg[2]), C.float(bg[3]),
		C.int32_t(transparent),
		C.int32_t(renderAnnots),
		C.int32_t(jpegQuality),
		&errorCode,
	)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, ErrInternal
	}
	w := int(C.pdf_get_rendered_image_width(handle, &errorCode))
	h := int(C.pdf_get_rendered_image_height(handle, &errorCode))
	return newRenderedImage(handle, w, h), nil
}

// RenderPageWithOptionsEx renders a page like RenderPageWithOptions but also
// suppresses the named optional-content (layer) groups in excludedLayers.
// Pass a nil/empty slice to render every layer (equivalent to
// RenderPageWithOptions).
func (doc *PdfDocument) RenderPageWithOptionsEx(pageIndex int, opts RenderOptions, excludedLayers []string) (*RenderedImage, error) {
	defer lockOSThread()()
	if err := checkNoNUL(excludedLayers...); err != nil {
		return nil, err
	}
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()

	dpi := opts.Dpi
	if dpi == 0 {
		dpi = 150
	}
	jpegQuality := opts.JpegQuality
	if jpegQuality == 0 {
		jpegQuality = 85
	}
	bg := opts.Background
	if bg == [4]float32{0, 0, 0, 0} && !opts.TransparentBackground {
		bg = [4]float32{1, 1, 1, 1}
	}
	renderAnnots := int32(1)
	if opts.renderAnnotationsSet && !opts.RenderAnnotations {
		renderAnnots = 0
	}
	transparent := int32(0)
	if opts.TransparentBackground {
		transparent = 1
	}

	// Marshal excludedLayers into a C string array (NULL when empty).
	var layersPtr **C.char
	var layersCount C.size_t
	if len(excludedLayers) > 0 {
		cstrs := make([]*C.char, len(excludedLayers))
		for i, s := range excludedLayers {
			cstrs[i] = C.CString(s)
		}
		defer func() {
			for _, p := range cstrs {
				C.free(unsafe.Pointer(p))
			}
		}()
		layersPtr = (**C.char)(unsafe.Pointer(&cstrs[0]))
		layersCount = C.size_t(len(excludedLayers))
	}

	var errorCode C.int
	handle := C.pdf_render_page_with_options_ex(
		doc.handle,
		C.int32_t(pageIndex),
		C.int32_t(dpi),
		C.int32_t(opts.Format),
		C.float(bg[0]), C.float(bg[1]), C.float(bg[2]), C.float(bg[3]),
		C.int32_t(transparent),
		C.int32_t(renderAnnots),
		C.int32_t(jpegQuality),
		layersPtr,
		layersCount,
		&errorCode,
	)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, ErrInternal
	}
	w := int(C.pdf_get_rendered_image_width(handle, &errorCode))
	h := int(C.pdf_get_rendered_image_height(handle, &errorCode))
	return newRenderedImage(handle, w, h), nil
}

// RenderPage renders a page to an image. format: 0=PNG, 1=JPEG
func (doc *PdfDocument) RenderPage(pageIndex int, format int) (*RenderedImage, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	handle := C.pdf_render_page(doc.handle, C.int32_t(pageIndex), C.int32_t(format), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, ErrInternal
	}
	w := int(C.pdf_get_rendered_image_width(handle, &errorCode))
	h := int(C.pdf_get_rendered_image_height(handle, &errorCode))
	return newRenderedImage(handle, w, h), nil
}

// RenderPageRegion renders the part of a page inside the rectangle
// (x, y, width, height), in PDF points from the page's lower-left corner, at
// 150 DPI. format: 0=PNG, 1=JPEG.
func (doc *PdfDocument) RenderPageRegion(pageIndex int, x, y, width, height float32, format int) (*RenderedImage, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	handle := C.pdf_render_page_region(doc.handle, C.int32_t(pageIndex),
		C.float(x), C.float(y), C.float(width), C.float(height), C.int32_t(format), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, ErrInternal
	}
	w := int(C.pdf_get_rendered_image_width(handle, &errorCode))
	h := int(C.pdf_get_rendered_image_height(handle, &errorCode))
	return newRenderedImage(handle, w, h), nil
}

// RenderPageZoom renders a page with zoom factor
func (doc *PdfDocument) RenderPageZoom(pageIndex int, zoom float32, format int) (*RenderedImage, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	handle := C.pdf_render_page_zoom(doc.handle, C.int32_t(pageIndex), C.float(zoom), C.int32_t(format), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, ErrInternal
	}
	w := int(C.pdf_get_rendered_image_width(handle, &errorCode))
	h := int(C.pdf_get_rendered_image_height(handle, &errorCode))
	return newRenderedImage(handle, w, h), nil
}

// RenderPageFit renders a page to fit inside a fitWidth × fitHeight pixel
// box, preserving aspect ratio. Picks the largest DPI such that both
// rendered dimensions are ≤ the target box, so the output may be smaller
// than the requested box on one axis. An earlier report.
func (doc *PdfDocument) RenderPageFit(pageIndex, fitWidth, fitHeight, format int) (*RenderedImage, error) {
	defer lockOSThread()()
	if fitWidth <= 0 || fitHeight <= 0 {
		return nil, fmt.Errorf("RenderPageFit: fitWidth and fitHeight must be > 0, got %dx%d", fitWidth, fitHeight)
	}
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	handle := C.pdf_render_page_fit(doc.handle, C.int32_t(pageIndex), C.int32_t(fitWidth), C.int32_t(fitHeight), C.int32_t(format), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, ErrInternal
	}
	w := int(C.pdf_get_rendered_image_width(handle, &errorCode))
	h := int(C.pdf_get_rendered_image_height(handle, &errorCode))
	return newRenderedImage(handle, w, h), nil
}

// RenderThumbnail renders a page thumbnail
func (doc *PdfDocument) RenderThumbnail(pageIndex int, size int, format int) (*RenderedImage, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	handle := C.pdf_render_page_thumbnail(doc.handle, C.int32_t(pageIndex), C.int32_t(size), C.int32_t(format), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if handle == nil {
		return nil, ErrInternal
	}
	w := int(C.pdf_get_rendered_image_width(handle, &errorCode))
	h := int(C.pdf_get_rendered_image_height(handle, &errorCode))
	return newRenderedImage(handle, w, h), nil
}

// RgbaPixmap holds raw premultiplied RGBA8888 pixel data returned by RenderPageRaw.
// Layout: row-major, top-left origin, 4 bytes (R,G,B,A) per pixel.
// len(Data) == Width * Height * 4.
type RgbaPixmap struct {
	Data          []byte
	Width, Height int
}

// RenderPageRaw renders a page as raw premultiplied RGBA8888 pixels without
// PNG/JPEG encoding overhead. Useful for direct handoff to image-processing
// pipelines. Premultiplied alpha is the native PDF compositing format
// (spec §11 transparency model).
func (doc *PdfDocument) RenderPageRaw(pageIndex, dpi int) (RgbaPixmap, error) {
	defer lockOSThread()()
	if dpi <= 0 {
		return RgbaPixmap{}, fmt.Errorf("RenderPageRaw: dpi must be > 0, got %d", dpi)
	}
	if err := doc.acquireRead(); err != nil {
		return RgbaPixmap{}, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	var outW, outH C.int32_t
	handle := C.pdf_render_page_raw(doc.handle, C.int32_t(pageIndex), C.int32_t(dpi), &outW, &outH, &errorCode)
	if errorCode != 0 {
		return RgbaPixmap{}, ffiError(errorCode)
	}
	if handle == nil {
		return RgbaPixmap{}, ErrInternal
	}
	defer C.pdf_rendered_image_free(handle)
	data, err := borrowedImageBytes(handle)
	if err != nil {
		return RgbaPixmap{}, err
	}
	if data == nil {
		return RgbaPixmap{}, fmt.Errorf("RenderPageRaw: no pixel data returned")
	}
	return RgbaPixmap{Data: data, Width: int(outW), Height: int(outH)}, nil
}

// borrowedImageBytes copies a rendered image's bytes into Go memory straight
// from the image, which must stay live for the call: one copy, where the
// copying getter made a native copy first. nil for an image with no bytes.
func borrowedImageBytes(handle unsafe.Pointer) ([]byte, error) {
	var errorCode C.int
	var dataLen C.size_t
	data := C.pdf_get_rendered_image_data_borrowed(handle, &dataLen, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if data == nil {
		return nil, nil
	}
	if uint64(dataLen) > math.MaxInt32 {
		// C.GoBytes takes an int length; the copying getter refused such
		// an image too.
		return nil, ffiError(1)
	}
	return C.GoBytes(unsafe.Pointer(data), C.int(dataLen)), nil
}

// Bytes returns the encoded image bytes, or the error the library reported.
// A closed image is an error, not an empty result.
func (img *RenderedImage) Bytes() ([]byte, error) {
	defer lockOSThread()()
	img.mu.RLock()
	defer img.mu.RUnlock()
	if img.handle == nil {
		return nil, fmt.Errorf("RenderedImage.Bytes: image is closed")
	}
	bytes, err := borrowedImageBytes(img.handle)
	if err != nil {
		return nil, err
	}
	if bytes == nil {
		return nil, fmt.Errorf("RenderedImage.Bytes: the library returned no image data")
	}
	return bytes, nil
}

// Data returns the raw image bytes, or nil when the library could not
// provide them.
//
// Deprecated: a failure and an empty image look the same here. Use Bytes,
// which returns the error.
func (img *RenderedImage) Data() []byte {
	bytes, err := img.Bytes()
	if err != nil {
		return nil
	}
	return bytes
}

// SaveToFile saves the rendered image to a file
func (img *RenderedImage) SaveToFile(path string) error {
	if err := checkNoNUL(path); err != nil {
		return err
	}
	defer lockOSThread()()
	img.mu.RLock()
	defer img.mu.RUnlock()
	if img.handle == nil {
		return ErrDocumentClosed
	}
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	var errorCode C.int
	C.pdf_save_rendered_image(img.handle, cPath, &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// Close releases the rendered image resources
func (img *RenderedImage) Close() {
	img.mu.Lock()
	defer img.mu.Unlock()
	if img.handle != nil {
		C.pdf_rendered_image_free(img.handle)
		img.handle = nil
	}
}

// ================================================================
// Barcodes
// ================================================================

// BarcodeImage holds a generated barcode
type BarcodeImage struct {
	// Calls hold mu shared while they use the handle; Close holds it
	// exclusively, so a close never frees a handle a call is still using.
	mu     sync.RWMutex
	handle unsafe.Pointer
}

// newBarcodeImage wraps a handle the library returned; one that is never closed is
// freed when collected.
func newBarcodeImage(h unsafe.Pointer) *BarcodeImage {
	x := &BarcodeImage{handle: h}
	runtime.SetFinalizer(x, (*BarcodeImage).Close)
	return x
}

// GenerateQRCode generates a QR code image. errorCorrection: 0=Low, 1=Medium, 2=Quartile, 3=High
func GenerateQRCode(data string, errorCorrection int, sizePx int) (*BarcodeImage, error) {
	defer lockOSThread()()
	if err := checkNoNUL(data); err != nil {
		return nil, err
	}
	cData := C.CString(data)
	defer C.free(unsafe.Pointer(cData))
	var errorCode C.int
	handle := C.pdf_generate_qr_code(cData, C.int(errorCorrection), C.int32_t(sizePx), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	return newBarcodeImage(handle), nil
}

// GenerateBarcode generates a 1D barcode. format: 0=Code128, 1=Code39, 2=EAN13, etc.
func GenerateBarcode(data string, format int, sizePx int) (*BarcodeImage, error) {
	defer lockOSThread()()
	if err := checkNoNUL(data); err != nil {
		return nil, err
	}
	cData := C.CString(data)
	defer C.free(unsafe.Pointer(cData))
	var errorCode C.int
	handle := C.pdf_generate_barcode(cData, C.int(format), C.int32_t(sizePx), &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	return newBarcodeImage(handle), nil
}

// PNGData returns the barcode rendered as PNG bytes, or an error if the
// native layer failed to produce the image.
func (bc *BarcodeImage) PNGData() ([]byte, error) {
	bc.mu.RLock()
	defer bc.mu.RUnlock()
	defer lockOSThread()()
	if bc.handle == nil {
		return nil, ErrInternal
	}
	var outLen C.int32_t
	var errorCode C.int
	ptr := C.pdf_barcode_get_image_png(bc.handle, 0, &outLen, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if ptr == nil || outLen <= 0 {
		return nil, ErrInternal
	}
	// Copy the C buffer into a Go-owned slice and free the C allocation (a
	// 32-bit length: C.int holds it).
	data := C.GoBytes(unsafe.Pointer(ptr), C.int(outLen))
	C.free_bytes(unsafe.Pointer(ptr))
	return data, nil
}

// SourceData returns the original data encoded in the barcode
func (bc *BarcodeImage) SourceData() string {
	bc.mu.RLock()
	defer bc.mu.RUnlock()
	var errorCode C.int
	cData := C.pdf_barcode_get_data(bc.handle, &errorCode)
	if cData == nil {
		return ""
	}
	data := C.GoString(cData)
	C.free_string(cData)
	return data
}

// SVGData returns the barcode rendered as a vector SVG string.
func (bc *BarcodeImage) SVGData() (string, error) {
	bc.mu.RLock()
	defer bc.mu.RUnlock()
	defer lockOSThread()()
	if bc.handle == nil {
		return "", ErrInternal
	}
	var errorCode C.int
	cSvg := C.pdf_barcode_get_svg(bc.handle, 0, &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	if cSvg == nil {
		return "", ErrInternal
	}
	svg := C.GoString(cSvg)
	C.free_string(cSvg)
	return svg, nil
}

// Close releases barcode resources
func (bc *BarcodeImage) Close() {
	bc.mu.Lock()
	defer bc.mu.Unlock()
	if bc.handle != nil {
		C.pdf_barcode_free(bc.handle)
		bc.handle = nil
	}
	runtime.SetFinalizer(bc, nil)
}

// ================================================================
// Signatures
// ================================================================

// Certificate holds a loaded signing certificate
type Certificate struct {
	// Calls hold mu shared while they use the handle; Close holds it
	// exclusively, so a close never frees a handle a call is still using.
	mu     sync.RWMutex
	handle unsafe.Pointer
}

// newCertificate wraps a handle the library returned; a Certificate that is
// never closed is freed when collected.
func newCertificate(h unsafe.Pointer) *Certificate {
	cert := &Certificate{handle: h}
	runtime.SetFinalizer(cert, (*Certificate).Close)
	return cert
}

// LoadCertificate loads a PKCS#12 certificate from bytes
func LoadCertificate(data []byte, password string) (*Certificate, error) {
	defer lockOSThread()()
	if err := checkNoNUL(password); err != nil {
		return nil, err
	}
	if len(data) == 0 {
		return nil, fmt.Errorf("pdf_oxide: certificate data is empty: %w", ErrEmptyContent)
	}
	cPwd := C.CString(password)
	defer C.free(unsafe.Pointer(cPwd))
	var errorCode C.int
	if err := checkInputLen(len(data)); err != nil {
		return nil, err
	}
	handle := C.pdf_certificate_load_from_bytes((*C.uint8_t)(unsafe.Pointer(&data[0])), C.int32_t(len(data)), cPwd, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	return newCertificate(handle), nil
}

// LoadCertificateFromPem loads signing credentials from PEM-encoded certificate and private key strings.
// certPem must begin "-----BEGIN CERTIFICATE-----"; keyPem must begin
// "-----BEGIN PRIVATE KEY-----" (PKCS#8) or "-----BEGIN RSA PRIVATE KEY-----" (PKCS#1).
func LoadCertificateFromPem(certPem, keyPem string) (*Certificate, error) {
	defer lockOSThread()()
	if err := checkNoNUL(certPem, keyPem); err != nil {
		return nil, err
	}
	cCert := C.CString(certPem)
	defer C.free(unsafe.Pointer(cCert))
	cKey := C.CString(keyPem)
	defer C.free(unsafe.Pointer(cKey))
	var errorCode C.int
	handle := C.pdf_certificate_load_from_pem(cCert, cKey, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	return newCertificate(handle), nil
}

// Close releases certificate resources
func (cert *Certificate) Close() {
	cert.mu.Lock()
	defer cert.mu.Unlock()
	if cert.handle != nil {
		C.pdf_certificate_free(cert.handle)
		cert.handle = nil
	}
	runtime.SetFinalizer(cert, nil)
}

// SignPdfBytes applies a CMS/PKCS#7 detached signature to pdfData and returns
// the signed PDF as a new byte slice. The Certificate must have been loaded
// with a private key (e.g. via LoadCertificateFromPem or LoadCertificateFromBytes).
// reason and location are optional; pass empty strings to omit them.
func SignPdfBytes(pdfData []byte, cert *Certificate, reason, location string) ([]byte, error) {
	defer lockOSThread()()
	if err := checkNoNUL(reason, location); err != nil {
		return nil, err
	}
	if cert != nil {
		cert.mu.RLock()
		defer cert.mu.RUnlock()
	}
	if cert == nil || cert.handle == nil {
		return nil, ErrInternal
	}
	if len(pdfData) == 0 {
		return nil, ErrEmptyContent
	}
	var reasonPtr, locationPtr *C.char
	if reason != "" {
		cs := C.CString(reason)
		defer C.free(unsafe.Pointer(cs))
		reasonPtr = cs
	}
	if location != "" {
		cs := C.CString(location)
		defer C.free(unsafe.Pointer(cs))
		locationPtr = cs
	}
	var outLen C.size_t
	var errorCode C.int
	out := C.pdf_sign_bytes(
		(*C.uint8_t)(unsafe.Pointer(&pdfData[0])),
		C.size_t(len(pdfData)),
		cert.handle,
		reasonPtr,
		locationPtr,
		&outLen,
		&errorCode,
	)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if out == nil {
		return nil, ErrInternal
	}
	result, err := copyNativeBytes(unsafe.Pointer(out), outLen)
	C.free_bytes(unsafe.Pointer(out))
	if err != nil {
		return nil, err
	}
	return result, nil
}

// SignPdfBytesIntoField signs pdfData into its existing, empty signature
// field named fieldName (the field's fully qualified name: its ancestors'
// names and its own, joined by periods) and returns the signed PDF. The
// field's seed values (/SV) are checked against the signing and its lock
// (/Lock) is recorded in the signature. A field the document does not have,
// one that is not a signature field or one already signed is an error; the
// signature never goes into a new field instead. reason and location are
// optional; pass empty strings to omit them.
func SignPdfBytesIntoField(pdfData []byte, cert *Certificate, fieldName, reason, location string) ([]byte, error) {
	defer lockOSThread()()
	if err := checkNoNUL(fieldName, reason, location); err != nil {
		return nil, err
	}
	if cert != nil {
		cert.mu.RLock()
		defer cert.mu.RUnlock()
	}
	if cert == nil || cert.handle == nil {
		return nil, ErrInternal
	}
	if len(pdfData) == 0 {
		return nil, ErrEmptyContent
	}
	if fieldName == "" {
		return nil, ErrInvalidArgument
	}
	fieldPtr := C.CString(fieldName)
	defer C.free(unsafe.Pointer(fieldPtr))
	var reasonPtr, locationPtr *C.char
	if reason != "" {
		cs := C.CString(reason)
		defer C.free(unsafe.Pointer(cs))
		reasonPtr = cs
	}
	if location != "" {
		cs := C.CString(location)
		defer C.free(unsafe.Pointer(cs))
		locationPtr = cs
	}
	var outLen C.size_t
	var errorCode C.int
	out := C.pdf_sign_bytes_into_field(
		(*C.uint8_t)(unsafe.Pointer(&pdfData[0])),
		C.size_t(len(pdfData)),
		cert.handle,
		fieldPtr,
		reasonPtr,
		locationPtr,
		&outLen,
		&errorCode,
	)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if out == nil {
		return nil, ErrInternal
	}
	result, err := copyNativeBytes(unsafe.Pointer(out), outLen)
	C.free_bytes(unsafe.Pointer(out))
	if err != nil {
		return nil, err
	}
	return result, nil
}

// ─── PAdES LTV ───────────────────────────────────────────────────────

// PAdESLevel is the PAdES baseline level. The integer mapping
// (PAdESBB=0, PAdESBT=1, PAdESBLt=2, PAdESBLta=3) is frozen and shared
// with the C ABI and every binding — never renumber.
type PAdESLevel int32

const (
	// PAdESBB is CAdES-B-B (signed attrs incl. ESS signing-certificate-v2).
	PAdESBB PAdESLevel = 0
	// PAdESBT is B-B + an RFC 3161 signature-time-stamp unsigned attr.
	PAdESBT PAdESLevel = 1
	// PAdESBLt is B-T + a Document Security Store (DSS/VRI).
	PAdESBLt PAdESLevel = 2
	// PAdESBLta is reserved; producing it is not supported in this release.
	PAdESBLta PAdESLevel = 3
)

// RevocationMaterial is the offline B-LT validation set: DER X.509
// certificates, CRLs, and OCSP responses. Mirrors Rust
// signatures::RevocationMaterial.
type RevocationMaterial struct {
	Certs [][]byte
	CRLs  [][]byte
	OCSPs [][]byte
}

// PAdESOptions configures SignPdfBytesPAdES. TSAURL is required for
// Level >= PAdESBT (the RFC 3161 source; needs the cgo build — purego
// has no signing). Reason/Location are optional. Revocation supplies
// the B-LT DSS material.
type PAdESOptions struct {
	Level      PAdESLevel
	TSAURL     string
	Reason     string
	Location   string
	Revocation *RevocationMaterial
}

// cBlobArray copies blobs into C memory as parallel (ptrs, lens, n)
// arrays for the *_pades FFI; the returned func frees everything.
// Empty input ⇒ (nil, nil, 0, no-op).
func cBlobArray(blobs [][]byte) (**C.uint8_t, *C.size_t, C.size_t, func()) {
	if len(blobs) == 0 {
		return nil, nil, 0, func() {}
	}
	ptrs := make([]*C.uint8_t, len(blobs))
	lens := make([]C.size_t, len(blobs))
	for i, b := range blobs {
		if len(b) == 0 {
			ptrs[i] = nil
			lens[i] = 0
			continue
		}
		ptrs[i] = (*C.uint8_t)(C.CBytes(b))
		lens[i] = C.size_t(len(b))
	}
	free := func() {
		for _, p := range ptrs {
			if p != nil {
				C.free(unsafe.Pointer(p))
			}
		}
	}
	return (**C.uint8_t)(unsafe.Pointer(&ptrs[0])), (*C.size_t)(unsafe.Pointer(&lens[0])), C.size_t(len(blobs)), free
}

// SignPdfBytesPAdES signs pdfData at a PAdES baseline level and returns
// the signed PDF. The Certificate must carry a private key. PAdESBLta
// is reserved (returns an error). For PAdESBT/PAdESBLt a TSAURL is
// required.
func SignPdfBytesPAdES(pdfData []byte, cert *Certificate, opts PAdESOptions) ([]byte, error) {
	defer lockOSThread()()
	if err := checkNoNUL(opts.TSAURL, opts.Reason, opts.Location); err != nil {
		return nil, err
	}
	if cert != nil {
		cert.mu.RLock()
		defer cert.mu.RUnlock()
	}
	if cert == nil || cert.handle == nil {
		return nil, ErrInternal
	}
	if len(pdfData) == 0 {
		return nil, ErrEmptyContent
	}
	var tsaPtr, reasonPtr, locationPtr *C.char
	if opts.TSAURL != "" {
		cs := C.CString(opts.TSAURL)
		defer C.free(unsafe.Pointer(cs))
		tsaPtr = cs
	}
	if opts.Reason != "" {
		cs := C.CString(opts.Reason)
		defer C.free(unsafe.Pointer(cs))
		reasonPtr = cs
	}
	if opts.Location != "" {
		cs := C.CString(opts.Location)
		defer C.free(unsafe.Pointer(cs))
		locationPtr = cs
	}

	var certsP, crlsP, ocspsP **C.uint8_t
	var certsL, crlsL, ocspsL *C.size_t
	var nCerts, nCRLs, nOCSPs C.size_t
	if r := opts.Revocation; r != nil {
		var fc, fr, fo func()
		certsP, certsL, nCerts, fc = cBlobArray(r.Certs)
		crlsP, crlsL, nCRLs, fr = cBlobArray(r.CRLs)
		ocspsP, ocspsL, nOCSPs, fo = cBlobArray(r.OCSPs)
		defer fc()
		defer fr()
		defer fo()
	}

	var outLen C.size_t
	var errorCode C.int
	out := C.pdf_sign_bytes_pades(
		(*C.uint8_t)(unsafe.Pointer(&pdfData[0])),
		C.size_t(len(pdfData)),
		cert.handle,
		C.int32_t(opts.Level),
		tsaPtr,
		reasonPtr,
		locationPtr,
		certsP, certsL, nCerts,
		crlsP, crlsL, nCRLs,
		ocspsP, ocspsL, nOCSPs,
		&outLen,
		&errorCode,
	)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if out == nil {
		return nil, ErrInternal
	}
	result, err := copyNativeBytes(unsafe.Pointer(out), outLen)
	C.free_bytes(unsafe.Pointer(out))
	if err != nil {
		return nil, err
	}
	return result, nil
}

// SignPdfBytesPAdESOpts is identical to SignPdfBytesPAdES but routes the call
// through the #[repr(C)] PadesSignOptionsC struct variant of the FFI, which
// keeps the call surface small (5 args). Behaviour and output match
// SignPdfBytesPAdES.
func SignPdfBytesPAdESOpts(pdfData []byte, cert *Certificate, opts PAdESOptions) ([]byte, error) {
	defer lockOSThread()()
	if err := checkNoNUL(opts.TSAURL, opts.Reason, opts.Location); err != nil {
		return nil, err
	}
	if cert != nil {
		cert.mu.RLock()
		defer cert.mu.RUnlock()
	}
	if cert == nil || cert.handle == nil {
		return nil, ErrInternal
	}
	if len(pdfData) == 0 {
		return nil, ErrEmptyContent
	}
	var tsaPtr, reasonPtr, locationPtr *C.char
	if opts.TSAURL != "" {
		cs := C.CString(opts.TSAURL)
		defer C.free(unsafe.Pointer(cs))
		tsaPtr = cs
	}
	if opts.Reason != "" {
		cs := C.CString(opts.Reason)
		defer C.free(unsafe.Pointer(cs))
		reasonPtr = cs
	}
	if opts.Location != "" {
		cs := C.CString(opts.Location)
		defer C.free(unsafe.Pointer(cs))
		locationPtr = cs
	}

	var certsP, crlsP, ocspsP **C.uint8_t
	var certsL, crlsL, ocspsL *C.size_t
	var nCerts, nCRLs, nOCSPs C.size_t
	if r := opts.Revocation; r != nil {
		var fc, fr, fo func()
		certsP, certsL, nCerts, fc = cBlobArray(r.Certs)
		crlsP, crlsL, nCRLs, fr = cBlobArray(r.CRLs)
		ocspsP, ocspsL, nOCSPs, fo = cBlobArray(r.OCSPs)
		defer fc()
		defer fr()
		defer fo()
	}

	copts := C.PadesSignOptionsC{
		certificate_handle: cert.handle,
		certs:              certsP,
		cert_lens:          certsL,
		n_certs:            nCerts,
		crls:               crlsP,
		crl_lens:           crlsL,
		n_crls:             nCRLs,
		ocsps:              ocspsP,
		ocsp_lens:          ocspsL,
		n_ocsps:            nOCSPs,
		tsa_url:            tsaPtr,
		reason:             reasonPtr,
		location:           locationPtr,
		level:              C.int32_t(opts.Level),
	}

	var outLen C.size_t
	var errorCode C.int
	out := C.pdf_sign_bytes_pades_opts(
		(*C.uint8_t)(unsafe.Pointer(&pdfData[0])),
		C.size_t(len(pdfData)),
		&copts,
		&outLen,
		&errorCode,
	)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if out == nil {
		return nil, ErrInternal
	}
	result, err := copyNativeBytes(unsafe.Pointer(out), outLen)
	C.free_bytes(unsafe.Pointer(out))
	if err != nil {
		return nil, err
	}
	return result, nil
}

// PAdESLevel classifies this signature from its CMS attributes alone
// (PAdESBB vs PAdESBT). PAdESBLt additionally needs the document /DSS —
// read it via (*PdfDocument).DSS and re-classify there.
func (s *Signature) PAdESLevel() (PAdESLevel, error) {
	if s != nil {
		s.mu.RLock()
		defer s.mu.RUnlock()
	}
	defer lockOSThread()()
	if s == nil || s.handle == nil {
		return PAdESBB, ErrInternal
	}
	var errorCode C.int
	lvl := C.pdf_signature_get_pades_level(s.handle, &errorCode)
	if errorCode != 0 {
		return PAdESBB, ffiError(errorCode)
	}
	return PAdESLevel(lvl), nil
}

// DSS is a parsed Document Security Store (/DSS, ISO 32000-2 §12.8.4.3).
type DSS struct {
	// Certs/CRLs/OCSPs are the document-level DER blobs; VRICount is
	// the number of per-signature /VRI entries.
	Certs    [][]byte
	CRLs     [][]byte
	OCSPs    [][]byte
	VRICount int
}

// DSS reads the document's Document Security Store, or nil if the PDF
// has no /DSS (not an error). Mirrors Rust signatures::read_dss.
func (doc *PdfDocument) DSS() (*DSS, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return nil, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	h := C.pdf_document_get_dss(doc.handle, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	if h == nil {
		return nil, nil // no DSS present
	}
	defer C.pdf_dss_free(h)

	read := func(
		count func(unsafe.Pointer) C.int32_t,
		get func(unsafe.Pointer, C.int32_t, *C.size_t, *C.int) *C.uint8_t,
	) ([][]byte, error) {
		n := int(count(h))
		if n <= 0 {
			return nil, nil
		}
		blobs := make([][]byte, 0, n)
		for i := 0; i < n; i++ {
			var l C.size_t
			var ec C.int
			p := get(h, C.int32_t(i), &l, &ec)
			if ec != 0 {
				return nil, ffiError(ec)
			}
			if p == nil {
				continue
			}
			blob, err := copyNativeBytes(unsafe.Pointer(p), l)
			C.free_bytes(unsafe.Pointer(p))
			if err != nil {
				return nil, err
			}
			blobs = append(blobs, blob)
		}
		return blobs, nil
	}

	certs, err := read(
		func(d unsafe.Pointer) C.int32_t { return C.pdf_dss_cert_count(d) },
		func(d unsafe.Pointer, i C.int32_t, l *C.size_t, ec *C.int) *C.uint8_t {
			return C.pdf_dss_get_cert(d, i, l, ec)
		})
	if err != nil {
		return nil, err
	}
	crls, err := read(
		func(d unsafe.Pointer) C.int32_t { return C.pdf_dss_crl_count(d) },
		func(d unsafe.Pointer, i C.int32_t, l *C.size_t, ec *C.int) *C.uint8_t {
			return C.pdf_dss_get_crl(d, i, l, ec)
		})
	if err != nil {
		return nil, err
	}
	ocsps, err := read(
		func(d unsafe.Pointer) C.int32_t { return C.pdf_dss_ocsp_count(d) },
		func(d unsafe.Pointer, i C.int32_t, l *C.size_t, ec *C.int) *C.uint8_t {
			return C.pdf_dss_get_ocsp(d, i, l, ec)
		})
	if err != nil {
		return nil, err
	}
	return &DSS{
		Certs:    certs,
		CRLs:     crls,
		OCSPs:    ocsps,
		VRICount: int(C.pdf_dss_vri_count(h)),
	}, nil
}

// HasDocumentTimestamp reports whether the document carries a
// document-scoped RFC 3161 /DocTimeStamp archival timestamp
// (PAdES-B-LTA, ISO 32000-2:2020 §12.8.5). This is the document-level
// reader signal; (*Signature).PAdESLevel is signature-scoped and tops
// out at B-LT by design.
func (doc *PdfDocument) HasDocumentTimestamp() (bool, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return false, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	r := C.pdf_document_has_timestamp(doc.handle, &errorCode)
	if errorCode != 0 {
		return false, ffiError(errorCode)
	}
	return r == 1, nil
}

// certReadString is the shared body for Subject / Issuer / Serial — each FFI
// call returns a `*C.char` that must be copied to Go memory and freed.
func (cert *Certificate) certReadString(fn func(unsafe.Pointer, *C.int) *C.char) (string, error) {
	defer lockOSThread()()
	cert.mu.RLock()
	defer cert.mu.RUnlock()
	if cert.handle == nil {
		return "", ErrInternal
	}
	var errorCode C.int
	cStr := fn(cert.handle, &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	if cStr == nil {
		return "", nil
	}
	defer C.free_string(cStr)
	return C.GoString(cStr), nil
}

// Subject returns the certificate's subject distinguished name (e.g.
// "CN=Example Corp, O=Example, C=US"). Returns an error if the certificate
// has been closed or the native call fails.
func (cert *Certificate) Subject() (string, error) {
	return cert.certReadString(func(h unsafe.Pointer, ec *C.int) *C.char {
		return C.pdf_certificate_get_subject(h, ec)
	})
}

// Issuer returns the issuer distinguished name — the DN of the CA that
// signed this certificate (self-signed certs have Issuer == Subject).
func (cert *Certificate) Issuer() (string, error) {
	return cert.certReadString(func(h unsafe.Pointer, ec *C.int) *C.char {
		return C.pdf_certificate_get_issuer(h, ec)
	})
}

// Serial returns the certificate's serial number as a hex-encoded string.
func (cert *Certificate) Serial() (string, error) {
	return cert.certReadString(func(h unsafe.Pointer, ec *C.int) *C.char {
		return C.pdf_certificate_get_serial(h, ec)
	})
}

// Validity returns the certificate's notBefore and notAfter times as Unix
// epoch seconds, wrapped in time.Time. Callers comparing against time.Now()
// get "is this cert currently time-valid" — IsValid() does that check.
func (cert *Certificate) Validity() (notBefore, notAfter time.Time, err error) {
	defer lockOSThread()()
	cert.mu.RLock()
	defer cert.mu.RUnlock()
	if cert.handle == nil {
		return time.Time{}, time.Time{}, ErrInternal
	}
	var nb, na C.int64_t
	var errorCode C.int
	C.pdf_certificate_get_validity(cert.handle, &nb, &na, &errorCode)
	if errorCode != 0 {
		return time.Time{}, time.Time{}, ffiError(errorCode)
	}
	return time.Unix(int64(nb), 0).UTC(), time.Unix(int64(na), 0).UTC(), nil
}

// IsValid reports whether the certificate is currently within its validity
// window (notBefore ≤ now ≤ notAfter). It does NOT verify the signature
// chain, trust-root, or revocation — this is a time-window check only.
func (cert *Certificate) IsValid() (bool, error) {
	defer lockOSThread()()
	cert.mu.RLock()
	defer cert.mu.RUnlock()
	if cert.handle == nil {
		return false, ErrInternal
	}
	var errorCode C.int
	rc := C.pdf_certificate_is_valid(cert.handle, &errorCode)
	if errorCode != 0 {
		return false, ffiError(errorCode)
	}
	return rc != 0, nil
}

// SignatureInfo holds extracted signature information
type SignatureInfo struct {
	handle     unsafe.Pointer
	SignerName string
	Reason     string
	Location   string
}

// Close releases signature info resources
func (sig *SignatureInfo) Close() {
	if sig.handle != nil {
		C.pdf_signature_free(sig.handle)
		sig.handle = nil
	}
}

// Signature is a live handle to an existing PDF digital signature
// returned by PdfDocument.Signatures. Close() must be called to
// release the underlying native handle. Verify() and VerifyDetached()
// check the signature cryptographically; they return
// ErrUnsupportedFeature when the library cannot reach a verdict for the
// signer's algorithm.
type Signature struct {
	// Calls hold mu shared while they use the handle; Close holds it
	// exclusively, so a close never frees a handle a call is still using.
	mu     sync.RWMutex
	handle unsafe.Pointer
}

// newSignature wraps a handle the library returned; one that is never closed is
// freed when collected.
func newSignature(h unsafe.Pointer) *Signature {
	x := &Signature{handle: h}
	runtime.SetFinalizer(x, (*Signature).Close)
	return x
}

// Sign signs the document with cert, which must carry a private key. The
// signed file replaces the document's source bytes: read it with SourceBytes.
func (doc *PdfDocument) Sign(cert *Certificate, reason, location string) error {
	if err := checkNoNUL(reason, location); err != nil {
		return err
	}
	if cert != nil {
		cert.mu.RLock()
		defer cert.mu.RUnlock()
	}
	if cert == nil || cert.handle == nil {
		return fmt.Errorf("pdf_oxide: certificate is nil or closed: %w", ErrInvalidArgument)
	}
	defer lockOSThread()()
	if err := doc.acquireWrite(); err != nil {
		return err
	}
	defer doc.mu.Unlock()
	cReason := C.CString(reason)
	defer C.free(unsafe.Pointer(cReason))
	cLocation := C.CString(location)
	defer C.free(unsafe.Pointer(cLocation))
	var errorCode C.int
	C.pdf_document_sign(doc.handle, cert.handle, cReason, cLocation, &errorCode)
	if errorCode != 0 {
		return ffiError(errorCode)
	}
	return nil
}

// VerifyAllSignatures checks every signature in the document together, with
// the checks that need no trust store (no certificate chain is validated).
func (doc *PdfDocument) VerifyAllSignatures() (SignatureVerdict, error) {
	defer lockOSThread()()
	if err := doc.acquireRead(); err != nil {
		return SignaturesAbsent, err
	}
	defer doc.mu.RUnlock()
	var errorCode C.int
	rc := C.pdf_document_verify_all_signatures(doc.handle, &errorCode)
	if errorCode != 0 {
		return SignaturesAbsent, ffiError(errorCode)
	}
	return signatureVerdictFromCode(int(rc))
}

// SignatureCount returns the number of existing digital signatures in
// the document. Returns 0 when the PDF has no AcroForm or no signed
// signature fields (not an error).
func (doc *PdfDocument) SignatureCount() (int, error) {
	defer lockOSThread()()
	if err := doc.acquireWrite(); err != nil {
		return 0, err
	}
	defer doc.mu.Unlock()
	var errorCode C.int
	n := C.pdf_document_get_signature_count(doc.handle, &errorCode)
	if errorCode != 0 {
		return 0, ffiError(errorCode)
	}
	return int(n), nil
}

// Signatures returns a snapshot of every signature currently on the
// document. Each Signature must be Close()d by the caller.
func (doc *PdfDocument) Signatures() ([]*Signature, error) {
	defer lockOSThread()()
	if err := doc.acquireWrite(); err != nil {
		return nil, err
	}
	defer doc.mu.Unlock()
	var errorCode C.int
	n := C.pdf_document_get_signature_count(doc.handle, &errorCode)
	if errorCode != 0 {
		return nil, ffiError(errorCode)
	}
	out := make([]*Signature, 0, n)
	for i := C.int32_t(0); i < n; i++ {
		var e C.int
		h := C.pdf_document_get_signature(doc.handle, i, &e)
		if e != 0 {
			for _, s := range out {
				s.Close()
			}
			return nil, ffiError(e)
		}
		if h == nil {
			for _, s := range out {
				s.Close()
			}
			return nil, fmt.Errorf("pdf_oxide: pdf_document_get_signature(%d) returned null", i)
		}
		out = append(out, newSignature(h))
	}
	return out, nil
}

// SignerName returns the /Name entry on the signature dictionary, or
// an empty string if absent.
func (s *Signature) SignerName() (string, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return sigReadString(s.handle, func(h unsafe.Pointer, e *C.int) *C.char {
		return C.pdf_signature_get_signer_name(h, e)
	})
}

// Reason returns the /Reason entry on the signature dictionary, or an
// empty string if absent.
func (s *Signature) Reason() (string, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return sigReadString(s.handle, func(h unsafe.Pointer, e *C.int) *C.char {
		return C.pdf_signature_get_signing_reason(h, e)
	})
}

// Location returns the /Location entry on the signature dictionary, or
// an empty string if absent.
func (s *Signature) Location() (string, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return sigReadString(s.handle, func(h unsafe.Pointer, e *C.int) *C.char {
		return C.pdf_signature_get_signing_location(h, e)
	})
}

// SigningTime returns the signing time parsed from the /M entry as a
// Unix epoch. Returns 0 when the /M entry is absent or unparseable.
func (s *Signature) SigningTime() (int64, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	defer lockOSThread()()
	if s.handle == nil {
		return 0, ErrDocumentClosed
	}
	var e C.int
	t := C.pdf_signature_get_signing_time(s.handle, &e)
	if e != 0 {
		return 0, ffiError(e)
	}
	return int64(t), nil
}

// Verify runs the RFC 5652 §5.4 signer-attributes crypto check against
// the certificate embedded in the signature's CMS blob. It covers RSA
// PKCS#1 v1.5 over SHA-1 / SHA-256 / SHA-384 / SHA-512, RSA-PSS over
// SHA-256 / SHA-384 / SHA-512, and ECDSA on P-256 and P-384 with
// SHA-256, SHA-384 or SHA-512.
//
// A true return proves the signer held the private key matching the
// embedded certificate and that the signed-attribute bundle is
// authentic. It does NOT verify the messageDigest attribute against
// the document's byte-range content hash — call VerifyDetached for
// that end-to-end check.
//
// Returns ErrUnsupportedFeature when the verdict cannot be reached: an
// unknown digest OID, SHA-1 with RSA-PSS, RSA-PSS with a salt length other than the
// digest's or a different mask hash, an ECDSA curve other than
// P-256 or P-384, a signer without a certificate, or a CMS blob missing
// signed_attrs.
func (s *Signature) Verify() (bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	defer lockOSThread()()
	if s.handle == nil {
		return false, ErrDocumentClosed
	}
	var e C.int
	r := C.pdf_signature_verify(s.handle, &e)
	if e != 0 {
		return false, ffiError(e)
	}
	return r == 1, nil
}

// VerifyDetached runs both the signer-attributes crypto check (as in
// Verify: RSA PKCS#1 v1.5, RSA-PSS or ECDSA) AND the RFC 5652 §11.2
// messageDigest attribute check
// against the portion of pdfData that this signature covers (extracted
// via the signature's /ByteRange).
//
// pdfData must be the full PDF file. A true result proves the signer
// is authentic AND the document bytes under the ByteRange have not
// been altered since signing. A false result means either the signer
// check failed (wrong key / tampered attributes) or the content was
// modified.
//
// Returns ErrUnsupportedFeature when the verdict cannot be reached: an
// unknown digest OID, SHA-1 with RSA-PSS, RSA-PSS with a salt length other than the
// digest's or a different mask hash, an ECDSA curve other than
// P-256 or P-384, a signer without a certificate, or a CMS blob missing
// signed_attrs / messageDigest. A signature with no /Contents is unknown
// too, and a CMS blob that does not parse is an invalid-argument error.
//
// A file that was updated after it was signed (an appended revision) is
// reported as false, like altered signed bytes: the signature is intact
// for the revision it signed, but this call does not vouch for the file
// it was given.
func (s *Signature) VerifyDetached(pdfData []byte) (bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	defer lockOSThread()()
	if s.handle == nil {
		return false, ErrDocumentClosed
	}
	var e C.int
	var dataPtr *C.uchar
	if len(pdfData) > 0 {
		dataPtr = (*C.uchar)(unsafe.Pointer(&pdfData[0]))
	}
	r := C.pdf_signature_verify_detached(
		s.handle,
		dataPtr,
		C.size_t(len(pdfData)),
		&e,
	)
	if e != 0 {
		return false, ffiError(e)
	}
	return r == 1, nil
}

// Close releases the underlying native signature handle. Safe to call
// more than once.
func (s *Signature) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle != nil {
		C.pdf_signature_free(s.handle)
		s.handle = nil
	}
	runtime.SetFinalizer(s, nil)
}

// TimestampHashAlgorithm matches the Rust `HashAlgorithm` enum / FFI
// contract: 1=SHA-1, 2=SHA-256, 3=SHA-384, 4=SHA-512, 0=Unknown.
type TimestampHashAlgorithm int32

// TimestampHashAlgorithm constants mirror the Rust `HashAlgorithm` enum /
// FFI contract. Use these when creating or inspecting a Timestamp.
const (
	TimestampHashUnknown TimestampHashAlgorithm = 0
	TimestampHashSha1    TimestampHashAlgorithm = 1
	TimestampHashSha256  TimestampHashAlgorithm = 2
	TimestampHashSha384  TimestampHashAlgorithm = 3
	TimestampHashSha512  TimestampHashAlgorithm = 4
)

// Timestamp is an RFC 3161 timestamp parsed from a DER TimeStampToken
// or a bare TSTInfo. Close() must be called to release the native
// handle.
type Timestamp struct {
	// Calls hold mu shared while they use the handle; Close holds it
	// exclusively, so a close never frees a handle a call is still using.
	mu     sync.RWMutex
	handle unsafe.Pointer
}

// newTimestamp wraps a handle the library returned; one that is never closed is
// freed when collected.
func newTimestamp(h unsafe.Pointer) *Timestamp {
	x := &Timestamp{handle: h}
	runtime.SetFinalizer(x, (*Timestamp).Close)
	return x
}

// ParseTimestamp parses a DER-encoded RFC 3161 TimeStampToken (or a
// bare TSTInfo SEQUENCE) into a Timestamp.
func ParseTimestamp(data []byte) (*Timestamp, error) {
	defer lockOSThread()()
	if len(data) == 0 {
		return nil, fmt.Errorf("pdf_oxide: timestamp data is empty: %w", ErrEmptyContent)
	}
	var e C.int
	h := C.pdf_timestamp_parse((*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(len(data)), &e)
	if e != 0 {
		return nil, ffiError(e)
	}
	if h == nil {
		return nil, fmt.Errorf("pdf_oxide: pdf_timestamp_parse returned null")
	}
	return newTimestamp(h), nil
}

// Time returns the generation time of the timestamp as a Unix epoch.
func (t *Timestamp) Time() (int64, error) {
	t.mu.RLock()
	defer t.mu.RUnlock()
	defer lockOSThread()()
	if t.handle == nil {
		return 0, ErrDocumentClosed
	}
	var e C.int
	ts := C.pdf_timestamp_get_time(t.handle, &e)
	if e != 0 {
		return 0, ffiError(e)
	}
	return int64(ts), nil
}

// Serial returns the serial number as a hex string (no 0x prefix).
func (t *Timestamp) Serial() (string, error) {
	t.mu.RLock()
	defer t.mu.RUnlock()
	return sigReadString(t.handle, func(h unsafe.Pointer, e *C.int) *C.char {
		return C.pdf_timestamp_get_serial(h, e)
	})
}

// PolicyOid returns the TSA policy OID in dotted-decimal form.
func (t *Timestamp) PolicyOid() (string, error) {
	t.mu.RLock()
	defer t.mu.RUnlock()
	return sigReadString(t.handle, func(h unsafe.Pointer, e *C.int) *C.char {
		return C.pdf_timestamp_get_policy_oid(h, e)
	})
}

// TsaName returns the TSA name declared in the TSTInfo, or "" if
// absent.
func (t *Timestamp) TsaName() (string, error) {
	t.mu.RLock()
	defer t.mu.RUnlock()
	return sigReadString(t.handle, func(h unsafe.Pointer, e *C.int) *C.char {
		return C.pdf_timestamp_get_tsa_name(h, e)
	})
}

// HashAlgorithm returns the hash algorithm of the message imprint.
func (t *Timestamp) HashAlgorithm() (TimestampHashAlgorithm, error) {
	t.mu.RLock()
	defer t.mu.RUnlock()
	defer lockOSThread()()
	if t.handle == nil {
		return TimestampHashUnknown, ErrDocumentClosed
	}
	var e C.int
	code := C.pdf_timestamp_get_hash_algorithm(t.handle, &e)
	if e != 0 {
		return TimestampHashUnknown, ffiError(e)
	}
	return TimestampHashAlgorithm(int32(code)), nil
}

// MessageImprint returns the raw message-imprint hash bytes.
func (t *Timestamp) MessageImprint() ([]byte, error) {
	t.mu.RLock()
	defer t.mu.RUnlock()
	defer lockOSThread()()
	if t.handle == nil {
		return nil, ErrDocumentClosed
	}
	var e C.int
	var outLen C.size_t
	p := C.pdf_timestamp_get_message_imprint(t.handle, &outLen, &e)
	if e != 0 {
		return nil, ffiError(e)
	}
	if p == nil || outLen == 0 {
		return nil, nil
	}
	return copyNativeBytes(unsafe.Pointer(p), outLen)
}

// Verify cryptographically verifies the timestamp token: the TSA's
// signature (RSA PKCS#1 v1.5, RSA-PSS or ECDSA, as for a document
// signature) and the token's messageDigest. It returns false when a check
// fails (a tampered token or the wrong key) and ErrUnsupportedFeature for
// a bare TSTInfo with no CMS wrapper, a token whose signed content is not
// a TSTInfo, or a signer algorithm the library cannot judge.
func (t *Timestamp) Verify() (bool, error) {
	t.mu.RLock()
	defer t.mu.RUnlock()
	defer lockOSThread()()
	if t.handle == nil {
		return false, ErrDocumentClosed
	}
	var e C.int
	ok := C.pdf_timestamp_verify(t.handle, &e)
	if e != 0 {
		return false, ffiError(e)
	}
	return bool(ok), nil
}

// Close releases the native timestamp handle. Safe to call more than
// once.
func (t *Timestamp) Close() {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.handle != nil {
		C.pdf_timestamp_free(t.handle)
		t.handle = nil
	}
	runtime.SetFinalizer(t, nil)
}

// TsaClientOptions configures a TsaClient. Only Url is required;
// everything else mirrors the Rust-core TsaClientConfig defaults.
type TsaClientOptions struct {
	URL            string
	Username       string // optional
	Password       string // optional
	TimeoutSeconds int32  // 0 falls back to 30s
	HashAlgorithm  TimestampHashAlgorithm
	UseNonce       bool
	CertReq        bool
}

// NewTsaClientOptions returns options with Rust-core-matching defaults.
func NewTsaClientOptions(url string) TsaClientOptions {
	return TsaClientOptions{
		URL:            url,
		TimeoutSeconds: 30,
		HashAlgorithm:  TimestampHashSha256,
		UseNonce:       true,
		CertReq:        true,
	}
}

// TsaClient is an RFC 3161 TSA HTTP client.
// Only linked when pdf_oxide was built with the `tsa-client` Rust-core
// feature; otherwise the FFI entry returns ErrUnsupportedFeature.
type TsaClient struct {
	mu     sync.RWMutex // calls hold it shared while they use the handle; Close holds it exclusively
	handle unsafe.Pointer
}

// newTsaClient wraps a handle the library returned; one that is never closed is
// freed when collected.
func newTsaClient(h unsafe.Pointer) *TsaClient {
	x := &TsaClient{handle: h}
	runtime.SetFinalizer(x, (*TsaClient).Close)
	return x
}

// NewTsaClient builds a TSA client. Network is not touched until
// RequestTimestamp / RequestTimestampHash is called.
func NewTsaClient(opts TsaClientOptions) (*TsaClient, error) {
	defer lockOSThread()()
	if err := checkNoNUL(opts.URL, opts.Username, opts.Password); err != nil {
		return nil, err
	}
	if opts.URL == "" {
		return nil, fmt.Errorf("pdf_oxide: TSA url must not be empty")
	}
	cURL := C.CString(opts.URL)
	defer C.free(unsafe.Pointer(cURL))
	cUser := C.CString(opts.Username)
	defer C.free(unsafe.Pointer(cUser))
	cPass := C.CString(opts.Password)
	defer C.free(unsafe.Pointer(cPass))
	var e C.int
	h := C.pdf_tsa_client_create(
		cURL, cUser, cPass,
		C.int32_t(opts.TimeoutSeconds),
		C.int32_t(opts.HashAlgorithm),
		C.bool(opts.UseNonce),
		C.bool(opts.CertReq),
		&e,
	)
	if e != 0 {
		return nil, ffiError(e)
	}
	if h == nil {
		return nil, fmt.Errorf("pdf_oxide: pdf_tsa_client_create returned null")
	}
	return newTsaClient(h), nil
}

// RequestTimestamp hashes data with the configured algorithm and
// requests a timestamp for the digest.
func (c *TsaClient) RequestTimestamp(data []byte) (*Timestamp, error) {
	defer lockOSThread()()
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.handle == nil {
		return nil, ErrDocumentClosed
	}
	var e C.int
	var dataPtr *C.uint8_t
	if len(data) > 0 {
		dataPtr = (*C.uint8_t)(unsafe.Pointer(&data[0]))
	}
	h := C.pdf_tsa_request_timestamp(c.handle, dataPtr, C.size_t(len(data)), &e)
	if e != 0 {
		return nil, ffiError(e)
	}
	if h == nil {
		return nil, fmt.Errorf("pdf_oxide: pdf_tsa_request_timestamp returned null")
	}
	return newTimestamp(h), nil
}

// RequestTimestampHash requests a timestamp for a pre-computed hash.
func (c *TsaClient) RequestTimestampHash(hash []byte, algo TimestampHashAlgorithm) (*Timestamp, error) {
	defer lockOSThread()()
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.handle == nil {
		return nil, ErrDocumentClosed
	}
	var e C.int
	var hashPtr *C.uint8_t
	if len(hash) > 0 {
		hashPtr = (*C.uint8_t)(unsafe.Pointer(&hash[0]))
	}
	h := C.pdf_tsa_request_timestamp_hash(
		c.handle, hashPtr, C.size_t(len(hash)), C.int32_t(algo), &e,
	)
	if e != 0 {
		return nil, ffiError(e)
	}
	if h == nil {
		return nil, fmt.Errorf("pdf_oxide: pdf_tsa_request_timestamp_hash returned null")
	}
	return newTimestamp(h), nil
}

// Close releases the client handle. Safe to call more than once.
func (c *TsaClient) Close() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.handle != nil {
		C.pdf_tsa_client_free(c.handle)
		c.handle = nil
	}
	runtime.SetFinalizer(c, nil)
}

func sigReadString(h unsafe.Pointer, fn func(unsafe.Pointer, *C.int) *C.char) (string, error) {
	defer lockOSThread()()
	if h == nil {
		return "", ErrDocumentClosed
	}
	var e C.int
	p := fn(h, &e)
	if e != 0 {
		return "", ffiError(e)
	}
	if p == nil {
		return "", nil
	}
	defer C.free_string(p)
	return C.GoString(p), nil
}

// ================================================================
// io.Reader support
// ================================================================

// OpenReader opens a PDF document from an io.Reader by reading all bytes.
// This is the idiomatic Go way to load PDFs from HTTP responses, archives,
// or any other stream source without writing to a temporary file.
func OpenReader(r io.Reader) (*PdfDocument, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("failed to read PDF data: %w", err)
	}
	return OpenFromBytes(data)
}

// ================================================================
// Logging — LogLevel type and constants live in types.go (tag-free)
// so both backends share them.
// ================================================================

// SetLogLevel sets the global log level for the pdf_oxide library.
// Use the LogLevel constants (LogOff, LogError, LogWarn, LogInfo, LogDebug, LogTrace).
func SetLogLevel(level LogLevel) {
	C.pdf_oxide_set_log_level(C.int(level))
}

// GetLogLevel returns the current log level of the pdf_oxide library.
func GetLogLevel() LogLevel {
	return LogLevel(C.pdf_oxide_get_log_level())
}

// SetMaxOpsPerStream sets the global cap on the number of content-stream
// operators processed per page (a guard against pathological streams) and
// returns the previous limit. There is no error channel.
func SetMaxOpsPerStream(limit int64) int64 {
	return int64(C.pdf_oxide_set_max_ops_per_stream(C.int64_t(limit)))
}

// SetPreserveUnmappedGlyphs toggles whether glyphs with no Unicode mapping
// are preserved in extracted text. Pass a non-zero value to enable; returns
// the previous setting. There is no error channel.
func SetPreserveUnmappedGlyphs(preserve int) int {
	return int(C.pdf_oxide_set_preserve_unmapped_glyphs(C.int32_t(preserve)))
}

// ================================================================
// OCR model provisioning
// ================================================================

// PrefetchModels downloads the shared OCR detector plus the
// recognition model and dictionary for each requested language code
// (e.g. "english", "chinese", "arabic") into the model cache dir
// ($PDF_OXIDE_MODEL_DIR / the platform cache) and returns that dir.
// No languages → English. Unknown codes are skipped. Idempotent.
// Actual download requires the native lib built with the ocr feature;
// without it the cache dir is still created (no fetch) — query
// PrefetchAvailable.
func PrefetchModels(langs ...string) (string, error) {
	defer lockOSThread()()
	if err := checkNoNUL(langs...); err != nil {
		return "", err
	}
	cCsv := C.CString(strings.Join(langs, ","))
	defer C.free(unsafe.Pointer(cCsv))
	var errorCode C.int
	c := C.pdf_oxide_prefetch_models(cCsv, &errorCode)
	if errorCode != 0 {
		return "", ffiError(errorCode)
	}
	if c == nil {
		return "", ErrInternal
	}
	s := C.GoString(c)
	C.free_string(c)
	return s, nil
}

// ModelManifest returns the air-gapped OCR model manifest as JSON
// (detector + every supported language's cache filenames and source
// URLs). Never errors.
func ModelManifest() string {
	cstr := C.pdf_oxide_model_manifest()
	if cstr == nil {
		return ""
	}
	defer C.free_string(cstr)
	return C.GoString(cstr)
}

// PrefetchAvailable reports whether this build can actually download
// models (compiled with the ocr feature). When false, PrefetchModels
// only creates the cache dir (no fetch).
func PrefetchAvailable() bool {
	return C.pdf_oxide_prefetch_available() != 0
}

// ================================================================
// Crypto provider
// ================================================================

// ErrFipsNotCompiled is returned by UseFipsCryptoProvider when the
// native pdf_oxide library was built without the fips feature.
var ErrFipsNotCompiled = errors.New("FIPS provider not compiled in; rebuild native lib with --features fips")

// ErrCryptoProviderAlreadySet is returned by UseFipsCryptoProvider
// when a cryptographic provider has already been installed for the
// process. The set-once policy is intentional — see
// docs/CRYPTO_PROVIDERS.md.
var ErrCryptoProviderAlreadySet = errors.New("cryptographic provider already installed")

// ActiveCryptoProvider returns the name of the currently active
// cryptographic provider — "rust-crypto" for the default permissive
// provider, or "aws-lc-rs" once UseFipsCryptoProvider has been
// called.
func ActiveCryptoProvider() string {
	cstr := C.pdf_oxide_crypto_active_provider()
	if cstr == nil {
		return "unknown"
	}
	defer C.free_string(cstr)
	return C.GoString(cstr)
}

// IsFipsCryptoAvailable reports whether the FIPS-validated aws-lc-rs
// provider was compiled into the native library. Build the lib with
// --features fips to enable.
func IsFipsCryptoAvailable() bool {
	return C.pdf_oxide_crypto_fips_available() != 0
}

// UseFipsCryptoProvider installs the FIPS-validated aws-lc-rs
// provider as the process-wide active cryptographic backend. Must
// be called before any PDF operation that uses crypto.
func UseFipsCryptoProvider() error {
	switch C.pdf_oxide_crypto_use_fips() {
	case 0:
		return nil
	case 1:
		return ErrFipsNotCompiled
	case 2:
		return ErrCryptoProviderAlreadySet
	default:
		return fmt.Errorf("pdf_oxide_crypto_use_fips returned unknown error code")
	}
}

// SetCryptoPolicy installs the process-wide runtime crypto-governance
// policy from its grammar string, e.g. "strict",
// "fips-strict", or "compat;deny:rc4@write". Set-once; treat any
// error as fatal (the policy is not installed on failure).
func SetCryptoPolicy(spec string) error {
	if err := checkNoNUL(spec); err != nil {
		return ErrCryptoPolicyInvalidArg
	}
	cSpec := C.CString(spec)
	defer C.free(unsafe.Pointer(cSpec))
	switch C.pdf_oxide_crypto_set_policy(cSpec) {
	case 0:
		return nil
	case 1:
		return ErrCryptoPolicyInvalidArg
	case 2:
		return ErrCryptoPolicyParse
	case 3:
		return ErrCryptoPolicyAlreadySet
	default:
		return fmt.Errorf("pdf_oxide_crypto_set_policy returned unknown error code")
	}
}

// CryptoPolicy returns the active crypto policy as its canonical
// grammar string (e.g. "compat", "strict;deny:md5@write").
func CryptoPolicy() string {
	cstr := C.pdf_oxide_crypto_policy()
	if cstr == nil {
		return "compat"
	}
	defer C.free_string(cstr)
	return C.GoString(cstr)
}

// CryptoInventory returns the cryptographic algorithm tokens
// exercised so far this process (governance report); empty slice
// when nothing has been exercised.
func CryptoInventory() []string {
	cstr := C.pdf_oxide_crypto_inventory()
	if cstr == nil {
		return nil
	}
	defer C.free_string(cstr)
	joined := C.GoString(cstr)
	if joined == "" {
		return nil
	}
	return strings.Split(joined, ",")
}

// CryptoCBOM returns a CycloneDX 1.6 Cryptographic Bill of Materials
// (JSON) of the algorithms exercised so far this process (Phase F).
func CryptoCBOM() string {
	cstr := C.pdf_oxide_crypto_cbom()
	if cstr == nil {
		return ""
	}
	defer C.free_string(cstr)
	return C.GoString(cstr)
}

// ================================================================
// Page — a lightweight handle for a single page of a PdfDocument.
// ================================================================

// Page represents a single page of a PdfDocument.
// All methods dispatch to the parent document.
type Page struct {
	doc   *PdfDocument
	Index int
}

// Page returns a handle to the page at the given zero-based index.
func (doc *PdfDocument) Page(index int) (*Page, error) {
	count, err := doc.PageCount()
	if err != nil {
		return nil, err
	}
	if index < 0 || index >= count {
		return nil, fmt.Errorf("page index %d out of range [0, %d)", index, count)
	}
	return &Page{doc: doc, Index: index}, nil
}

// Pages returns all pages as a slice. Enables range loops.
func (doc *PdfDocument) Pages() ([]*Page, error) {
	count, err := doc.PageCount()
	if err != nil {
		return nil, err
	}
	pages := make([]*Page, count)
	for i := 0; i < count; i++ {
		pages[i] = &Page{doc: doc, Index: i}
	}
	return pages, nil
}

// Text extracts plain text from the page. Wrapper around PdfDocument.ExtractText.
func (p *Page) Text() (string, error) { return p.doc.ExtractText(p.Index) }

// Markdown renders the page as Markdown.
func (p *Page) Markdown() (string, error) { return p.doc.ToMarkdown(p.Index) }

// Html renders the page as HTML.
func (p *Page) Html() (string, error) { return p.doc.ToHtml(p.Index) }

// PlainText returns the page's stripped plain-text form.
func (p *Page) PlainText() (string, error) { return p.doc.ToPlainText(p.Index) }

// Chars returns the individual character records for the page.
func (p *Page) Chars() ([]Char, error) { return p.doc.ExtractChars(p.Index) }

// Words returns word-level records for the page.
func (p *Page) Words() ([]Word, error) { return p.doc.ExtractWords(p.Index) }

// Lines returns text-line records for the page.
func (p *Page) Lines() ([]TextLine, error) { return p.doc.ExtractTextLines(p.Index) }

// Tables returns detected tables on the page.
func (p *Page) Tables() ([]Table, error) { return p.doc.ExtractTables(p.Index) }

// Images returns embedded images on the page.
func (p *Page) Images() ([]Image, error) { return p.doc.Images(p.Index) }

// Paths returns vector paths on the page.
func (p *Page) Paths() ([]Path, error) { return p.doc.ExtractPaths(p.Index) }

// Fonts returns the fonts referenced by the page.
func (p *Page) Fonts() ([]Font, error) { return p.doc.Fonts(p.Index) }

// Annotations returns the page's annotations.
func (p *Page) Annotations() ([]Annotation, error) { return p.doc.Annotations(p.Index) }

// Info returns the page's metadata (size, rotation, …).
func (p *Page) Info() (*PageInfo, error) { return p.doc.PageInfo(p.Index) }

// Search runs a text search across the page. Case-sensitive if cs is true.
func (p *Page) Search(term string, cs bool) ([]SearchResult, error) {
	return p.doc.SearchPage(p.Index, term, cs)
}

// NeedsOcr reports whether the page appears to be scanned image content.
func (p *Page) NeedsOcr() (bool, error) { return p.doc.NeedsOcr(p.Index) }

// TextWithOcr runs OCR on the page using the supplied engine.
func (p *Page) TextWithOcr(engine *OcrEngine) (string, error) {
	return p.doc.ExtractTextWithOcr(p.Index, engine)
}
