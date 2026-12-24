# frozen_string_literal: true

require 'ffi'
require_relative 'library'

module PdfOxide
  module FFI
    # All FFI function bindings for PDF Oxide library
    # Every function the binding calls through the C library
    module Bindings
      extend ::FFI::Library

      # Every native function is attached as `blocking`: the ffi gem then
      # releases the GVL for the duration of the call, so one long extraction
      # does not stop every other Ruby thread (a Puma request thread, a Sidekiq
      # heartbeat). That is safe because no native function calls back into
      # Ruby, and because each handle-owning class serialises its own calls (see
      # `PdfOxide::Synchronized`), which the library requires of a caller anyway.
      class << self
        def attach_function(name, *rest)
          options = rest.last.is_a?(::Hash) ? rest.pop : {}
          super(name, *rest, { blocking: true }.merge(options))
        end
      end

      # Load native library
      begin
        ffi_lib(Library.library_path)
      rescue LoadError => e
        raise ::PdfOxide::InternalError, "Failed to load PDF Oxide native library: #{e.message}. " \
          'Make sure libpdf_oxide is installed.'
      end

      # ============================================================
      # ERROR HANDLING & MEMORY MANAGEMENT
      # ============================================================

      # ============================================================
      # UTILITY FUNCTIONS
      # ============================================================

      attach_function :free_string, [:pointer], :void

      # Form fields (DocumentEditor): a text value, and a check box's state.
      attach_function :document_editor_set_form_field_value, %i[pointer string string pointer], :int32
      attach_function :document_editor_set_form_field_checked, %i[pointer string bool pointer], :int32

      # Process-wide crypto policy (grammar string: compat | strict | fips-strict[;...]).
      attach_function :pdf_oxide_crypto_set_policy, [:string], :int32
      attach_function :pdf_oxide_crypto_policy, [], :pointer

      # Document Editor Operations (13)
      attach_function :document_editor_get_page_count, %i[pointer pointer], :int32
      # char *document_editor_get_source_path(const DocumentEditor *handle, int32_t *error_code)
      # Owned-char* — bind as :pointer so the caller can free via StringMarshaller.
      attach_function :document_editor_get_source_path, %i[pointer pointer], :pointer
      # void document_editor_get_version(const DocumentEditor *handle,
      #                                  uint8_t *major, uint8_t *minor)
      attach_function :document_editor_get_version, %i[pointer pointer pointer], :void
      attach_function :document_editor_set_title, %i[pointer string pointer], :int32
      attach_function :document_editor_set_author, %i[pointer string pointer], :int32
      attach_function :document_editor_set_subject, %i[pointer string pointer], :int32
      attach_function :document_editor_is_modified, [:pointer], :bool

      # ============================================================
      # DOCUMENT OPERATIONS
      # ============================================================

      # The library's own version and the reason for its last failure on this
      # thread; both return a caller-owned string freed with `free_string`.
      attach_function :pdf_oxide_version, [], :pointer
      attach_function :pdf_oxide_last_error_message, [], :pointer

      # Core document operations
      attach_function :pdf_document_open, %i[string pointer], :pointer
      attach_function :pdf_document_free, [:pointer], :void
      attach_function :pdf_document_get_page_count, %i[pointer pointer], :int32
      # bool pdf_document_is_encrypted(const PdfDocument *handle) — no err arg
      attach_function :pdf_document_is_encrypted, [:pointer], :bool
      # bool pdf_document_authenticate(PdfDocument *handle, const char *password, int *error_code)
      attach_function :pdf_document_authenticate, %i[pointer string pointer], :bool

      # Document metadata
      # void pdf_document_get_version(const PdfDocument *handle,
      #                               uint8_t *major, uint8_t *minor)
      attach_function :pdf_document_get_version, %i[pointer pointer pointer], :void
      attach_function :pdf_document_has_structure_tree, [:pointer], :bool
      # char *pdf_document_get_info_json(PdfDocument *handle, int32_t *error_code)
      # Owned char* (JSON object of the /Info entries) — bind as :pointer so
      # the caller frees via StringMarshaller/free_string.
      attach_function :pdf_document_get_info_json, %i[pointer pointer], :pointer
      # char *pdf_document_get_viewer_settings(PdfDocument *handle, int32_t *error_code)
      # char *pdf_document_get_open_action(PdfDocument *handle, int32_t *error_code)
      # Owned char* (JSON) — bound as :pointer and freed via StringMarshaller.
      attach_function :pdf_document_get_viewer_settings, %i[pointer pointer], :pointer
      attach_function :pdf_document_get_open_action, %i[pointer pointer], :pointer

      # ============================================================
      # TEXT EXTRACTION
      # ============================================================

      # Owned-`char *` extraction APIs. Declared as :pointer (NOT :string)
      # so callers can free the buffer via StringMarshaller.from_c_string,
      # which delegates to free_string. Ruby FFI's :string copies the C
      # bytes but never calls free_string → leaks one full-document buffer
      # per call.
      attach_function :pdf_document_extract_text, %i[pointer int32 pointer], :pointer
      # char *pdf_document_extract_structured_to_json(void *handle, int32_t page_index, int32_t *error_code)
      # Returns owned char* (serialized StructuredPage JSON) — bind as
      # :pointer so the caller frees via StringMarshaller/free_string.
      attach_function :pdf_document_extract_structured_to_json, %i[pointer int32 pointer], :pointer
      attach_function :pdf_document_to_markdown, %i[pointer int32 pointer], :pointer
      attach_function :pdf_document_to_markdown_all, %i[pointer pointer], :pointer
      attach_function :pdf_document_to_html, %i[pointer int32 pointer], :pointer
      attach_function :pdf_document_to_plain_text, %i[pointer int32 pointer], :pointer

      # ============================================================
      # SEARCH OPERATIONS
      # ============================================================

      attach_function :pdf_document_search_page, %i[pointer int32 string bool pointer], :pointer
      attach_function :pdf_document_search_all, %i[pointer string bool pointer], :pointer
      attach_function :pdf_document_prepare_search, %i[pointer pointer], :int32
      attach_function :pdf_document_clear_search_index, %i[pointer pointer], :int32
      attach_function :pdf_oxide_search_result_count, [:pointer], :int32
      # Each accessor takes the results handle + index + an int32* error
      # buffer. The trailing pointer is REQUIRED — omitting it caused
      # the cdylib to dereference register garbage as the err pointer
      # and segfault on aarch64/macOS-arm64 (v0.3.55 CI).
      attach_function :pdf_oxide_search_result_get_page, %i[pointer int32 pointer], :int32
      # Returns owned char* — bind as :pointer + StringMarshaller to
      # free via free_string. Declaring as :string leaked the buffer
      # AND read past the missing err arg.
      attach_function :pdf_oxide_search_result_get_text, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_search_result_get_bbox,
                      %i[pointer int32 pointer pointer pointer pointer pointer], :void
      # One box per text run the match touches, and whether they were
      # measured from the glyphs.
      attach_function :pdf_oxide_search_result_get_span_box_count, %i[pointer int32 pointer], :int32
      attach_function :pdf_oxide_search_result_get_span_box,
                      %i[pointer int32 int32 pointer pointer pointer pointer pointer], :void
      attach_function :pdf_oxide_search_result_get_bbox_from_glyphs, %i[pointer int32 pointer], :bool
      attach_function :pdf_oxide_search_result_free, [:pointer], :void

      # Per-character extraction. Every accessor takes the list handle, an
      # index and a trailing int32* error buffer (see the note above).
      attach_function :pdf_document_extract_chars, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_char_count, [:pointer], :int32
      attach_function :pdf_oxide_char_get_char, %i[pointer int32 pointer], :uint32
      attach_function :pdf_oxide_char_get_bbox,
                      %i[pointer int32 pointer pointer pointer pointer pointer], :void
      # Owned char*: bound as :pointer and freed through StringMarshaller.
      attach_function :pdf_oxide_char_get_font_name, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_char_get_font_size, %i[pointer int32 pointer], :float
      attach_function :pdf_oxide_char_get_synthetic, %i[pointer int32 pointer], :bool
      attach_function :pdf_oxide_char_list_free, [:pointer], :void
      attach_function :pdf_oxide_char_get_ascent, %i[pointer int32 pointer], :float
      attach_function :pdf_oxide_char_get_descent, %i[pointer int32 pointer], :float
      attach_function :pdf_oxide_char_get_rendered_advance, %i[pointer int32 pointer], :float
      attach_function :pdf_oxide_char_get_matrix, %i[pointer int32 pointer pointer], :bool
      attach_function :pdf_oxide_char_get_sequence, %i[pointer int32 pointer], :uint64
      attach_function :pdf_oxide_char_get_font_ascent, %i[pointer int32 pointer pointer], :bool
      attach_function :pdf_oxide_char_get_font_descent, %i[pointer int32 pointer pointer], :bool
      attach_function :pdf_oxide_char_get_color, %i[pointer int32 pointer pointer], :bool
      attach_function :pdf_oxide_char_get_stroke_color, %i[pointer int32 pointer pointer], :bool
      attach_function :pdf_oxide_char_get_render_mode, %i[pointer int32 pointer], :uint8
      attach_function :pdf_document_extract_chars_with_reading_order, %i[pointer int32 int32 pointer], :pointer
      attach_function :pdf_page_get_elements_with_reading_order, %i[pointer int32 int32 pointer], :pointer
      attach_function :pdf_oxide_elements_to_json, %i[pointer pointer], :pointer
      attach_function :pdf_oxide_elements_free, [:pointer], :void
      # The document and page reads as JSON, and the conversions with options.
      attach_function :pdf_document_read_json, %i[pointer string int32 string pointer], :pointer
      attach_function :pdf_document_to_markdown_with_options, %i[pointer int32 string pointer], :pointer
      attach_function :pdf_document_to_html_with_options, %i[pointer int32 string pointer], :pointer
      attach_function :pdf_document_to_plain_text_with_options, %i[pointer int32 string pointer], :pointer
      attach_function :pdf_document_to_markdown_all_with_options, %i[pointer string pointer], :pointer
      attach_function :pdf_document_to_html_all_with_options, %i[pointer string pointer], :pointer
      attach_function :pdf_document_to_plain_text_all_with_options, %i[pointer string pointer], :pointer

      # ============================================================
      # PAGE OPERATIONS
      # ============================================================

      # ============================================================
      # RENDERING OPERATIONS
      # ============================================================

      attach_function :pdf_render_page_fit, %i[pointer int32 int32 int32 int32 pointer], :pointer
      attach_function :pdf_render_page_zoom, %i[pointer int32 float int32 pointer], :pointer
      attach_function :pdf_render_page_region, %i[pointer int32 float float float float int32 pointer], :pointer
      # FfiRenderedImage *pdf_render_page_thumbnail(PdfDocument *doc, int32_t page_index, int32_t _size, int32_t format, int32_t *error_code)
      attach_function :pdf_render_page_thumbnail, %i[pointer int32 int32 int32 pointer], :pointer
      attach_function :pdf_rendered_image_free, [:pointer], :void

      # ============================================================
      # ANNOTATION OPERATIONS
      # ============================================================
      attach_function :pdf_oxide_annotation_count, [:pointer], :int32
      # char *pdf_oxide_annotation_get_type(const FfiAnnotationList *annotations, int32_t index, int32_t *error_code)
      # Pre-v0.3.55 declared as 2-arg `:int32` — wrong arg count AND wrong
      # return type (C returns owned char*). Both fixed here.
      attach_function :pdf_oxide_annotation_get_type, %i[pointer int32 pointer], :pointer

      # ============================================================
      # FORM OPERATIONS
      # ============================================================

      # ============================================================
      # FONT OPERATIONS
      # ============================================================

      attach_function :pdf_document_get_embedded_fonts, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_font_count, [:pointer], :int32
      # Font accessors all share (fonts, index, int32_t *error_code).
      # Owned-char* return for `_get_name` — bind as :pointer.
      attach_function :pdf_oxide_font_get_name, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_font_get_size, %i[pointer int32 pointer], :float
      attach_function :pdf_oxide_font_is_embedded, %i[pointer int32 pointer], :int32
      attach_function :pdf_oxide_font_list_free, [:pointer], :void

      # ============================================================
      # IMAGE OPERATIONS
      # ============================================================

      attach_function :pdf_document_get_embedded_images, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_image_count, [:pointer], :int32
      # Image accessors: (images, index, int32_t *error_code) → int32.
      attach_function :pdf_oxide_image_get_width, %i[pointer int32 pointer], :int32
      attach_function :pdf_oxide_image_get_height, %i[pointer int32 pointer], :int32
      attach_function :pdf_oxide_image_get_bits_per_component, %i[pointer int32 pointer], :int32
      # Placement: bbox → true + (x, y, w, h), or false with error 0 when the
      # image has none; rotation in degrees; matrix [a b c d e f] into 6 floats.
      attach_function :pdf_oxide_image_get_bbox, %i[pointer int32 pointer pointer pointer pointer pointer], :bool
      attach_function :pdf_oxide_image_get_rotation, %i[pointer int32 pointer], :int32
      attach_function :pdf_oxide_image_get_matrix, %i[pointer int32 pointer pointer], :void
      attach_function :pdf_oxide_image_list_free, [:pointer], :void
      # The images a page paints, read without decoding any of them.
      attach_function :pdf_document_get_image_handles, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_image_handle_count, [:pointer], :int32
      attach_function :pdf_oxide_image_handle_get_width, %i[pointer int32 pointer], :int32
      attach_function :pdf_oxide_image_handle_get_height, %i[pointer int32 pointer], :int32
      attach_function :pdf_oxide_image_handle_get_colorspace, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_image_handle_get_bits_per_component, %i[pointer int32 pointer], :int32
      attach_function :pdf_oxide_image_handle_get_bbox, %i[pointer int32 pointer pointer pointer pointer pointer], :bool
      attach_function :pdf_oxide_image_handle_get_rotation, %i[pointer int32 pointer], :int32
      attach_function :pdf_oxide_image_handle_get_matrix, %i[pointer int32 pointer pointer], :void
      attach_function :pdf_oxide_image_handle_is_inline, %i[pointer int32 pointer], :bool
      attach_function :pdf_oxide_image_handle_list_free, [:pointer], :void

      # ============================================================
      # OUTLINE/BOOKMARK OPERATIONS
      # ============================================================

      # ============================================================
      # LAYER OPERATIONS
      # ============================================================

      # ============================================================
      # METADATA OPERATIONS
      # ============================================================

      # ============================================================
      # OCR OPERATIONS
      # ============================================================

      attach_function :pdf_ocr_engine_free, [:pointer], :void

      # ============================================================
      # DIGITAL SIGNATURE OPERATIONS
      # ============================================================

      # Phase 1 signing functions
      #
      #
      #
      #
      #
      #
      #
      #
      #
      #
      #
      #
      #
      #
      #
      #
      #
      #
      #
      #
      #
      #
      #

      # ============================================================
      # BARCODE OPERATIONS
      # ============================================================

      # ============================================================
      # COMPLIANCE OPERATIONS
      # ============================================================

      # ============================================================
      # CACHE OPERATIONS
      # ============================================================

      # ============================================================
      # ANALYSIS OPERATIONS
      # ============================================================

      # ============================================================
      # CONVERSION OPERATIONS
      # ============================================================

      # ============================================================
      # XFA FORM OPERATIONS
      # ============================================================

      attach_function :pdf_document_has_xfa, [:pointer], :bool

      # ============================================================
      # ANALYSIS/ML OPERATIONS
      # ============================================================

      # ============================================================
      # ADDITIONAL RENDERING OPERATIONS
      # ============================================================

      # ============================================================
      # ADDITIONAL OCR OPERATIONS
      # ============================================================

      attach_function :pdf_ocr_engine_create, %i[string string string pointer], :pointer
      attach_function :pdf_ocr_page_needs_ocr, %i[pointer int32 pointer], :bool
      # char *pdf_ocr_extract_text(PdfDocument *doc, int32_t page_index, const void *engine, int32_t *error_code)
      # Pre-v0.3.55 had a phantom 5th `bool` arg and a leaky :string return.
      attach_function :pdf_ocr_extract_text, %i[pointer int32 pointer pointer], :pointer

      # ============================================================
      # OCR RESULT ACCESSORS
      # ============================================================

      # ============================================================
      # CERTIFICATE AND SIGNATURE OPERATIONS
      # ============================================================

      attach_function :pdf_document_get_signature, %i[pointer int32 pointer], :pointer
      attach_function :pdf_signature_free, [:pointer], :void
      # The length is int32_t in the C interface (callers refuse a longer input).
      attach_function :pdf_certificate_load_from_bytes, %i[pointer int32 string pointer], :pointer
      attach_function :pdf_certificate_free, [:pointer], :void
      attach_function :pdf_document_sign, %i[pointer pointer string string pointer], :int32
      attach_function :pdf_signature_verify, %i[pointer pointer], :int32

      # ============================================================
      # COMPLIANCE RESULT ACCESSORS
      # ============================================================

      # bool pdf_pdf_a_is_compliant(const FfiPdfAResults *results, int32_t *error_code)
      attach_function :pdf_pdf_a_is_compliant, %i[pointer pointer], :bool
      attach_function :pdf_pdf_a_error_count, [:pointer], :int32
      attach_function :pdf_pdf_a_warning_count, [:pointer], :int32
      attach_function :pdf_pdf_a_get_error, %i[pointer int32 pointer], :pointer
      attach_function :pdf_pdf_a_results_free, [:pointer], :void
      # bool pdf_pdf_x_is_compliant(const FfiPdfXResults *results, int32_t *error_code)
      attach_function :pdf_pdf_x_is_compliant, %i[pointer pointer], :bool
      attach_function :pdf_pdf_x_error_count, [:pointer], :int32

      # ============================================================
      # PDF/X RESULT ACCESSORS
      # ============================================================

      attach_function :pdf_pdf_x_get_error, %i[pointer int32 pointer], :pointer
      attach_function :pdf_pdf_x_warning_count, [:pointer], :int32
      attach_function :pdf_pdf_x_get_warning, %i[pointer int32 pointer], :pointer
      attach_function :pdf_pdf_x_unchecked_rule_count, [:pointer], :int32
      attach_function :pdf_pdf_x_get_unchecked_rule, %i[pointer int32 pointer], :pointer
      attach_function :pdf_pdf_x_results_free, [:pointer], :void
      attach_function :pdf_validate_pdf_ua, %i[pointer int32 pointer], :pointer
      # bool pdf_pdf_ua_is_accessible(const FfiUaResults *results, int32_t *error_code)
      attach_function :pdf_pdf_ua_is_accessible, %i[pointer pointer], :bool

      # ============================================================
      # PDF/UA RESULT ACCESSORS
      # ============================================================

      attach_function :pdf_pdf_ua_error_count, [:pointer], :int32
      attach_function :pdf_pdf_ua_get_error, %i[pointer int32 pointer], :pointer
      attach_function :pdf_pdf_ua_results_free, [:pointer], :void
      attach_function :pdf_convert_to_pdf_a, %i[pointer int32 pointer], :bool

      # ============================================================
      # CONVERSION OPERATIONS
      # ============================================================

      # ============================================================
      # BARCODE OPERATIONS
      # ============================================================

      # FfiBarcodeImage *pdf_generate_qr_code(const char *data, int32_t error_correction, int32_t size_px, int32_t *error_code)
      attach_function :pdf_generate_qr_code, %i[string int32 int32 pointer], :pointer
      # FfiBarcodeImage *pdf_generate_barcode(const char *data, int32_t format, int32_t size_px, int32_t *error_code)
      # Pre-v0.3.55 had (int32, string, pointer) — args were reordered AND
      # missing the size_px slot.
      attach_function :pdf_generate_barcode, %i[string int32 int32 pointer], :pointer
      attach_function :pdf_barcode_get_image_png, %i[pointer int32 pointer pointer], :pointer
      # char *pdf_barcode_get_svg(const FfiBarcodeImage *handle, int32_t _size_px, int32_t *error_code)
      attach_function :pdf_barcode_get_svg, %i[pointer int32 pointer], :pointer
      attach_function :pdf_barcode_free, [:pointer], :void
      attach_function :pdf_add_barcode_to_page, %i[pointer int32 pointer float float float float pointer], :int32

      # ============================================================
      # STRATEGY AND EXTRACTION
      # ============================================================

      # ============================================================
      # ADDITIONAL TEXT OPERATIONS
      # ============================================================

      # ============================================================
      # ADDITIONAL HELPER FUNCTIONS
      # ============================================================

      # Links and embedded files

      # Font usage

      # Barcodes

      # Analysis

      # Document analysis

      # Signatures

      # Signature verification

      # Certificates

      # XFA forms

      # Cache

      # Text extraction all pages

      # Document rendering utilities

      # ML functions

      # Additional document methods

      # ============================================================
      # ADDITIONAL EXPORTS
      # ============================================================

      # ANNOTATION (21)
      attach_function :pdf_oxide_annotation_get_author, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_annotation_get_creation_date, %i[pointer int32 pointer], :int64
      # void pdf_oxide_annotation_get_rect(const FfiAnnotationList *annotations, int32_t index, float *x, float *y, float *width, float *height, int32_t *error_code)
      # Pre-v0.3.55 had reversed pointer/int32 order AND was missing 3 args.
      attach_function :pdf_oxide_annotation_get_rect,
                      %i[pointer int32 pointer pointer pointer pointer pointer], :void

      # DOCUMENT (10)

      # PAGE (8)
      attach_function :pdf_page_get_height, %i[pointer int32 pointer], :float
      attach_function :pdf_page_get_rotation, %i[pointer int32 pointer], :int32
      # void pdf_page_get_media_box(handle, page, float *x, float *y, float *w, float *h, int *err)
      attach_function :pdf_page_get_media_box, %i[pointer int32 pointer pointer pointer pointer pointer], :void
      attach_function :pdf_page_get_crop_box, %i[pointer int32 pointer pointer pointer pointer pointer], :void
      attach_function :pdf_page_get_width, %i[pointer int32 pointer], :float
      attach_function :pdf_render_page, %i[pointer int32 int32 pointer], :pointer

      # ELEMENT (9)

      # SEARCH (3)

      # RENDERING (2)

      # OCR (2)

      # IMAGE (3)
      attach_function :pdf_oxide_image_get_colorspace, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_image_get_data, %i[pointer int32 pointer pointer], :pointer
      attach_function :pdf_oxide_image_get_format, %i[pointer int32 pointer], :pointer

      # TEXT (1)

      # OTHER (8)
      attach_function :pdf_oxide_font_get_encoding, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_font_get_type, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_font_is_subset, %i[pointer int32 pointer], :int32

      # FREE/CLEANUP FUNCTIONS (6)

      # ============================================================
      # ADDITIONAL FFI BINDINGS
      # ============================================================

      # ============================================================
      # OCR OPERATIONS
      # ============================================================

      # ============================================================
      # RENDERING OPERATIONS
      # ============================================================
      attach_function :pdf_estimate_render_time, %i[pointer int32 pointer], :int32

      # ============================================================
      # BARCODE OPERATIONS
      # ============================================================
      # Barcode accessors: (handle, int32_t *error_code).
      # pdf_barcode_get_data returns owned char* — bind as :pointer.
      attach_function :pdf_barcode_get_confidence, %i[pointer pointer], :float
      attach_function :pdf_barcode_get_data,       %i[pointer pointer], :pointer
      attach_function :pdf_barcode_get_format,     %i[pointer pointer], :int32

      # ============================================================
      # DIGITAL SIGNATURE OPERATIONS
      # ============================================================
      # Certificate accessors: (cert, int32_t *error_code) returning
      # owned char* — bind as :pointer so callers can free via
      # StringMarshaller.
      attach_function :pdf_certificate_get_subject, %i[pointer pointer], :pointer
      attach_function :pdf_certificate_get_issuer, %i[pointer pointer], :pointer
      attach_function :pdf_certificate_get_serial, %i[pointer pointer], :pointer
      attach_function :pdf_certificate_get_validity, %i[pointer pointer pointer pointer], :void
      # int32_t pdf_certificate_is_valid(const void *cert, int32_t *error_code)
      # Pre-v0.3.55 had 1-arg :bool — wrong arg count AND wrong return type
      # (C returns int32_t; 1 = valid, 0 = invalid, negative = error).
      attach_function :pdf_certificate_is_valid, %i[pointer pointer], :int32
      attach_function :pdf_add_timestamp, [
        :pointer, :size_t,     # pdf_data, pdf_len
        :int32,                # signature_index
        :string,               # tsa_url
        :pointer, :pointer,    # out_data, out_len
        :pointer               # error_code
      ], :bool
      attach_function :pdf_signature_get_certificate, %i[pointer pointer], :pointer
      # bool pdf_signature_has_timestamp(const void *_sig, int32_t *error_code)
      attach_function :pdf_signature_has_timestamp, %i[pointer pointer], :bool

      # ============================================================
      # PAdES Level Enforcement
      # ============================================================
      #
      #
      #
      #
      #
      #
      #

      # ============================================================
      # XFA FORM OPERATIONS
      # ============================================================

      # ============================================================
      # COMPLIANCE OPERATIONS
      # ============================================================

      # ============================================================
      # ADDITIONAL MANAGER SUPPORT FUNCTIONS
      # ============================================================

      # Analysis functions used by managers

      # Document edit functions

      # Page dimension functions

      # Document property functions

      # Form functions

      # Image extraction functions

      # Layout and structure functions

      # Search functions

      # Text functions

      # Analysis functions

      # Link extraction functions

      # Embedded files functions

      # Font usage functions

      # OCR functions

      # Signature functions
      attach_function :pdf_document_get_signature_count, %i[pointer pointer], :int32

      # Save functions

      # Metadata set functions

      # Compliance validation functions

      # Conversion functions

      # Extraction strategy functions

      # Rendering functions

      # Outline functions

      # List helper functions
      attach_function :pdf_oxide_table_count, [:pointer], :int32
      # Table accessors: (tables, index, int32_t *error_code) → int32.
      attach_function :pdf_oxide_table_get_row_count, %i[pointer int32 pointer], :int32
      attach_function :pdf_oxide_table_get_col_count, %i[pointer int32 pointer], :int32
      attach_function :pdf_oxide_table_list_free, [:pointer], :void

      # Certificate functions

      # PDF/X compliance functions

      # PDF/UA compliance functions

      # Modification date function

      # Extract pages function

      # ============================================================
      # FINAL REMAINING MANAGER SUPPORT FUNCTIONS
      # ============================================================

      # Annotation modification functions

      # Barcode functions

      # Signature functions

      # Form field functions

      # Document utility functions

      # XFA function alias

      # Annotation list helper functions
      # uint32_t pdf_oxide_annotation_get_color(const FfiAnnotationList *annotations, int32_t index, int32_t *error_code)
      # Pre-v0.3.55 missed the trailing err pointer AND had :int32 return
      # (C returns uint32_t — packed ARGB color).
      attach_function :pdf_oxide_annotation_get_color, %i[pointer int32 pointer], :uint32
      attach_function :pdf_oxide_annotation_list_free, [:pointer], :void

      # Form field list helper functions
      attach_function :pdf_oxide_form_field_count, [:pointer], :int32
      # char *pdf_oxide_form_field_get_name(const FfiFormFieldList *fields, int32_t index, int32_t *error_code)
      attach_function :pdf_oxide_form_field_get_name, %i[pointer int32 pointer], :pointer
      # char *pdf_oxide_form_field_get_type / _get_value(const FfiFormFieldList *fields, int32_t index, int32_t *error_code)
      attach_function :pdf_oxide_form_field_get_type, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_form_field_get_value, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_form_field_list_free, [:pointer], :void

      # Signature helper functions

      # Verification helper functions

      # ============================================================
      # REDACTION OPERATIONS
      # ============================================================

      # Add a redaction annotation to a page

      # Apply all pending redactions

      # Scrub document metadata

      # Get count of pending redactions

      # ============================================================
      # FLATTENING OPERATIONS
      # ============================================================

      # Flatten all form fields

      # Flatten form fields on a specific page

      # Flatten all annotations

      # Flatten annotations on a specific page

      # ============================================================
      # COMPLIANCE OPERATIONS
      # ============================================================

      # Convert document to PDF/A

      # Validate document against PDF/A

      # ============================================================
      # ACCESSIBILITY OPERATIONS
      # ============================================================

      # Check if document is tagged

      # Get the document structure tree

      # Automatically tag the document

      # Set alt text on a structure element

      # Set the document language

      # Set the document title for accessibility

      # Free a structure tree handle

      # Free a structure element handle

      # ============================================================
      # OPTIMIZATION OPERATIONS
      # ============================================================

      # Open document with mmap

      # Subset fonts to remove unused glyphs

      # Downsample images

      # Deduplicate content streams

      # Run full optimization pipeline

      # Get bytes saved from optimization result

      # Free optimization result handle

      # ============================================================
      # ENTERPRISE OPERATIONS
      # ============================================================

      # Bates numbering
      #
      #
      #
      #
      #
      #

      # Document comparison

      # Header/footer stamping

      # ============================================================
      # TSA TIMESTAMP OPERATIONS
      # ============================================================

      attach_function :pdf_tsa_client_create, %i[string string string int32 int32 bool bool pointer], :pointer
      attach_function :pdf_tsa_client_free, [:pointer], :void
      attach_function :pdf_tsa_request_timestamp, %i[pointer pointer size_t pointer], :pointer
      attach_function :pdf_tsa_request_timestamp_hash, %i[pointer pointer size_t int32 pointer], :pointer
      attach_function :pdf_timestamp_get_token, %i[pointer pointer pointer], :pointer
      attach_function :pdf_timestamp_get_time, %i[pointer pointer], :int64
      # Timestamp accessors: (ts, int32_t *error_code) returning owned char*.
      attach_function :pdf_timestamp_get_serial, %i[pointer pointer], :pointer
      attach_function :pdf_timestamp_get_tsa_name, %i[pointer pointer], :pointer
      attach_function :pdf_timestamp_get_policy_oid, %i[pointer pointer], :pointer
      attach_function :pdf_timestamp_get_hash_algorithm, %i[pointer pointer], :int32
      attach_function :pdf_timestamp_get_message_imprint, %i[pointer pointer pointer], :pointer
      attach_function :pdf_timestamp_verify, %i[pointer pointer], :bool
      attach_function :pdf_timestamp_free, [:pointer], :void
      attach_function :pdf_signature_add_timestamp, %i[pointer pointer pointer], :bool
      attach_function :pdf_signature_get_timestamp, %i[pointer pointer], :pointer

      # ============================================================
      # PDF/UA EXTENDED VALIDATION
      # ============================================================

      attach_function :pdf_pdf_ua_warning_count, [:pointer], :int32
      attach_function :pdf_pdf_ua_get_warning, %i[pointer int32 pointer], :pointer

      # ============================================================
      # FDF/XFDF IN-MEMORY IMPORT/EXPORT
      # ============================================================

      attach_function :pdf_editor_import_fdf_bytes, %i[pointer pointer size_t pointer], :int32
      attach_function :pdf_editor_import_xfdf_bytes, %i[pointer pointer size_t pointer], :int32
      attach_function :pdf_document_export_form_data_to_bytes, %i[pointer int32 pointer pointer], :pointer

      # ============================================================
      # AUTO-REPAIR Phase 2: cdylib symbols not declared by the prepared
      # snapshot.  Generic signature so the gem loads; real wrappers must
      # be added by Phase 3 (extend) and Phase 4 (test/CI).
      # ============================================================

      # FfiFormFieldList *pdf_document_get_form_fields(PdfDocument *handle, int32_t *error_code)
      attach_function :pdf_document_get_form_fields, %i[pointer pointer], :pointer
      # PdfDocument *pdf_document_open_from_bytes(const uint8_t *data, uintptr_t len, int32_t *error_code)
      attach_function :pdf_document_open_from_bytes, %i[pointer size_t pointer], :pointer
      # Whole-document text conversions: char *fn(PdfDocument*, int32_t*).
      # Returned char* is owned (free with free_string via StringMarshaller).
      attach_function :pdf_document_to_html_all, %i[pointer pointer], :pointer
      attach_function :pdf_document_to_plain_text_all, %i[pointer pointer], :pointer
      # int32_t pdf_document_verify_all_signatures(const void *handle, int32_t *error_code)
      attach_function :pdf_document_verify_all_signatures, %i[pointer pointer], :int32
      # void pdf_oxide_element_get_page_rect(const FfiElementList *elements, int32_t index,
      #                                      float *x, float *y, float *width, float *height,
      #                                      int32_t *error_code)
      # Page-space extents of the span: the rect from pdf_oxide_element_get_rect with any
      # text-matrix rotation resolved into an axis-aligned page-space hull;
      # identical to pdf_oxide_element_get_rect for upright runs.
      attach_function :pdf_oxide_element_get_page_rect,
                      %i[pointer int32 pointer pointer pointer pointer pointer], :void,
                      blocking: false
      # void pdf_oxide_path_get_rendered_bbox(const void *paths, int32_t index,
      #                                       float *x, float *y, float *w, float *h, int *error_code)
      # Stroke-inflated path extents (geometric bbox + half the stroke width on each side);
      # identical to pdf_oxide_path_get_bbox for unstroked paths.
      attach_function :pdf_oxide_path_get_rendered_bbox,
                      %i[pointer int32 pointer pointer pointer pointer pointer], :void,
                      blocking: false
      # float pdf_oxide_word_get_rotation(const void *words, int32_t index, int *error_code)
      # Glyph-run rotation in degrees, quadrant-snapped (0 / 90 / 180 / -90); 90 = text reads
      # bottom-to-top on an unrotated page. 0.0 + error code on null/out-of-range.
      attach_function :pdf_oxide_word_get_rotation, %i[pointer int32 pointer], :float
      # int64_t pdf_oxide_word_get_sequence(const void *words, int32_t index, int *error_code)
      # Content-stream emission order of the word's originating span; -1 on null/out-of-range.
      attach_function :pdf_oxide_word_get_sequence, %i[pointer int32 pointer], :int64
      # int32_t pdf_page_builder_filled_rect(FfiPageBuilder *handle, float x, float y, float w, float h, float r, float g, float b, int32_t *error_code)
      attach_function :pdf_page_builder_filled_rect,
                      %i[pointer float float float float float float float pointer], :int32,
                      blocking: false
      # int32_t pdf_page_builder_image_with_alt(FfiPageBuilder *handle, const uint8_t *bytes, uintptr_t len, float x, float y, float w, float h, const char *alt_text, int32_t *error_code)
      attach_function :pdf_page_builder_image_with_alt,
                      %i[pointer pointer size_t float float float float string pointer], :int32,
                      blocking: false
      # FfiPdfAResults *pdf_validate_pdf_a_level(PdfDocument *document, int32_t level, int32_t *error_code)
      attach_function :pdf_validate_pdf_a_level, %i[pointer int32 pointer], :pointer
      # FfiPdfXResults *pdf_validate_pdf_x_level(PdfDocument *document, int32_t level, int32_t *error_code)
      attach_function :pdf_validate_pdf_x_level, %i[pointer int32 pointer], :pointer
      # The `_avx` and `_sse2` qcms transforms are x86-only intrinsics
      # builds; they are absent on aarch64-{darwin,linux} cdylibs.
      # qcms internally selects the right impl, so the Ruby side never
      # calls these directly — wrap in a tolerant attach so the gem
      # loads on ARM.  (Public C ABI never exposes these; they leak
      # from the qcms crate's `#[no_mangle]` symbols.)

      # ============================================================
      # PHASE 2 REPAIR: real signatures for symbols the Ruby wrappers
      # actively call.  FFI's `attach_function` lets a later declaration
      # override an earlier generic skeleton with the correct signature.
      # ============================================================

      # PDF creation entry points (replace Creator stub) - returns Pdf*.
      attach_function :pdf_from_markdown, %i[string pointer], :pointer
      attach_function :pdf_from_html, %i[string pointer], :pointer
      attach_function :pdf_from_text, %i[string pointer], :pointer
      attach_function :pdf_from_image, %i[string pointer], :pointer
      # The length is int32_t in the C interface (callers refuse a longer input).
      attach_function :pdf_from_image_bytes, %i[pointer int32 pointer], :pointer
      # images: const uint8_t* const*, lens: const uintptr_t*, count, error_code
      attach_function :pdf_from_images_bytes, %i[pointer pointer size_t pointer], :pointer

      # PDF handle save / inspect / free.
      attach_function :pdf_save, %i[pointer string pointer], :int32
      attach_function :pdf_save_to_bytes, %i[pointer pointer pointer], :pointer
      attach_function :pdf_get_page_count, %i[pointer pointer], :int32

      # Free helpers — kept explicit so StringMarshaller.free_c_string
      # resolves to a real ABI signature.
      attach_function :pdf_free, [:pointer], :void
      attach_function :free_bytes, [:pointer], :void

      # ============================================================
      # PHASE 3 EXTEND: real signatures for v0.3.50-v0.3.54 features.
      # Each entry below replaces the placeholder 8-pointer skeleton
      # earlier in the file (FFI permits later attach_function calls
      # to override the prior declaration).
      # ============================================================

      # Auto-extraction (v0.3.51) — JSON-returning classifiers
      # plus the text-only auto-router.  All return malloc'd char*;
      # free with pdf_free / free_string.
      attach_function :pdf_document_classify_page,     %i[pointer int32 pointer], :pointer
      attach_function :pdf_document_classify_document, %i[pointer pointer], :pointer
      attach_function :pdf_document_extract_text_auto, %i[pointer int32 pointer], :pointer
      attach_function :pdf_document_extract_page_auto, %i[pointer int32 string pointer], :pointer

      # Structured diagnostics — malloc'd JSON array of warning objects
      # ("[]" when there are none); free with free_string.  `category` is
      # an open-ended snake_case token: keep it a string and tolerate
      # tokens this binding has never seen.  The `take_` variant drains.
      attach_function :pdf_document_structured_warnings,      %i[pointer pointer], :pointer
      attach_function :pdf_document_take_structured_warnings, %i[pointer pointer], :pointer

      # Models subsystem (provisioning trio).
      attach_function :pdf_oxide_prefetch_models,    %i[string pointer], :pointer
      attach_function :pdf_oxide_model_manifest,     [],                  :pointer
      attach_function :pdf_oxide_prefetch_available, [],                  :int32

      # Office converter (v0.3.48). All three return a PdfDocument*.
      attach_function :pdf_document_open_from_docx_bytes, %i[pointer size_t pointer], :pointer
      attach_function :pdf_document_open_from_pptx_bytes, %i[pointer size_t pointer], :pointer
      attach_function :pdf_document_open_from_xlsx_bytes, %i[pointer size_t pointer], :pointer

      # Split-by-bookmarks plan (v0.3.50).  Returns a JSON plan as
      # char*; the consumer interprets the segment list and feeds
      # each {start_page, end_page} pair to extract-page utilities.
      attach_function :pdf_document_plan_split_by_bookmarks,
                      %i[pointer string pointer], :pointer

      # Destructive redaction (v0.3.50).  Operates on a
      # DocumentEditor* handle (NOT a PdfDocument*).
      attach_function :pdf_redaction_add,
                      %i[pointer size_t
                         double double double double
                         double double double
                         pointer],
                      :int32
      attach_function :pdf_redaction_count, %i[pointer size_t pointer], :int32
      attach_function :pdf_redaction_apply,
                      %i[pointer bool double double double pointer], :int32
      attach_function :pdf_redaction_scrub_metadata, %i[pointer pointer], :int32

      # PAdES signing — the 5-arg shim (v0.3.51 follow-up to
      # v0.3.50). The 18-arg legacy entry is still available
      # under pdf_sign_bytes_pades but the shim is canonical for all
      # bindings (purego cannot register the legacy form).
      attach_function :pdf_sign_bytes_pades_opts,
                      %i[pointer size_t pointer pointer pointer], :pointer

      # Signing into an existing, empty signature field by name.
      attach_function :pdf_sign_bytes_into_field,
                      %i[pointer size_t pointer string pointer pointer pointer pointer], :pointer

      # PAdES level inspection.
      attach_function :pdf_signature_get_pades_level, %i[pointer pointer], :int32
      attach_function :pdf_document_has_timestamp,    %i[pointer pointer], :int32

      # PAdES level enum codes (frozen).  These are the int32 values
      # `pdf_signature_get_pades_level` returns and the `level`
      # field of `PadesSignOptionsC` takes.  Keep the names mirrored
      # against the Rust `PadesLevel` enum.
      PADES_LEVEL_B   = 0
      PADES_LEVEL_T   = 1
      PADES_LEVEL_LT  = 2
      PADES_LEVEL_LTA = 3

      # DocumentEditor lifecycle — needed by RedactionManager so it
      # can apply redactions destructively to an editor handle and
      # save the resulting bytes.  The existing skeletons use generic
      # 8-pointer signatures; these declarations refine them.
      attach_function :document_editor_open, %i[string pointer], :pointer
      attach_function :document_editor_open_from_bytes,
                      %i[pointer size_t pointer], :pointer
      attach_function :document_editor_free,           [:pointer], :void
      attach_function :document_editor_save,           %i[pointer string pointer], :int32
      attach_function :document_editor_save_to_bytes,
                      %i[pointer pointer pointer], :pointer
      attach_function :document_editor_apply_page_redactions,
                      %i[pointer size_t pointer], :int32
      attach_function :document_editor_apply_all_redactions,
                      %i[pointer pointer], :int32

      # ============================================================
      # PHASE 4 EXTEND: global tuning toggles + layer-filtered render.
      # Real ABI signatures from include/pdf_oxide_c/pdf_oxide.h.
      # ============================================================

      # int64_t pdf_oxide_set_max_ops_per_stream(int64_t limit)
      # Process-global content-stream operator cap. `limit < 0` restores
      # the default (1,000,000); returns the previous cap (or -1 if the
      # default was active). No error channel.
      attach_function :pdf_oxide_set_max_ops_per_stream, [:int64], :int64

      # int32_t pdf_oxide_set_preserve_unmapped_glyphs(int32_t preserve)
      # Toggle the global U+FFFD preservation flag. `1` = preserve,
      # `0` = filter. Returns the previous value (`0` or `1`). No error
      # channel.
      attach_function :pdf_oxide_set_preserve_unmapped_glyphs, [:int32], :int32

      # FfiRenderedImage *pdf_render_page_with_options_ex(
      #   PdfDocument *doc, int32_t page_index, int32_t dpi, int32_t format,
      #   float bg_r, float bg_g, float bg_b, float bg_a,
      #   int32_t transparent_background, int32_t render_annotations,
      #   int32_t jpeg_quality,
      #   const char *const *excluded_layers, uintptr_t excluded_layers_count,
      #   int32_t *error_code)
      # Like pdf_render_page_with_options but with OCG layer filtering.
      attach_function :pdf_render_page_with_options_ex,
                      %i[pointer int32 int32 int32
                         float float float float
                         int32 int32 int32
                         pointer size_t
                         pointer],
                      :pointer

      # uint8_t *pdf_get_rendered_image_data(
      #   const FfiRenderedImage *img, int32_t *data_len, int32_t *error_code)
      # Returns the encoded image bytes (PNG or JPEG per the format the
      # image was rendered with). Caller-owned; free with free_bytes.
      # Overrides the auto-generated 8-pointer placeholder declared
      # earlier in this file — that placeholder signature does not match
      # the real 3-argument ABI and cannot be called as-is.
      attach_function :pdf_get_rendered_image_data,
                      %i[pointer pointer pointer],
                      :pointer

      # Page boundary boxes beyond the media and crop box (ISO 32000-1 §14.11.2).
      attach_function :pdf_page_get_art_box, %i[pointer int32 pointer pointer pointer pointer pointer], :void
      attach_function :pdf_page_get_bleed_box, %i[pointer int32 pointer pointer pointer pointer pointer], :void
      attach_function :pdf_page_get_trim_box, %i[pointer int32 pointer pointer pointer pointer pointer], :void

      # Office conversion: caller-owned bytes freed with free_bytes.
      attach_function :pdf_document_to_docx, %i[pointer pointer pointer], :pointer
      attach_function :pdf_document_to_pptx, %i[pointer pointer pointer], :pointer
      attach_function :pdf_document_to_xlsx, %i[pointer pointer pointer], :pointer

      # Words, text lines and vector paths of a page.
      attach_function :pdf_document_extract_words, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_word_count, %i[pointer], :int32
      attach_function :pdf_oxide_word_get_text, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_word_get_bbox, %i[pointer int32 pointer pointer pointer pointer pointer], :void
      attach_function :pdf_oxide_word_get_font_name, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_word_get_font_size, %i[pointer int32 pointer], :float
      attach_function :pdf_oxide_word_is_bold, %i[pointer int32 pointer], :bool
      attach_function :pdf_oxide_word_list_free, %i[pointer], :void
      attach_function :pdf_document_extract_text_lines, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_line_count, %i[pointer], :int32
      attach_function :pdf_oxide_line_get_text, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_line_get_bbox, %i[pointer int32 pointer pointer pointer pointer pointer], :void
      attach_function :pdf_oxide_line_get_word_count, %i[pointer int32 pointer], :int32
      attach_function :pdf_oxide_line_list_free, %i[pointer], :void
      attach_function :pdf_document_extract_paths, %i[pointer int32 pointer], :pointer

      # Whole-list records: one call answers every word, line or character of
      # a list, as an array of plain structs whose strings are borrowed from
      # the list (pointer and length, no NUL) until it is freed.

      # `PdfOxideStr`: `len` UTF-8 bytes at `ptr`; `ptr` null when absent.
      class StrRecord < ::FFI::Struct
        layout :ptr, :pointer, :len, :size_t
      end

      # `PdfOxideWordRecord`.
      class WordRecord < ::FFI::Struct
        layout :sequence, :int64, :text, StrRecord, :font_name, StrRecord,
               :x, :float, :y, :float, :width, :float, :height, :float,
               :font_size, :float, :rotation_degrees, :float, :is_bold, :uint8
      end

      # `PdfOxideCharRecord`.
      class CharRecord < ::FFI::Struct
        layout :sequence, :uint64, :font_name, StrRecord, :character, :uint32,
               :x, :float, :y, :float, :width, :float, :height, :float,
               :font_size, :float, :ascent, :float, :descent, :float, :rendered_advance, :float,
               :matrix, [:float, 6], :font_ascent, :float, :font_descent, :float,
               :synthetic, :uint8, :has_matrix, :uint8, :has_font_ascent, :uint8, :has_font_descent, :uint8,
               :color, [:float, 3], :stroke_color, [:float, 3], :render_mode, :uint8, :has_stroke_color, :uint8
      end

      # `PdfOxideLineRecord`.
      class LineRecord < ::FFI::Struct
        layout :text, StrRecord, :x, :float, :y, :float, :width, :float, :height, :float,
               :word_count, :int32
      end

      attach_function :pdf_oxide_word_list_records, %i[pointer pointer pointer], :pointer
      attach_function :pdf_oxide_line_list_records, %i[pointer pointer pointer], :pointer
      attach_function :pdf_oxide_char_list_records, %i[pointer pointer pointer], :pointer
      attach_function :pdf_oxide_path_count, %i[pointer], :int32
      attach_function :pdf_oxide_path_get_bbox, %i[pointer int32 pointer pointer pointer pointer pointer], :void
      attach_function :pdf_oxide_path_get_stroke_width, %i[pointer int32 pointer], :float
      attach_function :pdf_oxide_path_has_stroke, %i[pointer int32 pointer], :bool
      attach_function :pdf_oxide_path_has_fill, %i[pointer int32 pointer], :bool
      attach_function :pdf_oxide_path_get_operation_count, %i[pointer int32 pointer], :int32
      attach_function :pdf_oxide_path_list_free, %i[pointer], :void

      # A whole list as one JSON document.
      attach_function :pdf_oxide_fonts_to_json, %i[pointer pointer], :pointer
      attach_function :pdf_document_get_page_annotations, %i[pointer int32 pointer], :pointer
      attach_function :pdf_oxide_annotations_to_json, %i[pointer pointer], :pointer
      attach_function :pdf_oxide_search_results_to_json, %i[pointer pointer], :pointer

      # Crypto provider queries.
      attach_function :pdf_oxide_crypto_active_provider, [], :pointer
      attach_function :pdf_oxide_crypto_fips_available, [], :int32
      attach_function :pdf_oxide_crypto_use_fips, [], :int32
      attach_function :pdf_oxide_crypto_inventory, [], :pointer
      attach_function :pdf_oxide_crypto_cbom, [], :pointer

      # Certificates, signatures, the DSS and timestamps.
      attach_function :pdf_certificate_load_from_pem, %i[string string pointer], :pointer
      attach_function :pdf_sign_bytes, %i[pointer size_t pointer string string pointer pointer], :pointer
      attach_function :pdf_signature_verify_detached, %i[pointer pointer size_t pointer], :int32
      attach_function :pdf_signature_get_signer_name, %i[pointer pointer], :pointer
      attach_function :pdf_signature_get_signing_time, %i[pointer pointer], :int64
      attach_function :pdf_signature_get_signing_reason, %i[pointer pointer], :pointer
      attach_function :pdf_signature_get_signing_location, %i[pointer pointer], :pointer
      attach_function :pdf_document_get_dss, %i[pointer pointer], :pointer
      attach_function :pdf_dss_cert_count, %i[pointer], :int32
      attach_function :pdf_dss_crl_count, %i[pointer], :int32
      attach_function :pdf_dss_ocsp_count, %i[pointer], :int32
      attach_function :pdf_dss_vri_count, %i[pointer], :int32
      attach_function :pdf_dss_get_cert, %i[pointer int32 pointer pointer], :pointer
      attach_function :pdf_dss_get_crl, %i[pointer int32 pointer pointer], :pointer
      attach_function :pdf_dss_get_ocsp, %i[pointer int32 pointer pointer], :pointer
      attach_function :pdf_dss_free, %i[pointer], :void
      attach_function :pdf_timestamp_parse, %i[pointer size_t pointer], :pointer
      attach_function :pdf_document_authenticate_with_certificate, %i[pointer pointer size_t pointer size_t pointer], :bool

      # Document and page builders, and embedded fonts. A page builder buffers its operations until done; build/save consume the builder state, and the handle is still freed with pdf_document_builder_free.
      attach_function :pdf_embedded_font_from_file, %i[string pointer], :pointer
      attach_function :pdf_embedded_font_from_bytes, %i[pointer size_t string pointer], :pointer
      attach_function :pdf_embedded_font_free, %i[pointer], :void
      attach_function :pdf_document_builder_create, %i[pointer], :pointer
      attach_function :pdf_document_builder_free, %i[pointer], :void
      attach_function :pdf_document_builder_set_title, %i[pointer string pointer], :int32
      attach_function :pdf_document_builder_named_destination, %i[pointer string size_t pointer], :int32
      attach_function :pdf_document_builder_set_author, %i[pointer string pointer], :int32
      attach_function :pdf_document_builder_set_subject, %i[pointer string pointer], :int32
      attach_function :pdf_document_builder_set_keywords, %i[pointer string pointer], :int32
      attach_function :pdf_document_builder_set_creator, %i[pointer string pointer], :int32
      attach_function :pdf_document_builder_on_open, %i[pointer string pointer], :int32
      attach_function :pdf_document_builder_tagged_pdf_ua1, %i[pointer pointer], :int32
      attach_function :pdf_document_builder_language, %i[pointer string pointer], :int32
      attach_function :pdf_document_builder_role_map, %i[pointer string string pointer], :int32
      attach_function :pdf_document_builder_register_embedded_font, %i[pointer string pointer pointer], :int32
      attach_function :pdf_document_builder_a4_page, %i[pointer pointer], :pointer
      attach_function :pdf_document_builder_letter_page, %i[pointer pointer], :pointer
      attach_function :pdf_document_builder_page, %i[pointer float float pointer], :pointer
      attach_function :pdf_page_builder_font, %i[pointer string float pointer], :int32
      attach_function :pdf_page_builder_at, %i[pointer float float pointer], :int32
      attach_function :pdf_page_builder_text, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_heading, %i[pointer uint8 string pointer], :int32
      attach_function :pdf_page_builder_paragraph, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_space, %i[pointer float pointer], :int32
      attach_function :pdf_page_builder_horizontal_rule, %i[pointer pointer], :int32
      attach_function :pdf_page_builder_link_url, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_link_page, %i[pointer size_t pointer], :int32
      attach_function :pdf_page_builder_link_named, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_link_javascript, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_on_open, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_on_close, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_field_keystroke, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_field_format, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_field_validate, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_field_calculate, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_highlight, %i[pointer float float float pointer], :int32
      attach_function :pdf_page_builder_underline, %i[pointer float float float pointer], :int32
      attach_function :pdf_page_builder_strikeout, %i[pointer float float float pointer], :int32
      attach_function :pdf_page_builder_squiggly, %i[pointer float float float pointer], :int32
      attach_function :pdf_page_builder_sticky_note, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_sticky_note_at, %i[pointer float float string pointer], :int32
      attach_function :pdf_page_builder_watermark, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_watermark_confidential, %i[pointer pointer], :int32
      attach_function :pdf_page_builder_watermark_draft, %i[pointer pointer], :int32
      attach_function :pdf_page_builder_stamp, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_freetext, %i[pointer float float float float string pointer], :int32
      attach_function :pdf_page_builder_text_field, %i[pointer string float float float float string pointer], :int32
      attach_function :pdf_page_builder_checkbox, %i[pointer string float float float float int32 pointer], :int32
      attach_function :pdf_page_builder_combo_box, %i[pointer string float float float float pointer size_t string pointer], :int32
      attach_function :pdf_page_builder_radio_group, %i[pointer string pointer pointer pointer pointer pointer size_t string pointer], :int32
      attach_function :pdf_page_builder_push_button, %i[pointer string float float float float string pointer], :int32
      attach_function :pdf_page_builder_signature_field, %i[pointer string float float float float pointer], :int32
      attach_function :pdf_page_builder_footnote, %i[pointer string string pointer], :int32
      attach_function :pdf_page_builder_columns, %i[pointer uint32 float string pointer], :int32
      attach_function :pdf_page_builder_inline, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_inline_bold, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_inline_italic, %i[pointer string pointer], :int32
      attach_function :pdf_page_builder_inline_color, %i[pointer float float float string pointer], :int32
      attach_function :pdf_page_builder_newline, %i[pointer pointer], :int32
      attach_function :pdf_page_builder_barcode_1d, %i[pointer int32 string float float float float pointer], :int32
      attach_function :pdf_page_builder_barcode_qr, %i[pointer string float float float pointer], :int32
      attach_function :pdf_page_builder_image, %i[pointer pointer size_t float float float float pointer], :int32
      attach_function :pdf_page_builder_image_artifact, %i[pointer pointer size_t float float float float pointer], :int32
      attach_function :pdf_page_builder_rect, %i[pointer float float float float pointer], :int32
      attach_function :pdf_page_builder_line, %i[pointer float float float float pointer], :int32
      attach_function :pdf_page_builder_stroke_rect, %i[pointer float float float float float float float float pointer], :int32
      attach_function :pdf_page_builder_stroke_line, %i[pointer float float float float float float float float pointer], :int32
      attach_function :pdf_page_builder_stroke_rect_dashed, %i[pointer float float float float float float float float pointer size_t float pointer], :int32
      attach_function :pdf_page_builder_stroke_line_dashed, %i[pointer float float float float float float float float pointer size_t float pointer], :int32
      attach_function :pdf_page_builder_text_in_rect, %i[pointer float float float float string int32 pointer], :int32
      attach_function :pdf_page_builder_new_page_same_size, %i[pointer pointer], :int32
      attach_function :pdf_page_builder_table, %i[pointer size_t pointer pointer size_t pointer int32 pointer], :int32
      attach_function :pdf_page_builder_streaming_table_begin, %i[pointer size_t pointer pointer pointer int32 pointer], :int32
      attach_function :pdf_page_builder_streaming_table_begin_v2, %i[pointer size_t pointer pointer pointer int32 int32 size_t float float size_t pointer], :int32
      attach_function :pdf_page_builder_streaming_table_set_batch_size, %i[pointer size_t pointer], :int32
      attach_function :pdf_page_builder_streaming_table_pending_row_count, %i[pointer], :size_t
      attach_function :pdf_page_builder_streaming_table_batch_count, %i[pointer], :size_t
      attach_function :pdf_page_builder_streaming_table_flush, %i[pointer pointer], :int32
      attach_function :pdf_page_builder_streaming_table_push_row, %i[pointer size_t pointer pointer], :int32
      attach_function :pdf_page_builder_streaming_table_push_row_v2, %i[pointer size_t pointer pointer pointer], :int32
      attach_function :pdf_page_builder_streaming_table_finish, %i[pointer pointer], :int32
      attach_function :pdf_page_builder_done, %i[pointer pointer], :int32
      attach_function :pdf_page_builder_free, %i[pointer], :void
      attach_function :pdf_document_builder_build, %i[pointer pointer pointer], :pointer
      attach_function :pdf_document_builder_save, %i[pointer string pointer], :int32
      attach_function :pdf_document_builder_save_encrypted, %i[pointer string string string pointer], :int32
      attach_function :pdf_document_builder_to_bytes_encrypted, %i[pointer string string pointer pointer], :pointer
    end
  end
end
