# frozen_string_literal: true

module PdfOxide
  # The primary read-only entry point to a PDF.
  #
  # Mirrors `fyi.oxide.pdf.PdfDocument`.  Lifecycle: a PdfDocument owns
  # native memory and **must be closed** when no longer in use.  The
  # idiomatic Ruby pattern is the block form `PdfDocument.open(path) do |doc| ... end`
  # which closes automatically; for parity with the Java `AutoCloseable`
  # contract, an explicit `#close` is also supported and is idempotent
  # (a second call is a no-op, not a crash).
  #
  # A `Finalizer` backstop frees leaked handles on GC; callers must
  # not rely on it for timely cleanup.
  #
  # @example block form (recommended)
  #   PdfOxide::PdfDocument.open('invoice.pdf') do |doc|
  #     puts doc.extract_text(0)
  #   end
  #
  # @example explicit close
  #   doc = PdfOxide::PdfDocument.open('invoice.pdf')
  #   begin
  #     puts doc.extract_text(0)
  #   ensure
  #     doc.close
  #   end
  class PdfDocument
    # {#document_info} keys, mapped to the C ABI's JSON field names.
    DOCUMENT_INFO_KEYS = {
      title: 'title',
      author: 'author',
      subject: 'subject',
      keywords: 'keywords',
      creator: 'creator',
      producer: 'producer',
      creation_date: 'creation_date',
      modification_date: 'mod_date'
    }.freeze

    # @return [String] absolute path the document was opened from
    #   (or a synthetic `<in-memory>` token for byte-opened docs).
    attr_reader :path

    # Open a PDF from disk or in-memory bytes.
    #
    # @param source [String, Pathname] a filesystem path or the PDF's bytes;
    #   see {Source.pdf_bytes?} for how the two are told apart.
    # @param password [String, nil] optional password for encrypted PDFs.
    # @yield [PdfDocument] block form auto-closes on return.
    # @return [PdfDocument, Object] the document, or the block's return value.
    # @raise [FileNotFoundError] path doesn't exist.
    # @raise [ParseError] malformed PDF.
    # @raise [EncryptedError] wrong password / authentication failed.
    def self.open(source, password: nil, &block)
      doc = new(source, password: password)
      return doc unless block_given?

      begin
        yield doc
      ensure
        doc.close
      end
    end

    # One-shot: open + extract page text + close.
    # @param source [String] path or bytes (see #open).
    # @param page [Integer] 0-based page index (default 0).
    # @return [String] extracted text.
    def self.extract_text(source, page: 0)
      # rubocop:disable Security/Open -- PdfDocument.open opens a PDF, not a process.
      open(source) { |d| d.extract_text(page) }
      # rubocop:enable Security/Open
    end

    # Open a PDF.  See {.open} for the block-form factory.
    def initialize(source, password: nil)
      raise ::PdfOxide::ArgumentError, 'source cannot be nil' if source.nil?

      @path, @handle = open_native(source)
      @closed = false
      # Mutable tracker lets an explicit `#close` defuse the finalizer
      # so the GC pass doesn't double-free.
      @tracker = [@handle]
      ObjectSpace.define_finalizer(self, self.class.finalizer(@tracker))

      return unless password

      begin
        accepted = authenticate(password)
      rescue StandardError
        close
        raise
      end
      return if accepted

      close
      raise ::PdfOxide::EncryptedError, 'the password does not open the document'
    end

    # @return [FFI::Pointer] raw handle for sibling classes
    #   (MarkdownConverter, AutoExtractor, PdfValidator, PdfSigner)
    #   that need to pass the pointer to their own FFI calls.
    # @api private The raw native handle. Another thread may close the document
    #   the moment this returns; to make a native call on it use {#with_handle},
    #   which holds the document's monitor for the whole call.
    # @raise [InvalidStateError] document has been closed.
    def handle
      raise InvalidStateError, 'PdfDocument has been closed' if @closed || @handle.nil?

      @handle
    end

    # Authenticate against this document's encryption.
    # @param password [String]
    # @return [Boolean] true on success / unencrypted; false on wrong password.
    def authenticate(password)
      raise ::PdfOxide::ArgumentError, 'password cannot be nil' if password.nil?
      return true unless encrypted?

      err = ::FFI::MemoryPointer.new(:int32)
      accepted = Bindings.pdf_document_authenticate(handle, password, err)
      raise_for_code(err.read_int32, 'authenticate')
      accepted
    end

    # @return [Integer] number of pages.
    def page_count
      err = ::FFI::MemoryPointer.new(:int32)
      n = Bindings.pdf_document_get_page_count(handle, err)
      raise_for_code(err.read_int32, 'page_count')
      n
    end

    # @return [String] PDF version string (e.g. "1.7").
    def pdf_version
      maj = ::FFI::MemoryPointer.new(:uint8)
      min = ::FFI::MemoryPointer.new(:uint8)
      Bindings.pdf_document_get_version(handle, maj, min)
      "#{maj.read_uint8}.#{min.read_uint8}"
    rescue ::FFI::NotFoundError
      raise UnsupportedFeatureError.new('pdf_document_get_version is not in the loaded library',
                                        op: 'pdf_document_get_version')
    end

    # @return [Boolean] whether this PDF carries an encryption dictionary.
    def encrypted?
      # bool pdf_document_is_encrypted(const PdfDocument *handle) — no err arg.
      # The cdylib silently swallowed the extra err pointer pre-v0.3.55, so
      # encryption-detection failures were never surfaced.
      Bindings.pdf_document_is_encrypted(handle)
    end

    # The document information dictionary (/Info).
    # Every key is present; a value is nil when the document does not carry
    # that entry. Dates are raw PDF date strings (e.g. "D:20090401163925-07'00'").
    # @return [Hash{Symbol => String, nil}] keys :title, :author, :subject,
    #   :keywords, :creator, :producer, :creation_date, :modification_date.
    def document_info
      err = ::FFI::MemoryPointer.new(:int32)
      ptr = Bindings.pdf_document_get_info_json(handle, err)
      raise_for_code(err.read_int32, 'document_info')
      require 'json'
      raw = JSON.parse(StringMarshaller.from_c_string(ptr) || '')
      DOCUMENT_INFO_KEYS.to_h { |key, wire| [key, raw[wire]] }
    end

    # The catalog's viewer settings (ISO 32000-1 §7.7.2 Table 28, §12.2
    # Table 150), in the C ABI's JSON shape with string keys: 'page_mode',
    # 'page_layout', 'preferences' ('hide_toolbar', 'fit_window',
    # 'right_to_left', ...), 'uri_base', 'needs_rendering', 'requirements',
    # 'permissions', 'legal' and 'collection'. An entry the document leaves
    # out reads as its default.
    # @return [Hash{String => Object}]
    def viewer_settings
      read_json(:pdf_document_get_viewer_settings, 'viewer_settings')
    end

    # What the document does when opened (the catalog's /OpenAction), or nil
    # when it has none: 'kind' is 'destination' (with a 'destination' whose
    # 'type' is 'explicit', with a 0-based 'page', 'fit' and 'params', or
    # 'named', with a 'name') or 'action' (with an 'action' whose 'type' is
    # the PDF action name, e.g. 'URI').
    # @return [Hash{String => Object}, nil]
    def open_action
      read_json(:pdf_document_get_open_action, 'open_action')
    end

    # Extract plain text from a single page.
    # @param page_index [Integer] 0-based page index.
    # @return [String] extracted text (empty for pages with no text layer).
    def extract_text(page_index)
      validate_page_index(page_index)
      err = ::FFI::MemoryPointer.new(:int32)
      ptr = Bindings.pdf_document_extract_text(handle, page_index, err)
      raise_for_code(err.read_int32, 'extract_text')
      StringMarshaller.from_c_string(ptr) || ''
    end

    # The C ABI getter of each page boundary box.
    PAGE_BOXES = {
      media: :pdf_page_get_media_box, crop: :pdf_page_get_crop_box, art: :pdf_page_get_art_box,
      bleed: :pdf_page_get_bleed_box, trim: :pdf_page_get_trim_box
    }.freeze

    # A page boundary box (ISO 32000-1 §14.11.2) as `{ x:, y:, width:,
    # height: }` in PDF user-space units, clipped to the media box. The crop
    # box defaults to the media box; the art, bleed and trim boxes to the
    # crop box.
    #
    # @param page_index [Integer] 0-based page index.
    # @param box [Symbol] `:media`, `:crop`, `:art`, `:bleed` or `:trim`.
    # @return [Hash]
    def page_box(page_index, box = :media)
      validate_page_index(page_index)
      op = PAGE_BOXES.fetch(box) { raise ::PdfOxide::ArgumentError, "unknown page box #{box.inspect}" }

      out = Array.new(4) { ::FFI::MemoryPointer.new(:float) }
      err = ::FFI::MemoryPointer.new(:int32)
      Bindings.public_send(op, handle, page_index, *out, err)
      raise_for_code(err.read_int32, op.to_s)
      x, y, width, height = out.map(&:read_float)
      { x: x, y: y, width: width, height: height }
    end

    # The document as Word, PowerPoint or Excel bytes (BINARY).
    def to_docx = convert_bytes(:pdf_document_to_docx, 'to_docx')
    def to_pptx = convert_bytes(:pdf_document_to_pptx, 'to_pptx')
    def to_xlsx = convert_bytes(:pdf_document_to_xlsx, 'to_xlsx')

    # The words of a page: each `{ text:, bbox: { x:, y:, width:, height: },
    # font_name:, font_size:, bold: }`.
    # @return [Array<Hash>]
    def words(page_index)
      read_records(page_index, :pdf_document_extract_words, :pdf_oxide_word_list_records,
                   Bindings::WordRecord, :pdf_oxide_word_list_free, 'words') do |r|
        { text: borrowed_string(r[:text]),
          bbox: record_bbox(r),
          font_name: borrowed_string(r[:font_name]),
          font_size: r[:font_size],
          bold: r[:is_bold] != 0 }
      end
    end

    # The text lines of a page: each `{ text:, bbox:, word_count: }`.
    # @return [Array<Hash>]
    def text_lines(page_index)
      read_records(page_index, :pdf_document_extract_text_lines, :pdf_oxide_line_list_records,
                   Bindings::LineRecord, :pdf_oxide_line_list_free, 'text_lines') do |r|
        { text: borrowed_string(r[:text]),
          bbox: record_bbox(r),
          word_count: r[:word_count] }
      end
    end

    # The vector paths of a page: each `{ bbox:, stroke_width:, stroke:,
    # fill:, operation_count: }`.
    # @return [Array<Hash>]
    def paths(page_index)
      read_list(page_index, :pdf_document_extract_paths, :pdf_oxide_path_count, :pdf_oxide_path_list_free,
                'paths') do |list, i, err|
        { bbox: list_bbox(:pdf_oxide_path_get_bbox, list, i, err, 'paths'),
          stroke_width: list_value(:pdf_oxide_path_get_stroke_width, list, i, err, 'paths'),
          stroke: list_value(:pdf_oxide_path_has_stroke, list, i, err, 'paths'),
          fill: list_value(:pdf_oxide_path_has_fill, list, i, err, 'paths'),
          operation_count: list_value(:pdf_oxide_path_get_operation_count, list, i, err, 'paths') }
      end
    end

    # The images a page paints, in paint order, read without decoding any of
    # them: each `{ width:, height:, color_space:, bits_per_component:, bbox:,
    # rotation:, matrix:, inline: }`, the size, colour space and depth the
    # image dictionary declares and where the page paints it. An Indexed image
    # reports the colour space "Indexed".
    # @return [Array<Hash>]
    def page_image_handles(page_index)
      op = 'page_image_handles'
      read_list(page_index, :pdf_document_get_image_handles, :pdf_oxide_image_handle_count,
                :pdf_oxide_image_handle_list_free, op) do |list, i, err|
        space = Bindings.pdf_oxide_image_handle_get_colorspace(list, i, err)
        raise_for_code(err.read_int32, op)
        matrix = ::FFI::MemoryPointer.new(:float, 6)
        Bindings.pdf_oxide_image_handle_get_matrix(list, i, matrix, err)
        raise_for_code(err.read_int32, op)
        { width: list_value(:pdf_oxide_image_handle_get_width, list, i, err, op),
          height: list_value(:pdf_oxide_image_handle_get_height, list, i, err, op),
          color_space: StringMarshaller.from_c_string(space),
          bits_per_component: list_value(:pdf_oxide_image_handle_get_bits_per_component, list, i, err, op),
          bbox: list_bbox(:pdf_oxide_image_handle_get_bbox, list, i, err, op),
          rotation: list_value(:pdf_oxide_image_handle_get_rotation, list, i, err, op),
          matrix: matrix.read_array_of_float(6),
          inline: list_value(:pdf_oxide_image_handle_is_inline, list, i, err, op) }
      end
    end

    # The fonts a page uses, in the C ABI's JSON shape: each Hash has
    # 'name', 'type', 'encoding', 'isEmbedded' and 'isSubset'. One native call
    # for the whole list.
    # @return [Array<Hash>]
    def fonts(page_index)
      list_json(page_index, :pdf_document_get_embedded_fonts, :pdf_oxide_fonts_to_json, :pdf_oxide_font_list_free,
                'fonts')
    end

    # The annotations of a page, in the C ABI's JSON shape (subtype, rect,
    # contents, author, dates, flags, colour, link URI, ...). One native call
    # for the whole list.
    # @return [Array<Hash>]
    def annotations(page_index)
      list_json(page_index, :pdf_document_get_page_annotations, :pdf_oxide_annotations_to_json,
                :pdf_oxide_annotation_list_free, 'annotations')
    end

    # @return [Integer] the number of signatures in the document.
    def signature_count
      err = ::FFI::MemoryPointer.new(:int32)
      n = Bindings.pdf_document_get_signature_count(handle, err)
      raise_for_code(err.read_int32, 'signature_count')
      n
    end

    # The document's signatures; each {Signature} is freed when collected or
    # with {Signature#close}.
    # @return [Array<Signature>]
    def signatures
      Array.new(signature_count) do |i|
        err = ::FFI::MemoryPointer.new(:int32)
        sig = Bindings.pdf_document_get_signature(handle, i, err)
        raise_for_code(err.read_int32, 'signatures')
        raise InternalError.new('signature read returned null', op: 'signatures') if sig.nil? || sig.null?

        Signature.new(sig)
      end
    end

    # The document security store (/DSS) as `{ certs:, crls:, ocsps:,
    # vri_count: }` (DER byte strings), or nil when the document has none.
    # @return [Hash, nil]
    def dss
      err = ::FFI::MemoryPointer.new(:int32)
      store = Bindings.pdf_document_get_dss(handle, err)
      raise_for_code(err.read_int32, 'dss')
      return nil if store.nil? || store.null?

      begin
        { certs: dss_items(store, :pdf_dss_cert_count, :pdf_dss_get_cert),
          crls: dss_items(store, :pdf_dss_crl_count, :pdf_dss_get_crl),
          ocsps: dss_items(store, :pdf_dss_ocsp_count, :pdf_dss_get_ocsp),
          vri_count: Bindings.pdf_dss_vri_count(store) }
      ensure
        Bindings.pdf_dss_free(store)
      end
    end

    # Open a document encrypted to a public key (ISO 32000-1 §7.6.4) with
    # the recipient's DER certificate and PKCS#8 DER private key.
    # @return [Boolean] true once the document is readable (and for a
    #   document that is not encrypted); a key that does not open it raises.
    def authenticate_with_certificate(certificate_der, private_key_der)
      cert, cert_len = NativeCall.byte_buffer(certificate_der)
      key, key_len = NativeCall.byte_buffer(private_key_der)
      err = ::FFI::MemoryPointer.new(:int32)
      ok = Bindings.pdf_document_authenticate_with_certificate(handle, cert, cert_len, key, key_len, err)
      raise_for_code(err.read_int32, 'authenticate_with_certificate')
      ok
    end

    # The page's rotation in degrees (0, 90, 180 or 270).
    #
    # @param page_index [Integer] 0-based page index.
    # @return [Integer]
    def page_rotation(page_index)
      validate_page_index(page_index)
      err = ::FFI::MemoryPointer.new(:int32)
      degrees = Bindings.pdf_page_get_rotation(handle, page_index, err)
      raise_for_code(err.read_int32, 'pdf_page_get_rotation')
      degrees
    end

    # Extract the individual characters of a single page.
    #
    # Each character is a Hash:
    # `{ character:, bbox: { x:, y:, width:, height: }, font_name:, font_size:,
    #    synthetic: }`. `character` is the Unicode codepoint (an Integer);
    # `synthetic` is `true` for a character the library inserted (the space at
    # a `TJ` word gap) and `false` for every character the content stream shows.
    # @param page_index [Integer] 0-based page index.
    # @return [Array<Hash>] one Hash per character, in content order.
    # Each character has :character, :bbox, :font_name, :font_size,
    # :synthetic, :ascent, :descent, :rendered_advance, :matrix (six floats or
    # nil), :sequence, and :font_ascent / :font_descent (the font's own
    # metrics in em, nil when it declares none).
    # @param reading_order [Symbol] :top_to_bottom (default) or
    #   :content_stream (sorted by :sequence); another order raises.
    # @param use_to_unicode [Boolean] true (default), or false to read every
    #   font as one that has no /ToUnicode: by its encoding and by the tables
    #   of its own program. It is for a file whose /ToUnicode is known to be
    #   wrong; where the map is right, the text read without it is poorer.
    def extract_chars(page_index, reading_order: :top_to_bottom, use_to_unicode: true)
      validate_page_index(page_index)
      order = reading_order_code(reading_order)
      raise ::PdfOxide::ArgumentError, "characters have no #{reading_order} order" if [1, 2].include?(order)
      raise ::PdfOxide::ArgumentError, 'use_to_unicode is true or false' unless [true, false].include?(use_to_unicode)

      err = ::FFI::MemoryPointer.new(:int32)
      list = Bindings.pdf_document_extract_chars_with_options(handle, page_index, order, use_to_unicode, err)
      raise_for_code(err.read_int32, 'extract_chars')
      return [] if list.nil? || list.null?

      begin
        each_record(list, :pdf_oxide_char_list_records, Bindings::CharRecord, 'extract_chars') { |r| char_hash(r) }
      ensure
        Bindings.pdf_oxide_char_list_free(list)
      end
    end

    # Extract a structured representation of a single page.
    # Returns the parsed `StructuredPage` JSON as a Hash:
    # `{ "page_index", "page_width", "page_height",
    #    "regions" => [ { "kind", "text", "bbox", "spans", "column_index" } ] }`.
    # @param page [Integer] 0-based page index.
    # @return [Hash] parsed structured page.
    def extract_structured(page)
      validate_page_index(page)
      err = ::FFI::MemoryPointer.new(:int32)
      ptr = Bindings.pdf_document_extract_structured_to_json(handle, page, err)
      raise_for_code(err.read_int32, 'extract_structured')
      json = StringMarshaller.from_c_string(ptr) || ''

      require 'json'
      JSON.parse(json)
    end

    # Auto-routed extraction for a single page (v0.3.51).
    # Returns native text where present, OCR'd text for scanned regions
    # when the `ocr` feature is available, and gracefully falls back to
    # native + empty/partial text when OCR is not available — never
    # raises an "OCR unavailable" error on this path.
    # @param page_index [Integer] 0-based.
    # @return [String] extracted text.
    def extract_text_auto(page_index)
      validate_page_index(page_index)
      err = ::FFI::MemoryPointer.new(:int32)
      ptr = Bindings.pdf_document_extract_text_auto(handle, page_index, err)
      raise_for_code(err.read_int32, 'extract_text_auto')
      StringMarshaller.from_c_string(ptr) || ''
    end

    # This document's structured diagnostics, as a raw JSON array string
    # (`"[]"` when there are none). Non-destructive: a later call returns
    # the same entries plus any raised since.
    #
    # Prefer {#structured_warnings}, which returns records; this is for
    # callers forwarding the wire format verbatim.
    # @return [String] JSON array.
    def structured_warnings_json
      err = ::FFI::MemoryPointer.new(:int32)
      ptr = Bindings.pdf_document_structured_warnings(handle, err)
      raise_for_code(err.read_int32, 'structured_warnings')
      StringMarshaller.from_c_string(ptr) || ''
    end

    # As {#structured_warnings_json}, but drains: the returned entries are
    # removed, so a batch pipeline can read per document without the sink
    # growing across the run.
    # @return [String] JSON array.
    def take_structured_warnings_json
      err = ::FFI::MemoryPointer.new(:int32)
      ptr = Bindings.pdf_document_take_structured_warnings(handle, err)
      raise_for_code(err.read_int32, 'take_structured_warnings')
      StringMarshaller.from_c_string(ptr) || ''
    end

    # The document's structured diagnostics as {Warning} records.
    # Non-destructive: a later call returns the same entries plus any
    # raised since.
    #
    # `category` stays a String, never a Symbol or a frozen constant set:
    # the underlying category set gains members in minor releases, and a
    # token this version has never seen is returned verbatim.
    # @return [Array<Warning>]
    def structured_warnings
      Warning.parse(structured_warnings_json)
    end

    # As {#structured_warnings}, but drains: the returned entries are
    # removed, so a batch pipeline can read per document without the sink
    # growing across the run.
    # @return [Array<Warning>]
    def take_structured_warnings
      Warning.parse(take_structured_warnings_json)
    end

    # Convert one page (or, with no page, every page) to Markdown.
    # @param page_index [Integer, nil]
    # @param options [Hash, nil] ConversionOptions fields by their Rust names
    #   (e.g. include_artifacts: false); an unknown key raises.
    # @return [String] Markdown.
    def to_markdown(page_index = nil, options: nil)
      return convert_with_options(:markdown, page_index, options) unless options.nil?

      page_index.nil? ? MarkdownConverter.to_markdown(self) : MarkdownConverter.to_markdown(self, page_index)
    end

    # Convert one page (or every page) to HTML; options as for {#to_markdown}.
    # @return [String] HTML.
    def to_html(page_index = nil, options: nil)
      return convert_with_options(:html, page_index, options) unless options.nil?

      page_index.nil? ? MarkdownConverter.to_html(self) : MarkdownConverter.to_html(self, page_index)
    end

    # Convert one page (or every page) to plain text; options as for
    # {#to_markdown}.
    # @return [String] plain text.
    def to_plain_text(page_index = nil, options: nil)
      convert_with_options(:plain_text, page_index, options || {})
    end

    # The text spans of a page in reading order: each a Hash with 'text',
    # 'x', 'y', 'width', 'height', the page-space box and 'sequence'.
    # @param reading_order [Symbol] :top_to_bottom (default), :column_aware,
    #   :structure or :content_stream (one span per text run, unmerged, in
    #   drawing order).
    # @return [Array<Hash>]
    def spans(page_index, reading_order: :top_to_bottom)
      validate_page_index(page_index)
      order = reading_order_code(reading_order)
      err = ::FFI::MemoryPointer.new(:int32)
      list = Bindings.pdf_page_get_elements_with_reading_order(handle, page_index, order, err)
      raise_for_code(err.read_int32, 'spans')
      begin
        ptr = Bindings.pdf_oxide_elements_to_json(list, err)
        raise_for_code(err.read_int32, 'spans')
        require 'json'
        JSON.parse(StringMarshaller.from_c_string(ptr) || '[]')
      ensure
        Bindings.pdf_oxide_elements_free(list)
      end
    end

    # The document information with the XMP metadata's precedence applied.
    def effective_metadata
      document_read('effective_metadata', -1, nil)
    end

    # The trailer /ID pair as two base64 strings, or null.
    def file_identifier
      document_read('file_identifier', -1, nil)
    end

    # The optional content properties (/OCProperties), or null.
    def optional_content
      document_read('optional_content', -1, nil)
    end

    # The catalog's additional actions (/AA) as [{event, action}].
    def document_additional_actions
      document_read('document_actions', -1, nil)
    end

    # The /Lock and /SV entries of each signature field.
    def signature_field_constraints
      document_read('signature_field_constraints', -1, nil)
    end

    # The developer extensions the catalog declares (/Extensions).
    def pdf_extensions
      document_read('extensions', -1, nil)
    end

    # The items of a portable collection.
    def collection_items
      document_read('collection_items', -1, nil)
    end

    # The alternate presentations (slide shows).
    def alternate_presentations
      document_read('alternate_presentations', -1, nil)
    end

    # The related-files arrays (/RF) of the embedded files.
    def related_files
      document_read('related_files', -1, nil)
    end

    # The document-level JavaScript as [{name, script}].
    def document_javascript
      document_read('document_javascript', -1, nil)
    end

    # The web capture information, or null.
    def web_capture
      document_read('web_capture', -1, nil)
    end

    # The entries of one name tree, by its key (Dests, AP, JavaScript, Pages,
    # Templates, IDS, URLS, EmbeddedFiles, AlternatePresentations, Renditions).
    # @param tree [String]
    def name_tree(tree)
      document_read('name_tree', -1, tree.to_s)
    end

    # The structure element with this /ID, or null.
    # @param id [String]
    def structure_element_by_id(id)
      document_read('structure_element', -1, id.to_s)
    end

    # The associated files (/AF) of a page, or of the document when no page is given.
    # @param page_index [Integer, nil]
    def associated_files(page_index = nil)
      validate_page_index(page_index) unless page_index.nil?
      document_read('associated_files', page_index || -1, nil)
    end

    # The page-piece data (/PieceInfo) of a page, or of the document when no page is given.
    # @param page_index [Integer, nil]
    def piece_info(page_index = nil)
      validate_page_index(page_index) unless page_index.nil?
      document_read('piece_info', page_index || -1, nil)
    end

    # The page's own XMP metadata, or null.
    # @param page_index [Integer]
    def page_xmp_metadata(page_index)
      validate_page_index(page_index)
      document_read('xmp_metadata', page_index, nil)
    end

    # The page's thumbnail as {width, height, png}, or null.
    # @param page_index [Integer]
    def page_thumbnail(page_index)
      validate_page_index(page_index)
      document_read('thumbnail', page_index, nil)
    end

    # The page's transition (/Trans), or null.
    # @param page_index [Integer]
    def page_transition(page_index)
      validate_page_index(page_index)
      document_read('transition', page_index, nil)
    end

    # The page's user unit (/UserUnit, 1 when absent).
    # @param page_index [Integer]
    def page_user_unit(page_index)
      validate_page_index(page_index)
      document_read('user_unit', page_index, nil)
    end

    # The page's tab order (/Tabs), or null.
    # @param page_index [Integer]
    def page_tab_order(page_index)
      validate_page_index(page_index)
      document_read('tab_order', page_index, nil)
    end

    # The page's display duration in seconds (/Dur), or null.
    # @param page_index [Integer]
    def page_display_duration(page_index)
      validate_page_index(page_index)
      document_read('display_duration', page_index, nil)
    end

    # The page's modification date (/LastModified), or null.
    # @param page_index [Integer]
    def page_last_modified(page_index)
      validate_page_index(page_index)
      document_read('last_modified', page_index, nil)
    end

    # The font descriptors of the page's fonts.
    # @param page_index [Integer]
    def page_font_descriptors(page_index)
      validate_page_index(page_index)
      document_read('font_descriptors', page_index, nil)
    end

    # The page's viewports (/VP) and their measures.
    # @param page_index [Integer]
    def page_viewports(page_index)
      validate_page_index(page_index)
      document_read('viewports', page_index, nil)
    end

    # The page's separation information, or null.
    # @param page_index [Integer]
    def separation_info(page_index)
      validate_page_index(page_index)
      document_read('separation_info', page_index, nil)
    end

    # The page's box colour information, or null.
    # @param page_index [Integer]
    def page_box_color_info(page_index)
      validate_page_index(page_index)
      document_read('box_color_info', page_index, nil)
    end

    # The page's additional actions (/AA) as [{event, action}].
    # @param page_index [Integer]
    def page_additional_actions(page_index)
      validate_page_index(page_index)
      document_read('page_actions', page_index, nil)
    end

    # The page's 3D annotations.
    # @param page_index [Integer]
    def three_d(page_index)
      validate_page_index(page_index)
      document_read('three_d', page_index, nil)
    end

    # The page's rich media annotations.
    # @param page_index [Integer]
    def rich_media(page_index)
      validate_page_index(page_index)
      document_read('rich_media', page_index, nil)
    end

    # One read of the C ABI's pdf_document_read_json, parsed (byte strings as
    # base64 text).
    def document_read(name, page_index, arg)
      err = ::FFI::MemoryPointer.new(:int32)
      ptr = Bindings.pdf_document_read_json(handle, name, page_index, arg, err)
      raise_for_code(err.read_int32, name)
      require 'json'
      JSON.parse(StringMarshaller.from_c_string(ptr) || 'null')
    end
    private :document_read

    # One _with_options conversion; a nil page converts every page.
    def convert_with_options(kind, page_index, options)
      require 'json'
      json = JSON.generate(options.to_h)
      err = ::FFI::MemoryPointer.new(:int32)
      ptr =
        if page_index.nil?
          Bindings.public_send(:"pdf_document_to_#{kind}_all_with_options", handle, json, err)
        else
          validate_page_index(page_index)
          Bindings.public_send(:"pdf_document_to_#{kind}_with_options", handle, page_index, json, err)
        end
      raise_for_code(err.read_int32, "to_#{kind}")
      StringMarshaller.from_c_string(ptr) || ''
    end
    private :convert_with_options

    # Search this document.
    # @param query [String] literal text (or regex when `regex: true`).
    # @param case_sensitive [Boolean]
    # @param regex [Boolean] interpret query as a regex.
    # @return [Array<Hash>] each match has keys :page, :text, :bbox
    #   (where :bbox is a Hash with :x, :y, :width, :height), :span_boxes
    #   (one such Hash per text run the match touches, so one per line;
    #   :bbox is their union) and :bbox_from_glyphs (false when a run kept
    #   its whole box because its glyph positions were not recorded).
    def search(query, case_sensitive: false, regex: false)
      raise ::PdfOxide::ArgumentError, 'query cannot be nil' if query.nil?
      # The C ABI searches for literal text only; there is no regex search to
      # call, so a regex request is refused rather than answered as literal.
      raise UnsupportedFeatureError, 'regex search is not available through the C ABI' if regex

      err = ::FFI::MemoryPointer.new(:int32)
      query_utf8 = StringMarshaller.to_utf8(query)
      results = Bindings.pdf_document_search_all(handle, query_utf8, case_sensitive, err)
      raise_for_code(err.read_int32, 'search')
      parse_search_results(results)
    end

    # Build the search index for every page up front, instead of the
    # lazy per-page build {#search} otherwise does on first use.
    def prepare_search
      err = ::FFI::MemoryPointer.new(:int32)
      Bindings.pdf_document_prepare_search(handle, err)
      raise_for_code(err.read_int32, 'prepare_search')
      nil
    end

    # Drop the cached search index, if any, freeing its memory.
    # {#search} rebuilds it lazily on next use.
    def clear_search_index
      err = ::FFI::MemoryPointer.new(:int32)
      Bindings.pdf_document_clear_search_index(handle, err)
      raise_for_code(err.read_int32, 'clear_search_index')
      nil
    end

    # @return [Array<Hash>] AcroForm fields as an array of `{name:, value:, type:, page:}`
    #   hashes.  v0.3.55 limitation: per-field `page` is -1 because
    #   pdf_oxide's form extractor doesn't yet surface per-field page
    #   placement; field is identified by `name`. A document without a
    #   form gives `[]`; a library error raises.
    def form_fields
      err = ::FFI::MemoryPointer.new(:int32)
      list = Bindings.pdf_document_get_form_fields(handle, err)
      raise_for_code(err.read_int32, 'form_fields')
      return [] if list.nil? || list.null?

      begin
        Array.new(Bindings.pdf_oxide_form_field_count(list)) do |i|
          {
            name: form_field_text(:pdf_oxide_form_field_get_name, list, i),
            value: form_field_text(:pdf_oxide_form_field_get_value, list, i),
            type: form_field_text(:pdf_oxide_form_field_get_type, list, i),
            page: -1
          }
        end
      ensure
        Bindings.pdf_oxide_form_field_list_free(list)
      end
    end

    private def form_field_text(accessor, list, index)
      err = ::FFI::MemoryPointer.new(:int32)
      text = StringMarshaller.from_c_string(Bindings.public_send(accessor, list, index, err))
      raise_for_code(err.read_int32, accessor.to_s)
      text
    end

    # Render a single page to PNG bytes at the supplied DPI.
    # @param page_index [Integer]
    # @param dpi [Integer] resolution (default 150).
    # @return [String] PNG-encoded image bytes (BINARY).
    def render(page_index, dpi: 150)
      validate_page_index(page_index)
      err = ::FFI::MemoryPointer.new(:int32)
      img_ptr = Bindings.pdf_render_page_zoom(handle, page_index, dpi.to_f / 72.0, 0, err)
      raise_for_code(err.read_int32, 'render')
      raise InternalError, 'render returned null' if img_ptr.nil? || img_ptr.null?

      # Read length + bytes via rendered image helpers.  The cdylib
      # exposes `pdf_oxide_rendered_image_*` accessors; the simpler
      # path is the byte-buffer accessor introduced for v0.3.5x.
      bytes = read_rendered_image_bytes(img_ptr)
      Bindings.pdf_rendered_image_free(img_ptr) if Bindings.respond_to?(:pdf_rendered_image_free)
      bytes.b # binary-encoded copy (never mutates; read_* may return a frozen empty string)
    end

    # Render a single page with the full RenderOptions surface plus
    # Optional-Content-Group (OCG) layer filtering.
    #
    # @param page_index [Integer]
    # @param dpi [Integer] resolution (default 150).
    # @param format [Integer] 0 = PNG, 1 = JPEG.
    # @param background [Array(Float,Float,Float,Float)] RGBA, each 0.0..1.0.
    # @param transparent [Boolean] drop the background fill entirely.
    # @param render_annotations [Boolean] paint annotation appearances.
    # @param jpeg_quality [Integer] 1..100 (only used when format == 1).
    # @param excluded_layers [Array<String>] OCG `/Name`s to suppress.
    # @return [String] encoded image bytes (BINARY).
    def render_with_layers(page_index, dpi: 150, format: 0,
                           background: [1.0, 1.0, 1.0, 1.0], transparent: false,
                           render_annotations: true, jpeg_quality: 90,
                           excluded_layers: [])
      validate_page_index(page_index)
      bg_r, bg_g, bg_b, bg_a = background
      names = Array(excluded_layers).map(&:to_s)

      # Build a NULL-terminated-string array (char *const *).
      names_ptr = ::FFI::Pointer::NULL
      unless names.empty?
        str_ptrs = names.map { |n| StringMarshaller.to_c_string(n) }
        names_ptr = ::FFI::MemoryPointer.new(:pointer, str_ptrs.length)
        names_ptr.write_array_of_pointer(str_ptrs)
      end

      err = ::FFI::MemoryPointer.new(:int32)
      img_ptr = Bindings.pdf_render_page_with_options_ex(
        handle, page_index, dpi, format,
        bg_r.to_f, bg_g.to_f, bg_b.to_f, bg_a.to_f,
        transparent ? 1 : 0, render_annotations ? 1 : 0, jpeg_quality,
        names_ptr, names.length, err
      )
      raise_for_code(err.read_int32, 'render_with_layers')
      raise InternalError, 'render_with_layers returned null' if img_ptr.nil? || img_ptr.null?

      bytes = read_rendered_image_bytes(img_ptr)
      Bindings.pdf_rendered_image_free(img_ptr) if Bindings.respond_to?(:pdf_rendered_image_free)
      bytes.b # binary-encoded copy (never mutates; read_* may return a frozen empty string)
    end

    # @return [PdfPage] a lightweight view of the page at `index`.
    #   The page borrows from this document; using it after the doc
    #   closes raises `InvalidStateError`.
    def page(index)
      validate_page_index(index)
      PdfPage.new(self, index)
    end

    # @return [Array<PdfPage>] every page in the document (eager).
    def pages
      n = page_count
      Array.new(n) { |i| PdfPage.new(self, i) }
    end

    # Convenience accessor: get the configured {AutoExtractor} for this doc.
    # @return [AutoExtractor]
    def auto_extractor
      @auto_extractor ||= AutoExtractor.new(self)
    end

    # Free the native handle.  Idempotent — calling more than once is a
    # no-op, not a crash.  Safe to call from an ensure block.
    def close
      return if @closed

      h = @handle
      @handle = nil
      @closed = true
      # Defuse the finalizer (was @tracker[0] == @handle).
      @tracker[0] = nil if @tracker
      Bindings.pdf_document_free(h) if h && !h.null?
    end

    # @return [Boolean] true if {#close} has not been called.
    def open?
      !@closed
    end

    # @return [Boolean] true after {#close}.
    def closed?
      @closed
    end

    # Finalizer for GC cleanup.  The mutable tracker lets explicit
    # `#close` zero out the handle so a follow-up GC pass doesn't
    # double-free (the cdylib's `pdf_document_free` is not idempotent
    # on the same pointer).
    # @api private
    def self.finalizer(tracker)
      proc do
        handle = tracker[0]
        if handle && !handle.null?
          Bindings.pdf_document_free(handle)
          tracker[0] = nil
        end
      end
    end

    private

    def convert_bytes(fn, op)
      len = ::FFI::MemoryPointer.new(:size_t)
      err = ::FFI::MemoryPointer.new(:int32)
      ptr = Bindings.public_send(fn, handle, len, err)
      raise_for_code(err.read_int32, op)
      raise InternalError.new("#{op} returned no bytes", op: op) if ptr.nil? || ptr.null?

      begin
        ptr.read_bytes(len.read(:size_t)).b
      ensure
        Bindings.free_bytes(ptr)
      end
    end

    # Read a page's native list with one block call per item, then free it.
    def read_list(page_index, open_fn, count_fn, free_fn, op)
      validate_page_index(page_index)
      err = ::FFI::MemoryPointer.new(:int32)
      list = Bindings.public_send(open_fn, handle, page_index, err)
      raise_for_code(err.read_int32, op)
      return [] if list.nil? || list.null?

      begin
        Array.new(Bindings.public_send(count_fn, list)) { |i| yield list, i, err }
      ensure
        Bindings.public_send(free_fn, list)
      end
    end

    def list_value(fn, list, index, err, op)
      value = Bindings.public_send(fn, list, index, err)
      raise_for_code(err.read_int32, op)
      value
    end

    def list_bbox(fn, list, index, err, op)
      out = Array.new(4) { ::FFI::MemoryPointer.new(:float) }
      Bindings.public_send(fn, list, index, *out, err)
      raise_for_code(err.read_int32, op)
      x, y, width, height = out.map(&:read_float)
      { x: x, y: y, width: width, height: height }
    end

    # A page's native list read in one call, as records of `struct_class`,
    # each turned into a value by the block.
    def read_records(page_index, open_fn, records_fn, struct_class, free_fn, op, &block)
      validate_page_index(page_index)
      err = ::FFI::MemoryPointer.new(:int32)
      list = Bindings.public_send(open_fn, handle, page_index, err)
      raise_for_code(err.read_int32, op)
      return [] if list.nil? || list.null?

      begin
        each_record(list, records_fn, struct_class, op, &block)
      ensure
        Bindings.public_send(free_fn, list)
      end
    end

    # Every record of an open list, each turned into a value by the block.
    def each_record(list, records_fn, struct_class, op)
      err = ::FFI::MemoryPointer.new(:int32)
      count = ::FFI::MemoryPointer.new(:int32)
      base = Bindings.public_send(records_fn, list, count, err)
      raise_for_code(err.read_int32, op)
      Array.new(count.read_int32) { |i| yield struct_class.new(base + (i * struct_class.size)) }
    end

    # A string borrowed from a list (a `StrRecord`), or nil when absent.
    def borrowed_string(str)
      ptr = str[:ptr]
      return nil if ptr.null?

      ptr.read_bytes(str[:len]).force_encoding('UTF-8')
    end

    # A record's box as `{ x:, y:, width:, height: }`.
    def record_bbox(r)
      { x: r[:x], y: r[:y], width: r[:width], height: r[:height] }
    end

    # A page's native list serialised by the library in one call.
    def list_json(page_index, open_fn, json_fn, free_fn, op)
      validate_page_index(page_index)
      err = ::FFI::MemoryPointer.new(:int32)
      list = Bindings.public_send(open_fn, handle, page_index, err)
      raise_for_code(err.read_int32, op)
      return [] if list.nil? || list.null?

      begin
        ptr = Bindings.public_send(json_fn, list, err)
        raise_for_code(err.read_int32, op)
        require 'json'
        JSON.parse(StringMarshaller.from_c_string(ptr) || raise(InternalError.new("#{op} returned no JSON", op: op)))
      ensure
        Bindings.public_send(free_fn, list)
      end
    end

    def dss_items(store, count_fn, get_fn)
      Array.new(Bindings.public_send(count_fn, store)) do |i|
        len = ::FFI::MemoryPointer.new(:size_t)
        err = ::FFI::MemoryPointer.new(:int32)
        ptr = Bindings.public_send(get_fn, store, i, len, err)
        raise_for_code(err.read_int32, 'dss')
        raise InternalError.new('a DSS entry read returned no bytes', op: 'dss') if ptr.nil? || ptr.null?

        begin
          ptr.read_bytes(len.read(:size_t)).b
        ensure
          Bindings.free_bytes(ptr)
        end
      end
    end

    # Call a C ABI function returning an owned JSON string and parse it.
    def read_json(function, op)
      err = ::FFI::MemoryPointer.new(:int32)
      ptr = Bindings.public_send(function, handle, err)
      raise_for_code(err.read_int32, op)
      require 'json'
      JSON.parse(StringMarshaller.from_c_string(ptr) || 'null')
    end

    def open_native(source)
      source = Source.normalize(source)
      err = ::FFI::MemoryPointer.new(:int32)
      handle, path =
        # Bytes first: PDF bytes contain NUL bytes, on which File.exist?
        # raises ("path name contains null byte"), and a header may follow
        # leading bytes (Source.pdf_bytes?).
        if Source.pdf_bytes?(source)
          # in-memory PDF bytes
          buf = source.dup.force_encoding(Encoding::BINARY)
          mem = ::FFI::MemoryPointer.new(:uint8, buf.bytesize)
          mem.write_bytes(buf, 0, buf.bytesize)
          [Bindings.pdf_document_open_from_bytes(mem, buf.bytesize, err), '<in-memory>']
        elsif source.is_a?(String) && Source.file?(source)
          [Bindings.pdf_document_open(File.absolute_path(source), err), File.absolute_path(source)]
        else
          raise FileNotFoundError, Source.not_found_message(source)
        end

      code = err.read_int32
      raise_for_code(code, 'open') if code != 0
      raise ParseError, 'pdf_document_open returned null' if handle.nil? || handle.null?

      [path, handle]
    end

    def validate_page_index(idx)
      raise ::PdfOxide::ArgumentError, 'page_index must be an Integer' unless idx.is_a?(Integer)
      raise ::PdfOxide::ArgumentError, 'page_index must be >= 0' if idx.negative?
      # The C ABI takes an int32_t page index.
      raise ::PdfOxide::ArgumentError, "page_index #{idx} is out of range" if idx > 0x7FFF_FFFF

      # Skip page_count check unless we're already open — Java does the
      # range check via IndexOutOfBoundsException at the JNI seam.  Ruby's
      # range check is best-effort to give a clean error before the C call.
    end

    # One character record as the Hash {#extract_chars} answers.
    def char_hash(r)
      { character: r[:character],
        bbox: record_bbox(r),
        font_name: borrowed_string(r[:font_name]) || '',
        font_size: r[:font_size],
        synthetic: r[:synthetic] != 0,
        ascent: r[:ascent],
        descent: r[:descent],
        rendered_advance: r[:rendered_advance],
        sequence: r[:sequence],
        matrix: r[:has_matrix] != 0 ? r[:matrix].to_a : nil,
        font_ascent: r[:has_font_ascent] != 0 ? r[:font_ascent] : nil,
        font_descent: r[:has_font_descent] != 0 ? r[:font_descent] : nil,
        color: r[:color].to_a,
        stroke_color: r[:has_stroke_color] != 0 ? r[:stroke_color].to_a : nil,
        render_mode: r[:render_mode] }
    end

    READING_ORDERS = { top_to_bottom: 0, column_aware: 1, structure: 2, content_stream: 3 }.freeze
    private_constant :READING_ORDERS

    # The C ABI value of a reading order; raises on one it does not define.
    def reading_order_code(order)
      READING_ORDERS.fetch(order.to_sym) do
        raise ::PdfOxide::ArgumentError, "unknown reading order #{order.inspect}"
      end
    end

    # Raise when a search-result read reported a non-success code.
    def check_search_read(err, operation)
      code = err.read_int32
      raise SearchError.new("#{operation} failed (#{code})", code: code, op: operation) if code != 0
    end

    # The matches of a search result list, read with one native call
    # (pdf_oxide_search_results_to_json); the list is freed.
    def parse_search_results(results_handle)
      return [] if results_handle.nil? || results_handle.null?

      begin
        err = ::FFI::MemoryPointer.new(:int32)
        ptr = Bindings.pdf_oxide_search_results_to_json(results_handle, err)
        check_search_read(err, 'search_results_to_json')
        json = StringMarshaller.from_c_string(ptr)
        raise SearchError.new('search_results_to_json returned no JSON', op: 'search_results_to_json') if json.nil?

        require 'json'
        JSON.parse(json).map do |m|
          { page: m.fetch('page'), text: m.fetch('text'),
            bbox: { x: m.fetch('x'), y: m.fetch('y'), width: m.fetch('width'), height: m.fetch('height') },
            # One box per text run the match touches (so one per line);
            # `bbox` is their union.
            span_boxes: m.fetch('span_boxes').map do |b|
              { x: b.fetch('x'), y: b.fetch('y'), width: b.fetch('width'), height: b.fetch('height') }
            end,
            bbox_from_glyphs: m.fetch('bbox_from_glyphs') }
        end
      ensure
        Bindings.pdf_oxide_search_result_free(results_handle)
      end
    end

    def read_rendered_image_bytes(img_ptr)
      # The cdylib exposes the rendered-image byte buffer through
      # pdf_get_rendered_image_data (data_len is *mut i32, not size_t);
      # the caller owns the returned buffer and must free it via
      # free_bytes.
      len_ptr = ::FFI::MemoryPointer.new(:int32)
      err = ::FFI::MemoryPointer.new(:int32)
      buf = Bindings.pdf_get_rendered_image_data(img_ptr, len_ptr, err)
      raise_for_code(err.read_int32, 'render_bytes')
      return '' if buf.nil? || buf.null?

      bytes = buf.read_string(len_ptr.read_int32)
      Bindings.free_bytes(buf)
      bytes
    end

    # Map a cdylib error code (`int32_t *err`) to the matching Ruby
    # exception. MUST stay byte-for-byte identical to src/ffi.rs:98-106
    # — the same 9-code surface the PHP, C#, and Go bindings use.
    #
    # Pre-v0.3.55 had alphabetical-natural mapping
    # ({@code 4 => StateError, 5 => a permission error, 6 =>
    #  UnsupportedFeatureError, 8 => SignatureError, …}) which silently
    # mismapped against the cdylib's wire format — cdylib returned 4
    # (ERR_EXTRACTION) and Ruby raised StateError; returned 8
    # (ERR_UNSUPPORTED) and Ruby raised SignatureError. Same bug C#
    # already fixed in an earlier release; this brings Ruby into
    # line with PHP's ErrorHandler::createException (1-to-1 dispatch).
    def raise_for_code(code, op)
      return if code.zero?

      klass = case code
              when 1 then ::PdfOxide::ArgumentError           # ERR_INVALID_ARG
              when 2 then ::PdfOxide::IoError                 # ERR_IO
              when 3 then ::PdfOxide::ParseError              # ERR_PARSE
              when 4 then ::PdfOxide::ParseError              # ERR_EXTRACTION
              when 5 then ::PdfOxide::InternalError           # ERR_INTERNAL
              when 6 then ::PdfOxide::ArgumentError           # ERR_INVALID_PAGE
              when 7 then ::PdfOxide::SearchError             # ERR_SEARCH
              when 8 then ::PdfOxide::UnsupportedFeatureError # _ERR_UNSUPPORTED
              else ::PdfOxide::InternalError
              end
      raise klass.new("#{op} failed (error code #{code})", code: code, op: op)
    end
  end
end
