# frozen_string_literal: true

module PdfOxide
  # Native-call helpers shared by the handle classes outside {PdfDocument}.
  # @api private
  module NativeCall
    module_function

    # The exception class for a C ABI error code, as {PdfDocument} maps it.
    def error_class(code)
      case code
      when 1, 6 then ::PdfOxide::ArgumentError
      when 2 then ::PdfOxide::IoError
      when 3, 4 then ::PdfOxide::ParseError
      when 7 then ::PdfOxide::SearchError
      when 8 then ::PdfOxide::UnsupportedFeatureError
      else ::PdfOxide::InternalError
      end
    end

    # Raise for a non-zero code; a failure the library reports with code 0
    # (a status of -1, a null result) raises as an internal error.
    def raise_for(code, op)
      code = 5 if code.zero?
      raise error_class(code).new("#{op} failed (error code #{code})", code: code, op: op)
    end

    # Call `fn` with the arguments and an error-code out-pointer; raise when
    # the code is non-zero. Returns the function's result.
    def call(fn, op, *args)
      err = ::FFI::MemoryPointer.new(:int32)
      result = Bindings.public_send(fn, *args, err)
      code = err.read_int32
      raise_for(code, op) unless code.zero?
      result
    end

    # Call a function that returns an int32 status (0 on success).
    def status(fn, op, *args)
      err = ::FFI::MemoryPointer.new(:int32)
      rc = Bindings.public_send(fn, *args, err)
      code = err.read_int32
      raise_for(code, op) if rc != 0 || !code.zero?
      nil
    end

    # Call a function that returns caller-owned bytes through a size_t
    # out-length; the bytes are copied and the native buffer freed.
    def bytes(fn, op, *args)
      len = ::FFI::MemoryPointer.new(:size_t)
      err = ::FFI::MemoryPointer.new(:int32)
      ptr = Bindings.public_send(fn, *args, len, err)
      code = err.read_int32
      raise_for(code, op) if !code.zero? || ptr.nil? || ptr.null?
      begin
        ptr.read_bytes(len.read(:size_t)).b
      ensure
        Bindings.free_bytes(ptr)
      end
    end

    # A caller-owned C string as a Ruby String (nil for NULL), freed.
    def take_string(ptr)
      StringMarshaller.from_c_string(ptr)
    end

    # Native memory holding `bytes`, for a `const uint8_t *` argument.
    def byte_buffer(bytes)
      binary = bytes.to_s.b
      mem = ::FFI::MemoryPointer.new(:uint8, [binary.bytesize, 1].max)
      mem.put_bytes(0, binary)
      [mem, binary.bytesize]
    end

    # A `const char *const *` array; the strings stay referenced by the
    # returned holder for the duration of the call.
    def string_array(strings)
      raise ::PdfOxide::ArgumentError, 'expected an Array of strings' unless strings.is_a?(Array)
      if strings.any? { |s| s.is_a?(Array) || s.is_a?(Hash) }
        raise ::PdfOxide::ArgumentError, 'expected an Array of strings, not nested collections'
      end

      ptrs = strings.map { |s| ::FFI::MemoryPointer.from_string(s.to_s) }
      mem = ::FFI::MemoryPointer.new(:pointer, [ptrs.length, 1].max)
      mem.write_array_of_pointer(ptrs) unless ptrs.empty?
      [mem, ptrs]
    end

    def float_array(values)
      mem = ::FFI::MemoryPointer.new(:float, [values.length, 1].max)
      mem.write_array_of_float(values.map(&:to_f)) unless values.empty?
      mem
    end

    def int32_array(values)
      mem = ::FFI::MemoryPointer.new(:int32, [values.length, 1].max)
      mem.write_array_of_int32(values) unless values.empty?
      mem
    end

    # A size_t argument: a non-negative Integer, or PdfOxide::ArgumentError.
    def size_arg(value, what)
      return value if value.is_a?(Integer) && !value.negative?

      raise ::PdfOxide::ArgumentError, "#{what} must be a non-negative Integer, got #{value.inspect}"
    end

    def size_t_array(values)
      mem = ::FFI::MemoryPointer.new(:size_t, [values.length, 1].max)
      values.each_with_index { |v, i| mem.put(:size_t, i * ::FFI.type_size(:size_t), v) }
      mem
    end
  end

  # A TrueType/OpenType font to embed with {DocumentBuilder#register_embedded_font}.
  # Registering hands the font to the builder; an unregistered font is freed
  # by {#close}.
  class EmbeddedFont
    # @param path [String] a .ttf or .otf file.
    # @return [EmbeddedFont]
    def self.from_file(path)
      raise ::PdfOxide::ArgumentError, 'path cannot be empty' if path.nil? || path.empty?

      handle = NativeCall.call(:pdf_embedded_font_from_file, 'EmbeddedFont.from_file', path)
      NativeCall.raise_for(0, 'EmbeddedFont.from_file') if handle.nil? || handle.null?
      new(handle)
    end

    # @param data [String] the font program's bytes.
    # @param name [String, nil] the name to give the font; nil uses the
    #   font's own.
    # @return [EmbeddedFont]
    def self.from_bytes(data, name: nil)
      raise ::PdfOxide::ArgumentError, 'data cannot be empty' if data.nil? || data.empty?

      mem, len = NativeCall.byte_buffer(data)
      handle = NativeCall.call(:pdf_embedded_font_from_bytes, 'EmbeddedFont.from_bytes', mem, len, name)
      NativeCall.raise_for(0, 'EmbeddedFont.from_bytes') if handle.nil? || handle.null?
      new(handle)
    end

    # @api private
    def initialize(handle)
      @tracker = [handle]
      ObjectSpace.define_finalizer(self, self.class.finalizer(@tracker))
    end

    # @api private The native handle; the builder takes it on registration.
    def handle
      h = @tracker[0]
      raise InvalidStateError, 'EmbeddedFont has been closed or registered' if h.nil?

      h
    end

    # @api private Called once a builder owns the font.
    def consumed!
      @tracker[0] = nil
    end

    # Free the font unless a builder owns it. Idempotent.
    def close
      h = @tracker[0]
      @tracker[0] = nil
      Bindings.pdf_embedded_font_free(h) if h
      nil
    end

    # @return [Boolean]
    def closed?
      @tracker[0].nil?
    end

    # @api private
    def self.finalizer(tracker)
      proc do
        h = tracker[0]
        tracker[0] = nil
        Bindings.pdf_embedded_font_free(h) if h
      end
    end
  end

  # Builds a PDF page by page (the C ABI's document builder). Each setter
  # returns the builder; {#a4_page}, {#letter_page} and {#page} open a
  # {PageBuilder}. {#build}, {#save}, {#save_encrypted} and
  # {#to_bytes_encrypted} use up the builder's content, so a builder builds
  # once. Close it with {#close} or use the block form of {.create}.
  #
  #   bytes = PdfOxide::DocumentBuilder.create do |b|
  #     b.set_title('Report')
  #     b.a4_page { |pg| pg.font('Helvetica', 12).at(72, 760).heading(1, 'Report') }
  #     b.build
  #   end
  class DocumentBuilder
    # @yield [DocumentBuilder] the builder, closed when the block returns.
    # @return [DocumentBuilder, Object] the builder, or the block's value.
    def self.create
      handle = NativeCall.call(:pdf_document_builder_create, 'DocumentBuilder.create')
      NativeCall.raise_for(0, 'DocumentBuilder.create') if handle.nil? || handle.null?
      builder = new(handle)
      return builder unless block_given?

      begin
        yield builder
      ensure
        builder.close
      end
    end

    # @api private (use {.create})
    def initialize(handle)
      @tracker = [handle]
      ObjectSpace.define_finalizer(self, self.class.finalizer(@tracker))
    end

    # @api private
    def handle
      h = @tracker[0]
      raise InvalidStateError, 'DocumentBuilder has been closed' if h.nil?

      h
    end

    # Document information entries.
    def set_title(title) = set_string(:pdf_document_builder_set_title, title, 'set_title')
    def set_author(author) = set_string(:pdf_document_builder_set_author, author, 'set_author')
    def set_subject(subject) = set_string(:pdf_document_builder_set_subject, subject, 'set_subject')
    def set_keywords(keywords) = set_string(:pdf_document_builder_set_keywords, keywords, 'set_keywords')
    def set_creator(creator) = set_string(:pdf_document_builder_set_creator, creator, 'set_creator')

    # JavaScript run when the document opens (the catalog's /OpenAction).
    def on_open(script) = set_string(:pdf_document_builder_on_open, script, 'on_open')

    # The document's natural language (/Lang), e.g. "en-US".
    def language(lang) = set_string(:pdf_document_builder_language, lang, 'language')

    # Write a tagged PDF/UA-1 document.
    def tagged_pdf_ua1
      NativeCall.status(:pdf_document_builder_tagged_pdf_ua1, 'tagged_pdf_ua1', handle)
      self
    end

    # Map a custom structure type to a standard one (/RoleMap).
    def role_map(custom, standard)
      NativeCall.status(:pdf_document_builder_role_map, 'role_map', handle, custom.to_s, standard.to_s)
      self
    end

    # Register `font` under `name` for {PageBuilder#font}. The builder takes
    # the font; on failure it stays the caller's.
    def register_embedded_font(name, font)
      raise ::PdfOxide::ArgumentError, 'font must be an EmbeddedFont' unless font.is_a?(EmbeddedFont)

      NativeCall.status(:pdf_document_builder_register_embedded_font, 'register_embedded_font',
                        handle, name.to_s, font.handle)
      font.consumed!
      self
    end

    # Register a named destination: `name` goes to the 0-based page
    # `page_index`. A page's {PageBuilder#link_named} must name a registered
    # destination, or building fails.
    def named_destination(name, page_index)
      unless page_index.is_a?(Integer) && page_index >= 0
        raise ::PdfOxide::ArgumentError, 'page_index must be a non-negative Integer'
      end

      NativeCall.status(:pdf_document_builder_named_destination, 'named_destination', handle, name.to_s, page_index)
      self
    end

    # Open an A4 page. With a block, the page is passed in, committed when
    # the block returns, and the builder is returned; without one, the open
    # {PageBuilder} is returned and must end with {PageBuilder#done}.
    def a4_page(&block) = open_page(:pdf_document_builder_a4_page, 'a4_page', [], &block)

    # Open a US Letter page; see {#a4_page}.
    def letter_page(&block) = open_page(:pdf_document_builder_letter_page, 'letter_page', [], &block)

    # Open a page of `width` x `height` points; see {#a4_page}.
    def page(width, height, &block)
      open_page(:pdf_document_builder_page, 'page', [width.to_f, height.to_f], &block)
    end

    # @return [String] the PDF's bytes (BINARY).
    def build = NativeCall.bytes(:pdf_document_builder_build, 'build', handle)

    # Write the PDF to `path`.
    def save(path)
      NativeCall.status(:pdf_document_builder_save, 'save', handle, path.to_s)
      path
    end

    # Write the PDF encrypted (AES-256) to `path`.
    def save_encrypted(path, user_password, owner_password)
      NativeCall.status(:pdf_document_builder_save_encrypted, 'save_encrypted', handle, path.to_s,
                        user_password.to_s, owner_password.to_s)
      path
    end

    # @return [String] the encrypted PDF's bytes (BINARY).
    def to_bytes_encrypted(user_password, owner_password)
      NativeCall.bytes(:pdf_document_builder_to_bytes_encrypted, 'to_bytes_encrypted', handle,
                       user_password.to_s, owner_password.to_s)
    end

    # Free the builder. Idempotent.
    def close
      h = @tracker[0]
      @tracker[0] = nil
      Bindings.pdf_document_builder_free(h) if h
      nil
    end

    # @return [Boolean]
    def closed?
      @tracker[0].nil?
    end

    # @api private
    def self.finalizer(tracker)
      proc do
        h = tracker[0]
        tracker[0] = nil
        Bindings.pdf_document_builder_free(h) if h
      end
    end

    private

    def set_string(fn, value, op)
      NativeCall.status(fn, op, handle, value.to_s)
      self
    end

    def open_page(fn, op, args)
      ph = NativeCall.call(fn, op, handle, *args)
      NativeCall.raise_for(0, op) if ph.nil? || ph.null?
      page = PageBuilder.new(ph, self)
      return page unless block_given?

      begin
        yield page
        page.done unless page.closed?
      ensure
        page.close
      end
      self
    end
  end

  # One page of a {DocumentBuilder}. Each call buffers an operation and
  # returns the page; {#done} commits the page to its builder. Coordinates
  # are PDF points from the page's lower-left corner; colours are 0..1.
  class PageBuilder
    ALIGN = { left: 0, center: 1, right: 2 }.freeze
    BARCODE = { code128: 0, code39: 1, ean13: 2, ean8: 3, upca: 4, itf: 5, code93: 6, codabar: 7 }.freeze

    # @api private (opened by {DocumentBuilder})
    def initialize(handle, builder)
      @tracker = [handle]
      @builder = builder
      ObjectSpace.define_finalizer(self, self.class.finalizer(@tracker))
    end

    # @api private
    def handle
      h = @tracker[0]
      raise InvalidStateError, 'PageBuilder is done or closed' if h.nil?

      h
    end

    # Text.
    def font(name, size) = op(:pdf_page_builder_font, 'font', name.to_s, size.to_f)
    def at(x, y) = op(:pdf_page_builder_at, 'at', x.to_f, y.to_f)
    def text(text) = op(:pdf_page_builder_text, 'text', text.to_s)

    def heading(level, text)
      raise ::PdfOxide::ArgumentError, 'heading level must be 1..6' unless (1..6).cover?(level)

      op(:pdf_page_builder_heading, 'heading', level, text.to_s)
    end

    def paragraph(text) = op(:pdf_page_builder_paragraph, 'paragraph', text.to_s)
    def space(points) = op(:pdf_page_builder_space, 'space', points.to_f)
    def horizontal_rule = op(:pdf_page_builder_horizontal_rule, 'horizontal_rule')
    def inline(text) = op(:pdf_page_builder_inline, 'inline', text.to_s)
    def inline_bold(text) = op(:pdf_page_builder_inline_bold, 'inline_bold', text.to_s)
    def inline_italic(text) = op(:pdf_page_builder_inline_italic, 'inline_italic', text.to_s)

    def inline_color(red, green, blue, text)
      op(:pdf_page_builder_inline_color, 'inline_color', red.to_f, green.to_f, blue.to_f, text.to_s)
    end

    def newline = op(:pdf_page_builder_newline, 'newline')

    def columns(count, gap, text)
      unless count.is_a?(Integer) && count.positive? && count <= 0xFFFF_FFFF
        raise ::PdfOxide::ArgumentError, 'column count must be 1..2^32-1'
      end

      op(:pdf_page_builder_columns, 'columns', count, gap.to_f, text.to_s)
    end

    def footnote(ref_mark, note) = op(:pdf_page_builder_footnote, 'footnote', ref_mark.to_s, note.to_s)

    # `align` is :left, :center or :right.
    def text_in_rect(x, y, width, height, text, align: :left)
      code = ALIGN.fetch(align) { raise ::PdfOxide::ArgumentError, "align must be one of #{ALIGN.keys}" }
      op(:pdf_page_builder_text_in_rect, 'text_in_rect', x.to_f, y.to_f, width.to_f, height.to_f, text.to_s, code)
    end

    # Links on the previous text.
    def link_url(url) = op(:pdf_page_builder_link_url, 'link_url', url.to_s)

    def link_page(page_index)
      raise ::PdfOxide::ArgumentError, 'page_index must be >= 0' unless page_index.is_a?(Integer) && page_index >= 0

      op(:pdf_page_builder_link_page, 'link_page', page_index)
    end

    def link_named(destination) = op(:pdf_page_builder_link_named, 'link_named', destination.to_s)
    def link_javascript(script) = op(:pdf_page_builder_link_javascript, 'link_javascript', script.to_s)

    # Page and field actions (JavaScript).
    def on_open(script) = op(:pdf_page_builder_on_open, 'on_open', script.to_s)
    def on_close(script) = op(:pdf_page_builder_on_close, 'on_close', script.to_s)
    def field_keystroke(script) = op(:pdf_page_builder_field_keystroke, 'field_keystroke', script.to_s)
    def field_format(script) = op(:pdf_page_builder_field_format, 'field_format', script.to_s)
    def field_validate(script) = op(:pdf_page_builder_field_validate, 'field_validate', script.to_s)
    def field_calculate(script) = op(:pdf_page_builder_field_calculate, 'field_calculate', script.to_s)

    # Markup annotations on the previous text.
    def highlight(red, green, blue) = op(:pdf_page_builder_highlight, 'highlight', red.to_f, green.to_f, blue.to_f)
    def underline(red, green, blue) = op(:pdf_page_builder_underline, 'underline', red.to_f, green.to_f, blue.to_f)
    def strikeout(red, green, blue) = op(:pdf_page_builder_strikeout, 'strikeout', red.to_f, green.to_f, blue.to_f)
    def squiggly(red, green, blue) = op(:pdf_page_builder_squiggly, 'squiggly', red.to_f, green.to_f, blue.to_f)

    # Notes, stamps and watermarks.
    def sticky_note(text) = op(:pdf_page_builder_sticky_note, 'sticky_note', text.to_s)
    def sticky_note_at(x, y, text) = op(:pdf_page_builder_sticky_note_at, 'sticky_note_at', x.to_f, y.to_f, text.to_s)
    def watermark(text) = op(:pdf_page_builder_watermark, 'watermark', text.to_s)
    def watermark_confidential = op(:pdf_page_builder_watermark_confidential, 'watermark_confidential')
    def watermark_draft = op(:pdf_page_builder_watermark_draft, 'watermark_draft')
    def stamp(type_name) = op(:pdf_page_builder_stamp, 'stamp', type_name.to_s)

    def freetext(x, y, width, height, text)
      op(:pdf_page_builder_freetext, 'freetext', x.to_f, y.to_f, width.to_f, height.to_f, text.to_s)
    end

    # Form fields.
    def text_field(name, x, y, width, height, default_value: nil)
      op(:pdf_page_builder_text_field, 'text_field', name.to_s, x.to_f, y.to_f, width.to_f, height.to_f,
         default_value&.to_s)
    end

    def checkbox(name, x, y, width, height, checked: false)
      op(:pdf_page_builder_checkbox, 'checkbox', name.to_s, x.to_f, y.to_f, width.to_f, height.to_f, checked ? 1 : 0)
    end

    def combo_box(name, x, y, width, height, options, selected: nil)
      mem, _keep = NativeCall.string_array(options)
      op(:pdf_page_builder_combo_box, 'combo_box', name.to_s, x.to_f, y.to_f, width.to_f, height.to_f,
         mem, options.length, selected&.to_s)
    end

    # `buttons` is an Array of `[value, x, y, width, height]`.
    def radio_group(name, buttons, selected: nil)
      raise ::PdfOxide::ArgumentError, 'a radio group needs buttons' unless buttons.is_a?(Array) && !buttons.empty?
      # Every button is exactly [value, x, y, width, height]: the library reads
      # count values from each of the five arrays.
      unless buttons.all? { |b| b.is_a?(Array) && b.length == 5 && b[1..].all?(Numeric) && !b[0].is_a?(Enumerable) }
        raise ::PdfOxide::ArgumentError, 'each radio button must be [value, x, y, width, height]'
      end

      values, _keep = NativeCall.string_array(buttons.map(&:first))
      cols = (1..4).map { |i| NativeCall.float_array(buttons.map { |b| b[i] }) }
      op(:pdf_page_builder_radio_group, 'radio_group', name.to_s, values, *cols, buttons.length,
         selected&.to_s)
    end

    def push_button(name, x, y, width, height, caption)
      op(:pdf_page_builder_push_button, 'push_button', name.to_s, x.to_f, y.to_f, width.to_f, height.to_f,
         caption.to_s)
    end

    def signature_field(name, x, y, width, height)
      op(:pdf_page_builder_signature_field, 'signature_field', name.to_s, x.to_f, y.to_f, width.to_f, height.to_f)
    end

    # Barcodes. `type` is one of {BARCODE}'s keys.
    def barcode_1d(type, data, x, y, width, height)
      code = BARCODE.fetch(type) { raise ::PdfOxide::ArgumentError, "barcode type must be one of #{BARCODE.keys}" }
      op(:pdf_page_builder_barcode_1d, 'barcode_1d', code, data.to_s, x.to_f, y.to_f, width.to_f, height.to_f)
    end

    def barcode_qr(data, x, y, size) = op(:pdf_page_builder_barcode_qr, 'barcode_qr', data.to_s, x.to_f, y.to_f, size.to_f)

    # Images (JPEG, PNG or WebP bytes). With `alt:`, the image is tagged
    # with that alternative text.
    def image(bytes, x, y, width, height, alt: nil)
      mem, len = NativeCall.byte_buffer(bytes)
      if alt.nil?
        op(:pdf_page_builder_image, 'image', mem, len, x.to_f, y.to_f, width.to_f, height.to_f)
      else
        op(:pdf_page_builder_image_with_alt, 'image', mem, len, x.to_f, y.to_f, width.to_f, height.to_f, alt.to_s)
      end
    end

    # An image marked as an artifact (decoration, not content).
    def image_artifact(bytes, x, y, width, height)
      mem, len = NativeCall.byte_buffer(bytes)
      op(:pdf_page_builder_image_artifact, 'image_artifact', mem, len, x.to_f, y.to_f, width.to_f, height.to_f)
    end

    # Shapes.
    def rect(x, y, width, height) = op(:pdf_page_builder_rect, 'rect', x.to_f, y.to_f, width.to_f, height.to_f)

    def filled_rect(x, y, width, height, red, green, blue)
      op(:pdf_page_builder_filled_rect, 'filled_rect', *floats(x, y, width, height, red, green, blue))
    end

    def line(x1, y1, x2, y2) = op(:pdf_page_builder_line, 'line', *floats(x1, y1, x2, y2))

    def stroke_rect(x, y, width, height, line_width, red, green, blue)
      op(:pdf_page_builder_stroke_rect, 'stroke_rect', *floats(x, y, width, height, line_width, red, green, blue))
    end

    def stroke_line(x1, y1, x2, y2, line_width, red, green, blue)
      op(:pdf_page_builder_stroke_line, 'stroke_line', *floats(x1, y1, x2, y2, line_width, red, green, blue))
    end

    def stroke_rect_dashed(x, y, width, height, line_width, red, green, blue, dash, phase)
      op(:pdf_page_builder_stroke_rect_dashed, 'stroke_rect_dashed',
         *floats(x, y, width, height, line_width, red, green, blue), NativeCall.float_array(dash), dash.length,
         phase.to_f)
    end

    def stroke_line_dashed(x1, y1, x2, y2, line_width, red, green, blue, dash, phase)
      op(:pdf_page_builder_stroke_line_dashed, 'stroke_line_dashed',
         *floats(x1, y1, x2, y2, line_width, red, green, blue), NativeCall.float_array(dash), dash.length,
         phase.to_f)
    end

    # A table from `rows` (Arrays of cell text), one width and alignment
    # (:left, :center, :right) per column; `header: true` makes the first
    # row a header.
    def table(widths:, aligns:, rows:, header: false)
      n = widths.length
      raise ::PdfOxide::ArgumentError, 'aligns must match widths' unless aligns.length == n
      raise ::PdfOxide::ArgumentError, 'rows must be an Array of Arrays' unless rows.is_a?(Array) && rows.all?(Array)
      raise ::PdfOxide::ArgumentError, "each row needs #{n} cells" unless rows.all? { |r| r.length == n }
      if rows.any? { |r| r.any? { |c| c.is_a?(Array) || c.is_a?(Hash) } }
        raise ::PdfOxide::ArgumentError, 'a table cell must be a single value, not a collection'
      end

      flat = rows.flat_map { |r| r.map(&:to_s) }
      # The library reads exactly rows x columns cells.
      raise ::PdfOxide::ArgumentError, 'cell count does not match rows x columns' unless flat.length == rows.length * n

      cells, _keep = NativeCall.string_array(flat)
      op(:pdf_page_builder_table, 'table', n, NativeCall.float_array(widths), NativeCall.int32_array(align_codes(aligns)),
         rows.length, cells, header ? 1 : 0)
    end

    # Begin a table written a row at a time. `mode` is :fixed (the given
    # widths) or :sample (widths measured over the first `sample_rows`
    # rows, within `min_col_width`..`max_col_width`); `max_rowspan` above 1
    # lets a cell span rows. With a block, the {StreamingTable} is passed in
    # and finished when the block returns.
    def streaming_table(headers:, widths:, aligns:, repeat_header: true, mode: :fixed, sample_rows: 0,
                        min_col_width: 0, max_col_width: 0, max_rowspan: 0)
      n = headers.length
      unless widths.length == n && aligns.length == n
        raise ::PdfOxide::ArgumentError, 'headers, widths and aligns must have the same length'
      end

      mode_code = { fixed: 0, sample: 1 }.fetch(mode) { raise ::PdfOxide::ArgumentError, 'mode must be :fixed or :sample' }
      NativeCall.size_arg(sample_rows, 'sample_rows')
      NativeCall.size_arg(max_rowspan, 'max_rowspan')
      hdrs, _keep = NativeCall.string_array(headers)
      w = NativeCall.float_array(widths)
      a = NativeCall.int32_array(align_codes(aligns))
      if mode_code.zero? && max_rowspan.zero?
        op(:pdf_page_builder_streaming_table_begin, 'streaming_table', n, hdrs, w, a, repeat_header ? 1 : 0)
      else
        op(:pdf_page_builder_streaming_table_begin_v2, 'streaming_table', n, hdrs, w, a, repeat_header ? 1 : 0,
           mode_code, sample_rows, min_col_width.to_f, max_col_width.to_f, max_rowspan)
      end
      table = StreamingTable.new(self)
      return table unless block_given?

      yield table
      table.finish
      self
    end

    # Continue on a new page of the same size; later calls draw there.
    def new_page_same_size = op(:pdf_page_builder_new_page_same_size, 'new_page_same_size')

    # Commit the page to its builder.
    # @return [DocumentBuilder]
    def done
      NativeCall.status(:pdf_page_builder_done, 'done', handle)
      @tracker[0] = nil
      @builder
    rescue ::PdfOxide::Error
      close
      raise
    end

    # Drop the page without committing it. Idempotent; a page that is done
    # has nothing to free.
    def close
      h = @tracker[0]
      @tracker[0] = nil
      Bindings.pdf_page_builder_free(h) if h
      nil
    end

    # @return [Boolean]
    def closed?
      @tracker[0].nil?
    end

    # @api private
    def op(fn, name, *args)
      NativeCall.status(fn, name, handle, *args)
      self
    end

    # @api private
    def self.finalizer(tracker)
      proc do
        h = tracker[0]
        tracker[0] = nil
        Bindings.pdf_page_builder_free(h) if h
      end
    end

    private

    def floats(*values) = values.map(&:to_f)

    def align_codes(aligns)
      aligns.map { |al| ALIGN.fetch(al) { raise ::PdfOxide::ArgumentError, "align must be one of #{ALIGN.keys}" } }
    end
  end

  # A table being written a row at a time on a {PageBuilder}.
  class StreamingTable
    # @api private
    def initialize(page)
      @page = page
    end

    # Rows buffered before they are laid out.
    def batch_size=(rows)
      NativeCall.size_arg(rows, 'batch_size')
      @page.op(:pdf_page_builder_streaming_table_set_batch_size, 'streaming_table_set_batch_size', rows)
    end

    # Add one row; `rowspans` gives each cell's row span (1 for none).
    def push_row(cells, rowspans: nil)
      mem, _keep = NativeCall.string_array(cells)
      if rowspans.nil?
        @page.op(:pdf_page_builder_streaming_table_push_row, 'streaming_table_push_row', cells.length, mem)
      else
        raise ::PdfOxide::ArgumentError, 'rowspans must match cells' unless rowspans.length == cells.length

        rowspans.each { |span| NativeCall.size_arg(span, 'rowspan') }

        @page.op(:pdf_page_builder_streaming_table_push_row_v2, 'streaming_table_push_row', cells.length, mem,
                 NativeCall.size_t_array(rowspans))
      end
      self
    end

    # @return [Integer] rows pushed and not yet laid out.
    def pending_row_count = Bindings.pdf_page_builder_streaming_table_pending_row_count(@page.handle)

    # @return [Integer] batches laid out so far.
    def batch_count = Bindings.pdf_page_builder_streaming_table_batch_count(@page.handle)

    # Lay out the pending rows now.
    def flush
      @page.op(:pdf_page_builder_streaming_table_flush, 'streaming_table_flush')
      self
    end

    # End the table.
    def finish
      @page.op(:pdf_page_builder_streaming_table_finish, 'streaming_table_finish')
      nil
    end
  end
end
