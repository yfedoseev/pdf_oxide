# frozen_string_literal: true

module PdfOxide
  # Write-side counterpart to {PdfDocument}: form-fill, destructive
  # redaction (v0.3.50), metadata scrubbing, and incremental save.
  #
  # Mirrors `fyi.oxide.pdf.DocumentEditor`.  Lifecycle: holds a native
  # `DocumentEditor*` handle; **must** be closed via {#close} or a
  # block-form factory.  Close is idempotent.
  #
  # Per `feedback_extraction_graceful_fallback`: destructive redaction
  # is a **security operation** — every non-zero return code raises
  # rather than silently degrading.
  #
  # @example destructive redaction (block-form auto-closes).
  #   PdfOxide::DocumentEditor.open('source.pdf') do |ed|
  #     ed.add_redaction(page: 0, rect: [100, 200, 300, 250])
  #     ed.apply_redactions!
  #     ed.save_to('redacted.pdf')
  #   end
  class DocumentEditor
    # Open an editor session over a PDF on disk (or in-memory bytes).
    # @param source [String] file path or raw PDF bytes.
    # @yield [DocumentEditor]
    # @return [DocumentEditor, Object]
    def self.open(source, &block)
      ed = new(source)
      return ed unless block_given?

      begin
        yield ed
      ensure
        ed.close
      end
    end

    def initialize(source)
      raise ::PdfOxide::ArgumentError, 'source cannot be nil' if source.nil?

      source = Source.normalize(source)

      err = ::FFI::MemoryPointer.new(:int32)
      @handle =
        # Bytes first: a PDF's bytes contain NUL bytes, on which File.exist?
        # raises Ruby's own ArgumentError.
        if Source.pdf_bytes?(source)
          binary = source.b
          buf = ::FFI::MemoryPointer.new(:uint8, binary.bytesize)
          buf.write_bytes(binary, 0, binary.bytesize)
          Bindings.document_editor_open_from_bytes(buf, binary.bytesize, err)
        elsif source.is_a?(String) && Source.file?(source)
          Bindings.document_editor_open(File.absolute_path(source), err)
        else
          raise FileNotFoundError, Source.not_found_message(source)
        end

      code = err.read_int32
      raise IoError.new("document_editor_open failed (#{code})", code: code, op: 'document_editor_open') if code != 0
      raise IoError, 'document_editor_open returned null' if @handle.nil? || @handle.null?

      @closed  = false
      @applied = false
      @needs_apply = false
      @tracker = [@handle]
      ObjectSpace.define_finalizer(self, self.class.finalizer(@tracker))
    end

    # @api private
    attr_reader :handle

    # ─────────────── destructive redaction ───────────────

    # Queue a redaction rectangle for the given page.  The redaction
    # is not applied until {#apply_redactions!} runs.
    # @param page [Integer] 0-based page index.
    # @param rect [Array<Numeric>] `[x1, y1, x2, y2]` in PDF user-space.
    # @param color [Array<Numeric>] `[r, g, b]` overlay color (0.0–1.0).
    # @return [self] (fluent chaining).
    def add_redaction(page:, rect:, color: [0.0, 0.0, 0.0])
      check_open!
      raise ::PdfOxide::ArgumentError, 'rect must have 4 numeric values' unless rect.respond_to?(:length) && rect.length == 4

      x1, y1, x2, y2 = rect.map(&:to_f)
      r, g, b = color.map(&:to_f)
      err = ::FFI::MemoryPointer.new(:int32)
      rc = Bindings.pdf_redaction_add(@handle, Integer(page), x1, y1, x2, y2, r, g, b, err)
      fail_closed!(rc, err.read_int32, 'pdf_redaction_add')
      # A queued redaction must be applied before the document is saved:
      # saved unapplied, the redacted text would still be in the file.
      @needs_apply = true
      @applied = false
      self
    end

    # Total redactions queued for the page.
    # @param page [Integer]
    # @return [Integer]
    def redaction_count(page)
      check_open!
      err = ::FFI::MemoryPointer.new(:int32)
      n = Bindings.pdf_redaction_count(@handle, Integer(page), err)
      fail_closed!(0, err.read_int32, 'pdf_redaction_count')
      n
    end

    # Apply all queued redactions destructively.
    # @param scrub_metadata [Boolean] also strip /Info, XMP, JS.
    # @param fill_color [Array<Numeric>] overlay `[r, g, b]`.
    # @return [self]
    def apply_redactions!(scrub_metadata: false, fill_color: [0.0, 0.0, 0.0])
      check_open!
      r, g, b = fill_color.map(&:to_f)
      err = ::FFI::MemoryPointer.new(:int32)
      rc = Bindings.pdf_redaction_apply(@handle, scrub_metadata, r, g, b, err)
      fail_closed!(rc, err.read_int32, 'pdf_redaction_apply')

      if scrub_metadata
        err2 = ::FFI::MemoryPointer.new(:int32)
        rc2 = Bindings.pdf_redaction_scrub_metadata(@handle, err2)
        fail_closed!(rc2, err2.read_int32, 'pdf_redaction_scrub_metadata')
      end
      @applied = true
      @needs_apply = false
      self
    end

    # Metadata scrubbing without redaction regions.
    # @return [self]
    def scrub_metadata
      check_open!
      err = ::FFI::MemoryPointer.new(:int32)
      rc = Bindings.pdf_redaction_scrub_metadata(@handle, err)
      fail_closed!(rc, err.read_int32, 'pdf_redaction_scrub_metadata')
      # Scrubbing removes metadata only: a redaction still queued stays
      # unapplied, and a save still refuses it.
      @applied = true unless @needs_apply
      self
    end

    # ─────────────── form-fill ───────────────

    # Set an AcroForm text field.
    # @param name [String] dot-separated full field name.
    # @param value [String, Boolean] new value (Boolean = checkbox/radio).
    # @return [self]
    def set_form_field(name, value)
      check_open!
      raise ::PdfOxide::ArgumentError, 'name cannot be nil' if name.nil?

      err = ::FFI::MemoryPointer.new(:int32)
      rc = if [true, false].include?(value)
             Bindings.document_editor_set_form_field_checked(@handle, name, value, err)
           else
             Bindings.document_editor_set_form_field_value(@handle, name, value.to_s, err)
           end
      code = err.read_int32
      if rc != 0 || code != 0
        raise InternalError.new("set_form_field(#{name.inspect}) failed (#{code})", code: code,
                                                                                    op: "set_form_field(#{name.inspect})")
      end

      self
    end

    # Fill the form fields an FDF file names. A name the form lacks is skipped;
    # a value a field refuses stops the import with the earlier entries applied.
    # @param data [String] FDF bytes.
    # @return [self]
    # @raise [ParseError] the bytes are not FDF.
    def import_fdf(data)
      import_form_data(data, :pdf_editor_import_fdf_bytes)
    end

    # Fill the form fields an XFDF file (the XML form of FDF) names; see {#import_fdf}.
    # @param data [String] XFDF bytes.
    # @return [self]
    # @raise [ParseError] the bytes are not XFDF.
    def import_xfdf(data)
      import_form_data(data, :pdf_editor_import_xfdf_bytes)
    end

    # ─────────────── save ───────────────

    # Save the edited PDF to the given path.
    # @return [String] absolute path written.
    def save_to(path)
      check_open!
      raise ::PdfOxide::ArgumentError, 'path cannot be empty' if path.nil? || path.empty?

      check_applied! if @needs_apply
      err = ::FFI::MemoryPointer.new(:int32)
      rc = Bindings.document_editor_save(@handle, File.absolute_path(path), err)
      fail_closed!(rc, err.read_int32, 'document_editor_save')
      File.absolute_path(path)
    end

    # @return [String] BINARY-encoded PDF bytes.
    def to_bytes
      check_open!
      check_applied! if @needs_apply
      len_ptr = ::FFI::MemoryPointer.new(:size_t)
      err     = ::FFI::MemoryPointer.new(:int32)
      buf     = Bindings.document_editor_save_to_bytes(@handle, len_ptr, err)
      fail_closed!(0, err.read_int32, 'document_editor_save_to_bytes')
      raise InternalError, 'document_editor_save_to_bytes returned null' if buf.nil? || buf.null?

      len = len_ptr.read(:size_t)
      bytes = buf.read_string(len)
      Bindings.free_bytes(buf) if Bindings.respond_to?(:free_bytes)
      bytes.force_encoding(Encoding::BINARY)
    end

    # ─────────────── lifecycle ───────────────

    # Idempotent close.
    def close
      return if @closed

      h = @handle
      @handle = nil
      @closed = true
      @tracker[0] = nil if @tracker
      Bindings.document_editor_free(h) if h && !h.null?
    end

    def closed?
      @closed
    end

    # @api private
    def self.finalizer(tracker)
      proc do
        h = tracker[0]
        if h && !h.null?
          Bindings.document_editor_free(h)
          tracker[0] = nil
        end
      end
    end

    private

    def import_form_data(data, symbol)
      check_open!
      raise ::PdfOxide::ArgumentError, 'data cannot be nil or empty' if data.nil? || data.empty?

      bytes = data.b
      buf = ::FFI::MemoryPointer.new(:uint8, bytes.bytesize)
      buf.put_bytes(0, bytes)
      err = ::FFI::MemoryPointer.new(:int32)
      rc = Bindings.public_send(symbol, @handle, buf, bytes.bytesize, err)
      code = err.read_int32
      raise ParseError.new("#{symbol} failed (#{code})", code: code, op: symbol.to_s) if rc != 0 || code != 0

      self
    end

    def check_open!
      raise InvalidStateError, 'DocumentEditor has been closed' if @closed || @handle.nil?
    end

    def check_applied!
      return if @applied

      raise StateError, 'no redactions applied; call apply_redactions! before save'
    end

    # Security-op fail-closed contract: any non-zero rc OR error_code raises.
    def fail_closed!(rc, error_code, operation)
      if error_code != 0
        raise RedactionError.new("#{operation} failed (error code #{error_code}); security op fails closed", code: error_code,
                                                                                                             op: operation)
      end
      return unless rc.is_a?(Integer) && rc.negative?

      raise RedactionError, "#{operation} returned #{rc}; security op fails closed"
    end
  end
end
