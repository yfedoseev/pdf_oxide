# frozen_string_literal: true

module PdfOxide
  # PAdES B-B / B-T / B-LT / B-LTA digital-signature signer
  # (v0.3.50 + v0.3.51 5-arg shim).
  #
  # Mirrors `fyi.oxide.pdf.PdfSigner`.  Routes every sign through the
  # 5-arg shim `pdf_sign_bytes_pades_opts` (the 18-arg legacy entry
  # exists but isn't exercised here — purego on SysV/AMD64 can't
  # register it).
  #
  # Per `feedback_extraction_graceful_fallback`: signing is a
  # **security operation** — every non-zero return fails closed.
  class PdfSigner
    # PAdES baseline level codes (mirrors Java's `SignatureLevel` enum).
    LEVELS = { b: 0, t: 1, lt: 2, lta: 3 }.freeze

    # Packed C struct mirroring `PadesSignOptionsC`.  Field order +
    # types MUST match the C header exactly — `#[repr(C)]` on the Rust
    # side guarantees layout stability across platforms.
    class PadesSignOptions < ::FFI::Struct
      layout(
        :certificate_handle, :pointer,
        :certs,              :pointer,
        :cert_lens,          :pointer,
        :n_certs,            :size_t,
        :crls,               :pointer,
        :crl_lens,           :pointer,
        :n_crls,             :size_t,
        :ocsps,              :pointer,
        :ocsp_lens,          :pointer,
        :n_ocsps,            :size_t,
        :tsa_url,            :pointer,
        :reason,             :pointer,
        :location,           :pointer,
        :level,              :int32
      )
    end

    # @param certificate_handle [FFI::Pointer] PKCS#12 or PEM-loaded
    #   credentials handle (opaque pointer from the credentials API).
    # @param certificate [PdfOxide::Certificate] the signing certificate. The
    #   signer keeps the object, and each signing call holds its lock, so the
    #   certificate is not freed while a signature is made with it; a closed
    #   certificate raises InvalidStateError. A raw pointer is still accepted
    #   (deprecated): nothing keeps it alive, so it must outlive the signer.
    def initialize(certificate)
      raise ::PdfOxide::ArgumentError, 'certificate (or certificate_handle) required' if certificate.nil?

      if certificate.is_a?(::PdfOxide::Certificate)
        @certificate = certificate
      elsif certificate.respond_to?(:with_shared_handle)
        raise ::PdfOxide::ArgumentError, "certificate must be a PdfOxide::Certificate, got #{certificate.class}"
      elsif certificate.is_a?(::FFI::Pointer) && !certificate.null?
        self.class.warn_raw_handle
        @certificate_handle = certificate
      else
        # Anything else (bytes, a number, a null pointer) is refused: passed
        # on, the native signer would read it as a certificate.
        raise ::PdfOxide::ArgumentError,
              "certificate (or certificate_handle) required: a PdfOxide::Certificate, got #{certificate.class}"
      end
    end

    # @api private
    # Run the block with the native handle of `object`: under its lock when
    # it is a `klass`, as given when it is a raw pointer; anything else, or a
    # null pointer, raises.
    def self.with_handle_of(object, klass, what, &block)
      return object.with_shared_handle(&block) if object.is_a?(klass)
      unless object.is_a?(::FFI::Pointer) && !object.null?
        raise ::PdfOxide::ArgumentError, "#{what} must be a #{klass}, got #{object.class}"
      end

      warn_raw_handle
      block.call(object)
    end

    # @api private
    # The warning names the first frame outside this file: the caller of the
    # public method, however many frames (Class#new among them, on some
    # Ruby versions) lie between.
    def self.warn_raw_handle
      return if @warned_raw_handle

      @warned_raw_handle = true
      warn('PdfOxide::PdfSigner: passing a raw native pointer is deprecated; pass the PdfOxide object itself',
           uplevel: (caller_locations(1).index { |l| l.path != __FILE__ } || -1) + 1)
    end

    # Sign a PDF (bytes) at the requested PAdES level.
    # @param pdf [String] raw PDF (BINARY).
    # @param level [Symbol] :b, :t, :lt, or :lta.
    # @param tsa_url [String, nil] RFC 3161 TSA URL (required for ≥ :t).
    # @param reason [String, nil]
    # @param location [String, nil]
    # @return [String] BINARY-encoded signed PDF bytes.
    def sign(pdf, level:, tsa_url: nil, reason: nil, location: nil)
      raise ::PdfOxide::ArgumentError, 'pdf cannot be empty' if pdf.nil? || pdf.empty?

      level_code = LEVELS.fetch(level) do
        raise ::PdfOxide::ArgumentError, "level must be one of #{LEVELS.keys.inspect}, got #{level.inspect}"
      end
      if level != :b && (tsa_url.nil? || tsa_url.empty?)
        raise ::PdfOxide::ArgumentError, "PAdES #{level} requires tsa_url"
      end

      with_certificate_handle do |certificate_handle|
        self.class.sign_with_handle(
          pdf,
          certificate_handle: certificate_handle,
          level_code: level_code,
          tsa_url: tsa_url,
          reason: reason,
          location: location
        )
      end
    end

    # Run the block with the certificate's native handle, under the
    # certificate's lock when the signer holds the Certificate itself.
    def with_certificate_handle(&block)
      return @certificate.with_shared_handle(&block) if @certificate

      block.call(@certificate_handle)
    end
    private :with_certificate_handle

    # Sign a PDF (bytes) into its existing, empty signature field named
    # +field_name+ (the field's fully qualified name: its ancestors' names
    # and its own, joined by periods). The field's seed values (/SV) are
    # checked and its lock (/Lock) recorded. A field the document does not
    # have, one that is not a signature field or one already signed raises
    # SignatureError; the signature never goes into a new field instead.
    # @param pdf [String] raw PDF (BINARY).
    # @param field_name [String]
    # @param reason [String, nil]
    # @param location [String, nil]
    # @return [String] BINARY-encoded signed PDF bytes.
    def sign_into_field(pdf, field_name:, reason: nil, location: nil)
      raise ::PdfOxide::ArgumentError, 'pdf cannot be empty' if pdf.nil? || pdf.empty?
      raise ::PdfOxide::ArgumentError, 'field_name cannot be empty' if field_name.nil? || field_name.empty?

      binary = pdf.dup.force_encoding(Encoding::BINARY)
      pdf_buf = ::FFI::MemoryPointer.new(:uint8, binary.bytesize)
      pdf_buf.write_bytes(binary, 0, binary.bytesize)
      reason_buf   = self.class.send(:string_ptr, reason)
      location_buf = self.class.send(:string_ptr, location)

      out_len = ::FFI::MemoryPointer.new(:size_t)
      err     = ::FFI::MemoryPointer.new(:int32)
      out_ptr = with_certificate_handle do |certificate_handle|
        Bindings.pdf_sign_bytes_into_field(
          pdf_buf, binary.bytesize, certificate_handle, field_name.to_s.encode('UTF-8'),
          reason_buf || ::FFI::Pointer::NULL, location_buf || ::FFI::Pointer::NULL, out_len, err
        )
      end
      code = err.read_int32
      if code != 0
        raise SignatureError.new("pdf_sign_bytes_into_field failed (#{code}); security op fails closed", code: code,
                                                                                                         op: 'pdf_sign_bytes_into_field')
      end
      if out_ptr.nil? || out_ptr.null?
        raise SignatureError.new('pdf_sign_bytes_into_field returned null; security op fails closed', code: 5,
                                                                                                      op: 'pdf_sign_bytes_into_field')
      end

      signed = out_ptr.read_string(out_len.read(:size_t))
      Bindings.free_bytes(out_ptr)
      signed.force_encoding(Encoding::BINARY)
    end

    # Static convenience — sign without constructing a Signer instance.
    # @return [String]
    # @param certificate [PdfOxide::Certificate] the signing certificate;
    #   `certificate_handle:` (a raw pointer) is still accepted, deprecated.
    def self.sign(pdf:, level:, certificate: nil, certificate_handle: nil, tsa_url: nil, reason: nil, location: nil)
      new(certificate || certificate_handle).sign(pdf, level: level, tsa_url: tsa_url, reason: reason,
                                                       location: location)
    end

    # @return [Integer, nil] the PAdES level of an existing signature
    #   handle, or nil if no signatures.
    # @param signature [PdfOxide::Signature] read under its lock; a raw
    #   handle is still accepted (deprecated), and must outlive the call.
    def self.pades_level(signature)
      err = ::FFI::MemoryPointer.new(:int32)
      ordinal = with_handle_of(signature, ::PdfOxide::Signature, 'signature') do |h|
        Bindings.pdf_signature_get_pades_level(h, err)
      end
      code = err.read_int32
      if code != 0
        raise SignatureError.new("pdf_signature_get_pades_level failed (#{code})", code: code,
                                                                                   op: 'pdf_signature_get_pades_level')
      end

      ordinal
    end

    # @return [Boolean] whether the doc carries a document-scoped /DocTimeStamp.
    # @param document [PdfOxide::PdfDocument] read under its lock; a raw
    #   handle is still accepted (deprecated), and must outlive the call.
    def self.document_has_timestamp?(document)
      err = ::FFI::MemoryPointer.new(:int32)
      r = with_handle_of(document, ::PdfOxide::PdfDocument, 'document') do |h|
        Bindings.pdf_document_has_timestamp(h, err)
      end
      code = err.read_int32
      raise SignatureError.new("pdf_document_has_timestamp failed (#{code})", code: code, op: 'pdf_document_has_timestamp') if code != 0

      r != 0
    end

    # @api private — packs PadesSignOptionsC and invokes the 5-arg shim.
    def self.sign_with_handle(pdf, certificate_handle:, level_code:, tsa_url:, reason:, location:)
      binary = pdf.dup.force_encoding(Encoding::BINARY)
      pdf_buf = ::FFI::MemoryPointer.new(:uint8, binary.bytesize)
      pdf_buf.write_bytes(binary, 0, binary.bytesize)

      # Hold Ruby string buffers in locals so GC doesn't free them while
      # the C call is in flight.
      tsa_buf      = string_ptr(tsa_url)
      reason_buf   = string_ptr(reason)
      location_buf = string_ptr(location)

      opts = PadesSignOptions.new
      opts[:certificate_handle] = certificate_handle
      opts[:certs]              = ::FFI::Pointer::NULL
      opts[:cert_lens]          = ::FFI::Pointer::NULL
      opts[:n_certs]            = 0
      opts[:crls]               = ::FFI::Pointer::NULL
      opts[:crl_lens]           = ::FFI::Pointer::NULL
      opts[:n_crls]             = 0
      opts[:ocsps]              = ::FFI::Pointer::NULL
      opts[:ocsp_lens]          = ::FFI::Pointer::NULL
      opts[:n_ocsps]            = 0
      opts[:tsa_url]            = tsa_buf      || ::FFI::Pointer::NULL
      opts[:reason]             = reason_buf   || ::FFI::Pointer::NULL
      opts[:location]           = location_buf || ::FFI::Pointer::NULL
      opts[:level]              = level_code

      out_len = ::FFI::MemoryPointer.new(:size_t)
      err     = ::FFI::MemoryPointer.new(:int32)
      out_ptr = Bindings.pdf_sign_bytes_pades_opts(pdf_buf, binary.bytesize, opts.to_ptr, out_len, err)
      code = err.read_int32

      if code != 0
        raise SignatureError.new("pdf_sign_bytes_pades_opts failed (#{code}); security op fails closed", code: code,
                                                                                                         op: 'pdf_sign_bytes_pades_opts')
      end
      raise SignatureError, 'pdf_sign_bytes_pades_opts returned null; security op fails closed' if out_ptr.nil? || out_ptr.null?

      len = out_len.read(:size_t)
      signed = out_ptr.read_string(len)
      Bindings.free_bytes(out_ptr) if Bindings.respond_to?(:free_bytes)
      signed.force_encoding(Encoding::BINARY)
    end

    def self.string_ptr(str)
      return nil if str.nil?

      ::FFI::MemoryPointer.from_string(str.to_s.encode('UTF-8'))
    end
    private_class_method :string_ptr
  end
end
