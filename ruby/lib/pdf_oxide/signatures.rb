# frozen_string_literal: true

module PdfOxide
  # A signing certificate and its private key (PKCS#12 or PEM). Close it
  # with {#close}; it signs with {#sign_bytes} or through {PdfSigner}.
  class Certificate
    # @param data [String] PKCS#12 (.p12/.pfx) bytes.
    # @param password [String] the PKCS#12 password.
    # @return [Certificate]
    def self.load(data, password = '')
      raise ::PdfOxide::ArgumentError, 'data cannot be empty' if data.nil? || data.empty?
      if data.bytesize > 0x7FFF_FFFF
        raise ::PdfOxide::ArgumentError, "data of #{data.bytesize} bytes is longer than the library accepts"
      end

      mem, len = NativeCall.byte_buffer(data)
      handle = NativeCall.call(:pdf_certificate_load_from_bytes, 'Certificate.load', mem, len, password.to_s)
      NativeCall.raise_for(0, 'Certificate.load') if handle.nil? || handle.null?
      new(handle)
    end

    # @param cert_pem [String] the certificate, PEM.
    # @param key_pem [String] its private key, PEM.
    # @return [Certificate]
    def self.load_from_pem(cert_pem, key_pem)
      handle = NativeCall.call(:pdf_certificate_load_from_pem, 'Certificate.load_from_pem', cert_pem.to_s,
                               key_pem.to_s)
      NativeCall.raise_for(0, 'Certificate.load_from_pem') if handle.nil? || handle.null?
      new(handle)
    end

    # @api private
    def initialize(handle, owned: true)
      @tracker = [handle]
      ObjectSpace.define_finalizer(self, self.class.finalizer(@tracker)) if owned
    end

    # @api private
    def handle
      h = @tracker[0]
      raise InvalidStateError, 'Certificate has been closed' if h.nil?

      h
    end

    # @return [String] the subject's distinguished name.
    def subject = string(:pdf_certificate_get_subject, 'subject')

    # @return [String] the issuer's distinguished name.
    def issuer = string(:pdf_certificate_get_issuer, 'issuer')

    # @return [String] the serial number, hexadecimal.
    def serial = string(:pdf_certificate_get_serial, 'serial')

    # @return [Array(Time, Time)] not-before and not-after.
    def validity
      nb = ::FFI::MemoryPointer.new(:int64)
      na = ::FFI::MemoryPointer.new(:int64)
      NativeCall.call(:pdf_certificate_get_validity, 'validity', handle, nb, na)
      [Time.at(nb.read_int64).utc, Time.at(na.read_int64).utc]
    end

    # @return [Boolean] whether now is inside the validity period.
    def valid?
      NativeCall.call(:pdf_certificate_is_valid, 'valid?', handle) == 1
    end

    # Sign `pdf` with a CMS signature (no PAdES level).
    # @return [String] the signed PDF (BINARY).
    def sign_bytes(pdf, reason: nil, location: nil)
      raise ::PdfOxide::ArgumentError, 'pdf cannot be empty' if pdf.nil? || pdf.empty?

      mem, len = NativeCall.byte_buffer(pdf)
      NativeCall.bytes(:pdf_sign_bytes, 'sign_bytes', mem, len, handle, reason&.to_s, location&.to_s)
    end

    # Free the certificate. Idempotent.
    def close
      h = @tracker[0]
      @tracker[0] = nil
      Bindings.pdf_certificate_free(h) if h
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
        Bindings.pdf_certificate_free(h) if h
      end
    end

    private

    def string(fn, op)
      NativeCall.take_string(NativeCall.call(fn, op, handle)).to_s
    end
  end

  # One signature of a document, read with {PdfDocument#signatures}.
  class Signature
    VERDICTS = { 1 => :valid, 0 => :invalid, -1 => :unknown }.freeze

    # @api private
    def initialize(handle)
      @tracker = [handle]
      ObjectSpace.define_finalizer(self, self.class.finalizer(@tracker))
    end

    # @api private
    def handle
      h = @tracker[0]
      raise InvalidStateError, 'Signature has been closed' if h.nil?

      h
    end

    # @return [String, nil] the signer's name, nil when the signature has none.
    def signer_name = optional_string(:pdf_signature_get_signer_name, 'signer_name')

    # @return [String, nil] the /Reason entry.
    def signing_reason = optional_string(:pdf_signature_get_signing_reason, 'signing_reason')

    # @return [String, nil] the /Location entry.
    def signing_location = optional_string(:pdf_signature_get_signing_location, 'signing_location')

    # @return [Time, nil] the /M signing time, nil when absent or unreadable.
    def signing_time
      seconds = NativeCall.call(:pdf_signature_get_signing_time, 'signing_time', handle)
      seconds.zero? ? nil : Time.at(seconds).utc
    end

    # Verify the signature's CMS against its own signer certificate.
    # @return [Symbol] :valid, :invalid or :unknown (an algorithm the
    #   library does not check).
    def verify
      verdict(Bindings.pdf_signature_verify(handle, err = ::FFI::MemoryPointer.new(:int32)), err, 'verify')
    end

    # Verify the signature over `pdf`, the signed file's bytes, checking the
    # /ByteRange digest as well as the CMS.
    # @return [Symbol] :valid, :invalid or :unknown.
    def verify_detached(pdf)
      mem, len = NativeCall.byte_buffer(pdf)
      err = ::FFI::MemoryPointer.new(:int32)
      verdict(Bindings.pdf_signature_verify_detached(handle, mem, len, err), err, 'verify_detached')
    end

    # @return [Certificate] the signer's certificate.
    def certificate
      cert = NativeCall.call(:pdf_signature_get_certificate, 'certificate', handle)
      NativeCall.raise_for(0, 'certificate') if cert.nil? || cert.null?
      Certificate.new(cert)
    end

    # @return [Boolean] whether the signature carries an RFC 3161 timestamp.
    def timestamp?
      NativeCall.call(:pdf_signature_has_timestamp, 'timestamp?', handle)
    end

    # @return [Timestamp, nil] the signature's timestamp token.
    def timestamp
      return nil unless timestamp?

      ts = NativeCall.call(:pdf_signature_get_timestamp, 'timestamp', handle)
      NativeCall.raise_for(0, 'timestamp') if ts.nil? || ts.null?
      Timestamp.new(ts)
    end

    # Attach `timestamp` to this signature as its unsigned attribute.
    def add_timestamp(timestamp)
      ok = NativeCall.call(:pdf_signature_add_timestamp, 'add_timestamp', handle, timestamp.handle)
      NativeCall.raise_for(0, 'add_timestamp') unless ok
      self
    end

    # @return [Symbol] the PAdES level (:b, :t, :lt, :lta) or :none.
    def pades_level
      ordinal = NativeCall.call(:pdf_signature_get_pades_level, 'pades_level', handle)
      { 0 => :b, 1 => :t, 2 => :lt, 3 => :lta }.fetch(ordinal) do
        raise InternalError.new("pades_level: undefined level #{ordinal}", code: 5, op: 'pades_level')
      end
    end

    # Free the signature. Idempotent.
    def close
      h = @tracker[0]
      @tracker[0] = nil
      Bindings.pdf_signature_free(h) if h
      nil
    end

    # @api private
    def self.finalizer(tracker)
      proc do
        h = tracker[0]
        tracker[0] = nil
        Bindings.pdf_signature_free(h) if h
      end
    end

    private

    def optional_string(fn, op)
      NativeCall.take_string(NativeCall.call(fn, op, handle))
    end

    def verdict(value, err, op)
      code = err.read_int32
      return :unknown if value == -1 && code == 8

      NativeCall.raise_for(code, op) unless code.zero?
      VERDICTS.fetch(value) { NativeCall.raise_for(5, op) }
    end
  end

  # An RFC 3161 timestamp token.
  class Timestamp
    HASH_ALGORITHMS = { 0 => :unknown, 1 => :sha1, 2 => :sha256, 3 => :sha384, 4 => :sha512 }.freeze

    # @param der [String] a DER TimeStampToken (or bare TSTInfo).
    # @return [Timestamp]
    def self.parse(der)
      raise ::PdfOxide::ArgumentError, 'der cannot be empty' if der.nil? || der.empty?

      mem, len = NativeCall.byte_buffer(der)
      handle = NativeCall.call(:pdf_timestamp_parse, 'Timestamp.parse', mem, len)
      NativeCall.raise_for(0, 'Timestamp.parse') if handle.nil? || handle.null?
      new(handle)
    end

    # @api private
    def initialize(handle)
      @tracker = [handle]
      ObjectSpace.define_finalizer(self, self.class.finalizer(@tracker))
    end

    # @api private
    def handle
      h = @tracker[0]
      raise InvalidStateError, 'Timestamp has been closed' if h.nil?

      h
    end

    # @return [String] the token's DER bytes.
    def token = out_bytes(:pdf_timestamp_get_token, 'token')

    # @return [Time] the time the TSA asserts.
    def time = Time.at(NativeCall.call(:pdf_timestamp_get_time, 'time', handle)).utc

    def serial = NativeCall.take_string(NativeCall.call(:pdf_timestamp_get_serial, 'serial', handle)).to_s
    def tsa_name = NativeCall.take_string(NativeCall.call(:pdf_timestamp_get_tsa_name, 'tsa_name', handle)).to_s
    def policy_oid = NativeCall.take_string(NativeCall.call(:pdf_timestamp_get_policy_oid, 'policy_oid', handle)).to_s

    # @return [Symbol] the message-imprint hash algorithm.
    def hash_algorithm
      code = NativeCall.call(:pdf_timestamp_get_hash_algorithm, 'hash_algorithm', handle)
      HASH_ALGORITHMS.fetch(code) { NativeCall.raise_for(5, 'hash_algorithm') }
    end

    # @return [String] the hashed message imprint.
    def message_imprint = out_bytes(:pdf_timestamp_get_message_imprint, 'message_imprint')

    # Verify the token's signature and its message digest.
    # @return [Symbol] :valid, :invalid or :unknown (no verdict: a bare
    #   TSTInfo, or a signer the library does not check).
    def verify
      err = ::FFI::MemoryPointer.new(:int32)
      ok = Bindings.pdf_timestamp_verify(handle, err)
      code = err.read_int32
      return :unknown if !ok && code == 8

      NativeCall.raise_for(code, 'verify') unless code.zero?
      ok ? :valid : :invalid
    end

    # Free the token. Idempotent.
    def close
      h = @tracker[0]
      @tracker[0] = nil
      Bindings.pdf_timestamp_free(h) if h
      nil
    end

    # @api private
    def self.finalizer(tracker)
      proc do
        h = tracker[0]
        tracker[0] = nil
        Bindings.pdf_timestamp_free(h) if h
      end
    end

    private

    # Bytes borrowed from the token: copied out, never freed.
    def out_bytes(fn, op)
      len = ::FFI::MemoryPointer.new(:size_t)
      ptr = NativeCall.call(fn, op, handle, len)
      NativeCall.raise_for(0, op) if ptr.nil? || ptr.null?
      ptr.read_bytes(len.read(:size_t)).b
    end
  end

  # A client of an RFC 3161 time-stamping authority.
  class TsaClient
    HASH = { sha1: 1, sha256: 2, sha384: 3, sha512: 4 }.freeze

    # @param url [String] the TSA's URL.
    # @param timeout [Integer] seconds.
    # @param hash_algorithm [Symbol] :sha1, :sha256, :sha384 or :sha512.
    def initialize(url, username: nil, password: nil, timeout: 30, hash_algorithm: :sha256, nonce: true,
                   cert_req: true)
      alg = HASH.fetch(hash_algorithm) { raise ::PdfOxide::ArgumentError, "hash_algorithm must be one of #{HASH.keys}" }
      handle = NativeCall.call(:pdf_tsa_client_create, 'TsaClient.new', url.to_s, username&.to_s, password&.to_s,
                               timeout, alg, nonce ? true : false, cert_req ? true : false)
      NativeCall.raise_for(0, 'TsaClient.new') if handle.nil? || handle.null?
      @tracker = [handle]
      ObjectSpace.define_finalizer(self, self.class.finalizer(@tracker))
    end

    # @api private
    def handle
      h = @tracker[0]
      raise InvalidStateError, 'TsaClient has been closed' if h.nil?

      h
    end

    # Ask the TSA to timestamp `data`.
    # @return [Timestamp]
    def request_timestamp(data)
      mem, len = NativeCall.byte_buffer(data)
      wrap(NativeCall.call(:pdf_tsa_request_timestamp, 'request_timestamp', handle, mem, len), 'request_timestamp')
    end

    # Ask the TSA to timestamp a hash computed with `algorithm`.
    # @return [Timestamp]
    def request_timestamp_hash(hash, algorithm)
      alg = HASH.fetch(algorithm) { raise ::PdfOxide::ArgumentError, "algorithm must be one of #{HASH.keys}" }
      mem, len = NativeCall.byte_buffer(hash)
      wrap(NativeCall.call(:pdf_tsa_request_timestamp_hash, 'request_timestamp_hash', handle, mem, len, alg),
           'request_timestamp_hash')
    end

    # Free the client. Idempotent.
    def close
      h = @tracker[0]
      @tracker[0] = nil
      Bindings.pdf_tsa_client_free(h) if h
      nil
    end

    # @return [Boolean]
    def closed?
      @tracker[0].nil?
    end

    # Timestamp signature `signature_index` of `pdf` through the TSA at
    # `tsa_url`.
    # @return [String] the updated PDF (BINARY).
    def self.add_timestamp(pdf, signature_index, tsa_url)
      mem, len = NativeCall.byte_buffer(pdf)
      out = ::FFI::MemoryPointer.new(:pointer)
      out_len = ::FFI::MemoryPointer.new(:size_t)
      ok = NativeCall.call(:pdf_add_timestamp, 'add_timestamp', mem, len, signature_index, tsa_url.to_s, out, out_len)
      ptr = out.read_pointer
      NativeCall.raise_for(0, 'add_timestamp') if !ok || ptr.null?
      begin
        ptr.read_bytes(out_len.read(:size_t)).b
      ensure
        Bindings.free_bytes(ptr)
      end
    end

    # @api private
    def self.finalizer(tracker)
      proc do
        h = tracker[0]
        tracker[0] = nil
        Bindings.pdf_tsa_client_free(h) if h
      end
    end

    private

    def wrap(ptr, op)
      NativeCall.raise_for(0, op) if ptr.nil? || ptr.null?
      Timestamp.new(ptr)
    end
  end
end
