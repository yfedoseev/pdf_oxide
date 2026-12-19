# frozen_string_literal: true

module PdfOxide
  # PDF/A · PDF/X · PDF/UA compliance validation (v0.3.50).
  #
  # Mirrors `fyi.oxide.pdf.PdfValidator`.  Stateless façade.
  #
  # @example
  #   PdfOxide::PdfDocument.open('compliant.pdf') do |doc|
  #     puts PdfOxide::PdfValidator.pdf_a?(doc, level: :a1b)
  #   end
  module PdfValidator
    module_function

    # PDF/A level → cdylib wire-format integer.
    #
    # Matches `src/ffi.rs:1225` (`0=A1b 1=A1a 2=A2b 3=A2a 4=A2u 5=A3b
    # 6=A3a 7=A3u`). Every binding (Java, Ruby, PHP, C#, Go) sends the
    # SAME integer for the same PDF/A level — the "B before A"
    # intra-level order is the cdylib's contract, not a Ruby choice.
    PDF_A_LEVELS = { a1b: 0, a1a: 1, a2b: 2, a2a: 3, a2u: 4, a3b: 5, a3a: 6, a3u: 7 }.freeze

    # PDF/UA level → cdylib wire-format integer.
    #
    # Matches `src/ffi.rs:5538` (`level == 2 → UA-2, else UA-1`).
    # 1-indexed, not 0-indexed; mirrors the C# `PdfUaLevel` enum.
    PDF_UA_LEVELS = { ua1: 1, ua2: 2 }.freeze

    # Result accessors per check: verdict, error count, error text, free.
    RESULT_ACCESSORS = {
      pdf_a: %i[pdf_pdf_a_is_compliant pdf_pdf_a_error_count pdf_pdf_a_get_error pdf_pdf_a_results_free],
      pdf_ua: %i[pdf_pdf_ua_is_accessible pdf_pdf_ua_error_count pdf_pdf_ua_get_error pdf_pdf_ua_results_free]
    }.freeze

    # @return [Boolean] PDF/A compliance for `level`.
    # @raise [UnsupportedFeatureError] the loaded library has no PDF/A validator.
    # @raise [ComplianceError] the validation could not be run.
    def pdf_a?(doc, level: :a1b)
      validate_pdf_a(doc, level: level)[:compliant]
    end

    # @return [Boolean] PDF/UA compliance for `level`.
    # @raise [UnsupportedFeatureError] the loaded library has no PDF/UA validator.
    # @raise [ComplianceError] the validation could not be run.
    def pdf_ua?(doc, level: :ua1)
      validate_pdf_ua(doc, level: level)[:compliant]
    end

    # @return [Hash] PDF/A validation result: { compliant:, violations: }, the
    #   violations being the validator's error messages.
    def validate_pdf_a(doc, level: :a1b)
      raise ::PdfOxide::ArgumentError, 'doc cannot be nil' if doc.nil?

      ordinal = PDF_A_LEVELS.fetch(level) do
        raise ::PdfOxide::ArgumentError, "unknown PDF/A level: #{level.inspect}"
      end
      run_check(:pdf_a, :pdf_validate_pdf_a_level) do |err|
        doc.with_handle { |h| Bindings.pdf_validate_pdf_a_level(h, ordinal, err) }
      end
    end

    # @return [Hash] PDF/UA validation result: { compliant:, violations: }.
    def validate_pdf_ua(doc, level: :ua1)
      raise ::PdfOxide::ArgumentError, 'doc cannot be nil' if doc.nil?

      ordinal = PDF_UA_LEVELS.fetch(level) do
        raise ::PdfOxide::ArgumentError, "unknown PDF/UA level: #{level.inspect}"
      end
      run_check(:pdf_ua, :pdf_validate_pdf_ua) do |err|
        doc.with_handle { |h| Bindings.pdf_validate_pdf_ua(h, ordinal, err) }
      end
    end

    # Run a validator and read its result. A validator the library does not
    # export, a failed run, a missing result, or a failed read raises: none of
    # them is a "not compliant" verdict.
    def self.run_check(kind, validator_sym)
      unless Bindings.respond_to?(validator_sym)
        raise UnsupportedFeatureError.new("#{validator_sym} is not in the loaded library", op: validator_sym.to_s)
      end

      err = ::FFI::MemoryPointer.new(:int32)
      result_ptr = yield(err)
      code = err.read_int32
      raise ComplianceError.new("#{validator_sym} failed (#{code})", code: code, op: validator_sym.to_s) if code != 0
      if result_ptr.nil? || result_ptr.null?
        raise ComplianceError.new("#{validator_sym} returned no result", op: validator_sym.to_s)
      end

      read_results(result_ptr, *RESULT_ACCESSORS.fetch(kind))
    rescue ::FFI::NotFoundError
      raise UnsupportedFeatureError.new("#{validator_sym} is not in the loaded library", op: validator_sym.to_s)
    end
    private_class_method :run_check

    # The verdict and error messages of a result handle, which is freed.
    # The accessors take (results, int32_t *error_code); both args are passed.
    def self.read_results(result_ptr, verdict_sym, count_sym, error_sym, free_sym)
      err = ::FFI::MemoryPointer.new(:int32)
      compliant = Bindings.send(verdict_sym, result_ptr, err)
      code = err.read_int32
      raise ComplianceError.new("#{verdict_sym} failed (#{code})", code: code, op: verdict_sym.to_s) if code != 0

      violations = Array.new(Bindings.send(count_sym, result_ptr)) do |i|
        ptr = Bindings.send(error_sym, result_ptr, i, err)
        code = err.read_int32
        if code != 0 || ptr.nil? || ptr.null?
          raise ComplianceError.new("#{error_sym} failed (#{code})", code: code, op: error_sym.to_s)
        end

        StringMarshaller.from_c_string(ptr)
      end
      { compliant: compliant, violations: violations }
    ensure
      Bindings.send(free_sym, result_ptr)
    end
    private_class_method :read_results
  end
end
