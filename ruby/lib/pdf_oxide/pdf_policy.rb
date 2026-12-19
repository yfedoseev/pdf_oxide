# frozen_string_literal: true

module PdfOxide
  # Process-global crypto-governance policy (v0.3.50).
  #
  # Mirrors `fyi.oxide.pdf.PdfPolicy`.  Selects which cryptographic
  # algorithms are accepted for reads and writes.  Composes with the
  # build-time feature flags (`legacy-crypto`, `fips`) — if a build
  # lacks `legacy-crypto`, COMPAT can't enable RC4/MD5-KDF regardless
  # of policy.
  #
  # **Set-once semantics.**  pdf_oxide installs the policy at most
  # once per process: call {.set} **before** any other pdf_oxide
  # operation.  A second `.set` call — or one after any document has
  # been opened — raises with a message containing "already set".
  module PdfPolicy
    # Policy modes (mirrors Java's `PolicyMode` enum).
    MODES = { compat: 0, strict: 1, fips_strict: 2 }.freeze
    ORDINAL_TO_MODE = MODES.invert.freeze

    module_function

    # The C ABI's policy grammar names each mode.
    MODE_SPEC = { compat: 'compat', strict: 'strict', fips_strict: 'fips-strict' }.freeze

    # @return [Symbol] the current process policy mode (:compat / :strict / :fips_strict).
    def current
      ptr = Bindings.pdf_oxide_crypto_policy
      spec = ptr.read_string
      Bindings.free_string(ptr)
      base = spec.split(';', 2).first.to_s.strip
      MODE_SPEC.key(base) or raise InternalError, "unrecognised crypto policy #{spec.inspect}"
    end

    # Set the process-global policy mode.  Call before any other
    # pdf_oxide operation.
    # @param mode [Symbol]
    # @raise [InternalError] policy was already set.
    def set(mode)
      spec = MODE_SPEC.fetch(mode) do
        raise ::PdfOxide::ArgumentError, "mode must be one of #{MODES.keys.inspect}, got #{mode.inspect}"
      end
      case Bindings.pdf_oxide_crypto_set_policy(spec)
      when 0 then mode
      when 3 then raise InternalError, 'policy already set'
      else raise InternalError, "policy #{spec.inspect} rejected"
      end
    end

    # @return [String] the crypto provider in use (e.g. "rust-crypto" or
    #   "aws-lc-rs"), or the one that would be installed.
    def active_provider
      NativeCall.take_string(Bindings.pdf_oxide_crypto_active_provider) or
        raise InternalError.new('crypto_active_provider returned null', op: 'active_provider')
    end

    # @return [Boolean] whether the FIPS-validated provider is compiled in.
    def fips_available?
      Bindings.pdf_oxide_crypto_fips_available == 1
    end

    # Install the FIPS-validated provider for the process. Call before any
    # other crypto operation.
    # @raise [UnsupportedFeatureError] the build has no FIPS provider.
    # @raise [InternalError] a provider is already installed.
    def use_fips!
      case Bindings.pdf_oxide_crypto_use_fips
      when 0 then true
      when 1 then raise UnsupportedFeatureError.new('the FIPS provider is not compiled in', code: 8, op: 'use_fips!')
      when 2 then raise InternalError.new('a crypto provider is already installed', op: 'use_fips!')
      else raise InternalError.new('use_fips failed', op: 'use_fips!')
      end
    end

    # @return [Array<String>] the algorithms exercised so far this process.
    def crypto_inventory
      NativeCall.take_string(Bindings.pdf_oxide_crypto_inventory).to_s.split(',').map(&:strip).reject(&:empty?)
    end

    # @return [String] a CycloneDX 1.6 cryptographic bill of materials (JSON)
    #   of the algorithms exercised so far this process.
    def cbom
      NativeCall.take_string(Bindings.pdf_oxide_crypto_cbom) or
        raise InternalError.new('crypto_cbom returned null', op: 'cbom')
    end

    # @return [Symbol] :compat preset (accept all algorithms).
    def compat
      :compat
    end

    # @return [Symbol] :strict preset (reject legacy algorithms).
    def strict
      :strict
    end

    # @return [Symbol] :fips_strict preset (FIPS 140-3 only).
    def fips_strict
      :fips_strict
    end
  end
end
