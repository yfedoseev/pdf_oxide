# frozen_string_literal: true

# Ruby bindings for pdf_oxide — high-performance PDF processing.
#
# Idiomatic 9-class API mirroring the Java binding's shape at
# `fyi.oxide.pdf.*`.  All native calls route through the FFI layer
# at `PdfOxide::FFI::Bindings`; UTF-8 marshalling is via
# `PdfOxide::FFI::StringMarshaller`.
#
# Public surface:
#   - {PdfOxide::PdfDocument}     — read-only entry point.
#   - {PdfOxide::PdfPage}         — per-page view.
#   - {PdfOxide::Pdf}             — create + transform (markdown/html/text → PDF).
#   - {PdfOxide::DocumentEditor}  — write-side: form-fill, redaction, save.
#   - {PdfOxide::AutoExtractor}   — typed-reason auto-extraction.
#   - {PdfOxide::MarkdownConverter} — PDF → Markdown / HTML.
#   - {PdfOxide::PdfValidator}    — PDF/A · PDF/UA compliance.
#   - {PdfOxide::PdfSigner}       — PAdES B/T/LT/LTA signing.
#   - {PdfOxide::PdfPolicy}       — process-global crypto-governance.

require 'ffi'

require_relative 'pdf_oxide/version'
require_relative 'pdf_oxide/errors'
require_relative 'pdf_oxide/ffi/library'
require_relative 'pdf_oxide/ffi/bindings'
require_relative 'pdf_oxide/ffi/string_marshaller'

# A library of another version is refused before any other call reaches it.
PdfOxide::FFI::Library.version_mismatch(
  PdfOxide::FFI::StringMarshaller.from_c_string(PdfOxide::FFI::Bindings.pdf_oxide_version),
  PdfOxide::FFI::Library.library_path
)&.then { |msg| raise PdfOxide::InternalError, msg }
require_relative 'pdf_oxide/synchronized'
require_relative 'pdf_oxide/source'

module PdfOxide
  # Convenience constants reaching into the FFI sub-module.  Keeps
  # downstream callers free of the `PdfOxide::FFI::` prefix when
  # accessing the binding layer; matches the Java binding's flat shape.
  Bindings         = FFI::Bindings
  StringMarshaller = FFI::StringMarshaller
end

require_relative 'pdf_oxide/warning'
require_relative 'pdf_oxide/pdf_page'
require_relative 'pdf_oxide/markdown_converter'
require_relative 'pdf_oxide/auto_extractor'
require_relative 'pdf_oxide/pdf_document'
require_relative 'pdf_oxide/pdf'
require_relative 'pdf_oxide/document_builder'
require_relative 'pdf_oxide/signatures'
require_relative 'pdf_oxide/document_editor'
# Native calls release the GVL, so each class that owns a native handle takes a
# lock of its own around every public method. A document is only read through
# its handle, so its methods share the lock and threads reading one document
# run together; closing it takes the lock alone. The builders and the editor
# change their handles, so every call on one takes its lock alone.
PdfOxide::Synchronized.wrap(PdfOxide::PdfDocument, shared: :all_but, exclusive: %i[close])
PdfOxide::Synchronized.wrap(PdfOxide::Pdf)
PdfOxide::Synchronized.wrap(PdfOxide::DocumentEditor)
PdfOxide::Synchronized.wrap(PdfOxide::DocumentBuilder)
# The signing and font handles are read by their calls and freed by close:
# calls share the lock, close takes it alone, so a close never frees a handle
# a call on another thread is still using. A page builder changes its handle,
# so every call on one takes its lock alone.
PdfOxide::Synchronized.wrap(PdfOxide::Certificate, shared: :all_but, exclusive: %i[close])
PdfOxide::Synchronized.wrap(PdfOxide::Signature, shared: :all_but, exclusive: %i[close])
PdfOxide::Synchronized.wrap(PdfOxide::Timestamp, shared: :all_but, exclusive: %i[close])
PdfOxide::Synchronized.wrap(PdfOxide::TsaClient)
PdfOxide::Synchronized.wrap(PdfOxide::EmbeddedFont)
PdfOxide::Synchronized.wrap(PdfOxide::PageBuilder)
require_relative 'pdf_oxide/pdf_signer'
require_relative 'pdf_oxide/pdf_validator'
require_relative 'pdf_oxide/pdf_policy'

module PdfOxide
  class << self
    # Open a PDF for reading.
    # @return [PdfDocument]
    def open(source, password: nil, &block)
      PdfDocument.open(source, password: password, &block)
    end

    # @return [String] the gem version.
    def version
      VERSION
    end

    # @return [String] the version of the native library this gem loaded, which
    #   equals {#version} unless the gem was paired with the wrong library.
    def native_version
      FFI::StringMarshaller.from_c_string(FFI::Bindings.pdf_oxide_version)
    end

    # Set the process-global content-stream operator cap.
    #
    # A negative `limit` restores the default (1,000,000); any
    # non-negative value (including 0) becomes the explicit cap.
    #
    # @param limit [Integer]
    # @return [Integer] the previous cap (or -1 if the default was active).
    def set_max_ops_per_stream(limit)
      Bindings.pdf_oxide_set_max_ops_per_stream(Integer(limit))
    end

    # Toggle the process-global U+FFFD (unmapped-glyph) preservation flag
    # used by the high-level text extraction accessors.
    #
    # @param preserve [Boolean, Integer] truthy / non-zero = preserve,
    #   falsey / 0 = filter (the v0.3.54 default).
    # @return [Integer] the previous value (`0` or `1`).
    def set_preserve_unmapped_glyphs(preserve)
      # preserve may be Boolean or Integer; avoid numeric predicates that
      # would raise on a Boolean (e.g. true.zero?). falsey / 0 = filter.
      flag = [false, nil, 0].include?(preserve) ? 0 : 1
      Bindings.pdf_oxide_set_preserve_unmapped_glyphs(flag)
    end
  end
end
