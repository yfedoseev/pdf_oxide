# frozen_string_literal: true

module PdfOxide
  # Whether a String given to open a document is the PDF's bytes or a path.
  #
  # A NUL byte never occurs in a path and is in nearly every PDF (binary
  # streams, the binary comment after the header), and File.exist? raises on
  # one, so it decides first. Otherwise an existing file is a path, even one
  # whose name contains "%PDF-". Otherwise a "%PDF-" header in the first 1024
  # bytes marks PDF bytes: ISO 32000-1 section 7.5.2 puts the header on the
  # first line, and readers accept it after leading junk within that window.
  # (The core parser itself looks further, up to 8192 bytes; input whose
  # header lies past the first 1024 is opened by saving it to a file.)
  module Source
    HEADER_WINDOW = 1024
    # The longest input echoed back in a not-found message.
    SHOWN_PATH_LIMIT = 512

    module_function

    # The String form of a path-like source (a Pathname, say), else the source.
    def normalize(source)
      source.respond_to?(:to_path) ? source.to_path : source
    end

    # @return [Boolean] true when `source` is PDF bytes rather than a path.
    def pdf_bytes?(source)
      return false unless source.is_a?(String) && !source.empty?

      binary = source.b
      return true if binary.include?("\0")
      return false if file?(source)

      binary.byteslice(0, HEADER_WINDOW).include?('%PDF-')
    end

    # Whether `source` names an existing file. A string File.exist? cannot
    # take (one in an encoding paths cannot use, such as UTF-16) is no path.
    def file?(source)
      File.exist?(source)
    rescue ::ArgumentError, ::EncodingError
      false
    end

    # The message for a source that is neither PDF bytes nor an existing file.
    # A path is named; anything that does not read as one (binary bytes, a
    # very long string) is described by its size instead of being echoed.
    def not_found_message(source)
      return "file not found (got #{source.class.name})" unless source.is_a?(String)

      text = source.b.force_encoding(Encoding::UTF_8)
      readable = text.bytesize <= SHOWN_PATH_LIMIT && text.valid_encoding? && !text.match?(/[[:cntrl:]\p{Cf}]/)
      readable ? "file not found: #{text}" : "file not found, and not PDF bytes (#{source.bytesize} bytes)"
    end
  end
end
