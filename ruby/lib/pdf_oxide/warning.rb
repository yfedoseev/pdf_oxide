# frozen_string_literal: true

require 'json'

module PdfOxide
  # One structured diagnostic raised while a document was parsed.
  #
  # The C ABI hands warnings across as a JSON array because JSON is the right
  # *wire* format — it is the frozen contract, and fields can be added without
  # touching a C signature. It is the wrong API format, so the parse happens
  # here rather than in every application.
  #
  # `category` is a plain String, never a Symbol and never a frozen constant
  # set. The Rust `WarningCategory` it mirrors is `#[non_exhaustive]` and gains
  # members in minor releases; a binding that mapped it onto a closed set would
  # turn a routine minor release into a failure for its users. Compare against
  # {CATEGORIES} when you recognise a token, and pass anything else through.
  class Warning
    # @return [String] the snake_case category token, e.g. `"spec_violation"`.
    #   An open set — never match on it exhaustively.
    attr_reader :category

    # @return [Integer, nil] the 0-based page index, or nil for a
    #   document-scoped warning (xref recovery, trailer parse, and so on).
    #   nil and 0 are different answers.
    attr_reader :page

    # @return [String] free-form message, matching the library's log output.
    attr_reader :message

    # @return [String, nil] the ISO 32000-1 clause, e.g. `"7.3.8.1"`, or nil.
    attr_reader :spec_section

    # The category tokens known when this binding was generated. The set is
    # open: treat an unlisted token as valid and pass it through.
    CATEGORIES = {
      spec_violation: 'spec_violation',
      to_unicode_missing: 'to_unicode_missing',
      xref_recovery: 'xref_recovery',
      operator_cap_exceeded: 'operator_cap_exceeded',
      type3_font: 'type3_font',
      eof_premature: 'eof_premature',
      encryption: 'encryption',
      font: 'font'
    }.freeze

    def initialize(category:, page:, message:, spec_section:)
      @category = category
      @page = page
      @message = message
      @spec_section = spec_section
      freeze
    end

    # Parse the C ABI's JSON array into records.
    #
    # Every "nothing to report" shape is an empty Array and not an exception: a
    # clean document is the common case, and a caller who learns to rescue here
    # stops noticing the real failures.
    #
    # @param raw [String] the JSON array from the C ABI.
    # @return [Array<Warning>]
    # @raise [JSON::ParserError] if the payload is malformed.
    def self.parse(raw)
      return [] if raw.nil? || raw.empty? || raw == '[]' || raw == 'null'

      parsed = JSON.parse(raw)
      raise JSON::ParserError, "expected a JSON array, got #{parsed.class}" unless parsed.is_a?(Array)

      parsed.map do |e|
        new(
          category: e['category'].to_s,
          page: e['page'],
          message: e['message'].to_s,
          spec_section: e['spec_section']
        )
      end
    end

    # @return [Boolean] true when the warning belongs to the document rather
    #   than to a page.
    def document_scoped?
      @page.nil?
    end

    def to_s
      document_scoped? ? "[#{@category}] #{@message}" : "[#{@category}] p#{@page}: #{@message}"
    end

    def ==(other)
      other.is_a?(Warning) &&
        other.category == @category && other.page == @page &&
        other.message == @message && other.spec_section == @spec_section
    end
    alias eql? ==

    def hash
      [@category, @page, @message, @spec_section].hash
    end
  end
end
