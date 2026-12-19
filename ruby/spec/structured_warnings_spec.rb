# frozen_string_literal: true

# Structured diagnostics as native records.
#
# The C ABI hands warnings across as a JSON array because JSON is the right
# WIRE format — it is the frozen contract, and fields can be added without
# touching a C signature. It is the wrong API format: returning the string
# would push the parsing burden onto every Ruby application.
#
# The release-safety property is the unknown category. Rust's WarningCategory
# is #[non_exhaustive] and gains members in minor releases, so `category` is a
# plain String rather than a Symbol from a frozen set. Had it been closed, a
# routine minor release would break every caller of this gem.
#
# These drive Warning.parse directly rather than a live document, so they run
# without the native library and can feed a category that does not exist yet —
# the only way to test the property that matters.

require 'json'
require_relative '../lib/pdf_oxide/warning'

RSpec.describe PdfOxide::Warning do
  describe '.parse' do
    # The one that matters.
    it 'deserialises an unknown category verbatim' do
      raw = JSON.generate([{ 'category' => 'a_category_from_a_future_release',
                             'page' => 3,
                             'message' => 'something new happened',
                             'spec_section' => '9.9.9' }])

      got = described_class.parse(raw)

      expect(got.size).to eq(1)
      expect(got.first.category).to eq('a_category_from_a_future_release')
      expect(got.first.page).to eq(3)
    end

    it 'returns records, not a String' do
      raw = JSON.generate([{ 'category' => 'spec_violation',
                             'page' => 0,
                             'message' => 'SPEC VIOLATION: No newline after stream keyword',
                             'spec_section' => '7.3.8.1' }])

      w = described_class.parse(raw).first

      expect(w).to be_a(described_class)
      expect(w.category).to eq(described_class::CATEGORIES[:spec_violation])
      expect(w.page).to eq(0)
      expect(w.spec_section).to eq('7.3.8.1')
    end

    # nil and 0 are different answers: a document-scoped warning (xref
    # recovery, trailer parse) has no page at all.
    it 'leaves a document-scoped warning without a page' do
      raw = JSON.generate([{ 'category' => 'xref_recovery',
                             'page' => nil,
                             'message' => 'Xref table corrupt; reconstructing',
                             'spec_section' => nil }])

      w = described_class.parse(raw).first

      expect(w.page).to be_nil
      expect(w.spec_section).to be_nil
      expect(w).to be_document_scoped
    end

    # A clean document is the common case; every "nothing to report" shape must
    # be an empty Array, or callers learn to rescue and stop noticing real
    # failures.
    it 'treats every empty payload as no warnings, not an error' do
      ['', '[]', 'null', nil].each do |raw|
        expect(described_class.parse(raw)).to eq([]), "for #{raw.inspect}"
      end
    end

    # Forward compatibility in the other direction: new FIELDS are ignored too.
    it 'ignores unknown fields' do
      raw = JSON.generate([{ 'category' => 'font', 'page' => 1, 'message' => 'm',
                             'spec_section' => nil, 'severity' => 'advisory',
                             'introduced_in' => '0.4.0' }])

      w = described_class.parse(raw).first

      expect(w.category).to eq('font')
      expect(w.page).to eq(1)
    end

    # Without this, every permissive case above could be satisfied by a parse
    # that never fails and returns nothing.
    it 'raises on a malformed payload' do
      expect { described_class.parse('[{"category":') }.to raise_error(JSON::ParserError)
      expect { described_class.parse('{"category":"font"}') }.to raise_error(JSON::ParserError)
    end

    it 'keeps order and per-entry pages' do
      raw = JSON.generate([
                            { 'category' => 'type3_font', 'page' => 0, 'message' => 'a', 'spec_section' => nil },
                            { 'category' => 'encryption', 'page' => 2, 'message' => 'b', 'spec_section' => nil },
                            { 'category' => 'font', 'page' => nil, 'message' => 'c', 'spec_section' => nil }
                          ])

      got = described_class.parse(raw)

      expect(got.map(&:message)).to eq(%w[a b c])
      expect(got[1].page).to eq(2)
      expect(got[2].page).to be_nil
    end
  end

  describe '#to_s' do
    # Log output must not invent a page for a warning that has none.
    it 'omits the page when there is none' do
      paged = described_class.new(category: 'font', page: 4, message: 'm', spec_section: nil)
      scoped = described_class.new(category: 'xref_recovery', page: nil, message: 'm', spec_section: nil)

      expect(paged.to_s).to include('p4')
      expect(scoped.to_s).to eq('[xref_recovery] m')
    end
  end

  # The constants are the wire tokens, not prettified names: WarningCategory is
  # #[serde(rename_all = "snake_case")] on the Rust side, so a constant that did
  # not match would compare unequal against every real warning and never fire.
  describe 'CATEGORIES' do
    it 'holds the snake_case wire tokens' do
      expect(described_class::CATEGORIES[:spec_violation]).to eq('spec_violation')
      expect(described_class::CATEGORIES[:to_unicode_missing]).to eq('to_unicode_missing')
      expect(described_class::CATEGORIES[:operator_cap_exceeded]).to eq('operator_cap_exceeded')
      expect(described_class::CATEGORIES).to be_frozen
    end
  end
end
