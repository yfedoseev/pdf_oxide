# frozen_string_literal: true

require 'spec_helper'

# A search match carries the box of each text run it touches and whether
# they were measured. Surface only: the measuring is tested in Rust.
RSpec.describe 'search match run boxes' do
  it 'gives each line of a match its own box inside the union' do
    bytes = PdfOxide::Pdf.from_text("One Two\nThree Four").to_bytes
    PdfOxide::PdfDocument.open(bytes) do |doc|
      matches = doc.search('Two Three', case_sensitive: true)
      expect(matches.length).to eq(1)
      match = matches.first
      expect(match[:span_boxes].length).to eq(2)
      match[:span_boxes].each do |box|
        expect(box[:width]).to be > 0
        expect(box[:x]).to be >= match[:bbox][:x] - 0.01
        expect(box[:x] + box[:width]).to be <= match[:bbox][:x] + match[:bbox][:width] + 0.01
      end
      expect(match[:bbox_from_glyphs]).to be(true)
    end
  end
end
