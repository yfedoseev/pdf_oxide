# frozen_string_literal: true

require 'spec_helper'

# The images a page paints are listed with their size and placement without
# decoding them. Surface only: the reading is tested in Rust.
RSpec.describe 'page image handles' do
  fixture = File.expand_path('../../tests/fixtures/image_placements.pdf', __dir__)

  it 'lists every painted image with its placement' do
    PdfOxide::PdfDocument.open(fixture) do |doc|
      got = doc.page_image_handles(0)
      expect(got.length).to eq(3)
      first = got.first
      expect(first).to include(width: 16, height: 16, color_space: 'DeviceGray', bits_per_component: 8,
                               rotation: 0, inline: false)
      expect(first[:matrix]).to eq([200.0, 0.0, 0.0, 100.0, 50.0, 60.0])
      expect(first[:bbox]).to eq(x: 50.0, y: 60.0, width: 200.0, height: 100.0)
      expect(got[1][:rotation]).to eq(90)
      expect(got[2][:inline]).to be(true)
      expect { doc.page_image_handles(9) }.to raise_error(PdfOxide::Error)
    end
  end
end
