# frozen_string_literal: true

require 'spec_helper'

# Arguments the C ABI would read past or truncate are refused before the
# native call with PdfOxide::ArgumentError: a radio button that is not
# [value, x, y, width, height], a page index outside int32, a negative count
# for a size_t parameter. Library answers outside the C ABI's range raise
# instead of reading as a plausible value.
RSpec.describe 'builder and read arguments are checked' do
  include_context 'fixtures-present'

  def sample_bytes
    PdfOxide::Pdf.from_markdown("# Alpha\n\nBravo.\n", &:to_bytes)
  end

  it 'refuses a radio button that is not a five-element list' do
    PdfOxide::DocumentBuilder.create do |b|
      pg = b.a4_page
      [[['a', 10, 10, 20, 20], ['b', 40, 10]], [%w[a]], [['a', 1, 1, 1, 1, 1]], ['abcde'],
       [{ v: 'a' }]].each do |buttons|
        expect { pg.radio_group('g', buttons) }.to raise_error(PdfOxide::ArgumentError)
      end
      pg.radio_group('ok', [['a', 10, 10, 20, 20], ['b', 40, 10, 20, 20]], selected: 'a')
      pg.close
    end
  end

  it 'refuses a page index outside int32' do
    PdfOxide::PdfDocument.open(sample_bytes) do |doc|
      [1 << 32, 1 << 31].each do |page|
        expect { doc.page_box(page, :media) }.to raise_error(PdfOxide::ArgumentError)
        expect { doc.extract_text(page) }.to raise_error(PdfOxide::ArgumentError)
        expect { doc.words(page) }.to raise_error(PdfOxide::ArgumentError)
      end
    end
  end

  it 'refuses a negative count for a size_t parameter' do
    PdfOxide::DocumentBuilder.create do |b|
      pg = b.a4_page
      expect do
        pg.streaming_table(headers: %w[a], widths: [10], aligns: %i[left], mode: :sample, sample_rows: -1)
      end.to raise_error(PdfOxide::ArgumentError)
      expect do
        pg.streaming_table(headers: %w[a], widths: [10], aligns: %i[left], max_rowspan: -2)
      end.to raise_error(PdfOxide::ArgumentError)
      table = pg.streaming_table(headers: %w[a], widths: [10], aligns: %i[left])
      expect { table.batch_size = -1 }.to raise_error(PdfOxide::ArgumentError)
      expect { table.push_row(%w[x], rowspans: [-1]) }.to raise_error(PdfOxide::ArgumentError)
      expect { pg.columns(1 << 32, 1, 'x') }.to raise_error(PdfOxide::ArgumentError)
      pg.close
    end
  end

  it 'raises for a PAdES level ordinal the C ABI does not define' do
    sig = PdfOxide::Signature.allocate
    allow(sig).to receive(:handle).and_return(::FFI::Pointer::NULL)
    allow(PdfOxide::NativeCall).to receive(:call).and_return(7)
    expect { sig.pades_level }.to raise_error(PdfOxide::InternalError)
  end
end
