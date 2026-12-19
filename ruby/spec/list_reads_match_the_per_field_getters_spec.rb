# frozen_string_literal: true

require 'spec_helper'

# The word, character and line reads (one native call per list) answer, field
# for field, what the per-field C getters answer on the same page; and the
# record structs have the layout the library writes.
RSpec.describe 'list reads against the per-field getters' do
  include_context 'fixtures-present'

  let(:bindings) { PdfOxide::FFI::Bindings }

  def take(ptr)
    PdfOxide::FFI::StringMarshaller.from_c_string(ptr) || ''
  end

  def bbox(fn, list, index, err)
    out = Array.new(4) { FFI::MemoryPointer.new(:float) }
    bindings.public_send(fn, list, index, *out, err)
    x, y, width, height = out.map(&:read_float)
    { x: x, y: y, width: width, height: height }
  end

  def list(doc, open_fn, *args)
    err = FFI::MemoryPointer.new(:int32)
    bindings.public_send(open_fn, doc.send(:handle), *args, err)
  end

  %w[read_surface.pdf multi_column_table.pdf].each do |name|
    it "reads #{name} as the getters do" do
      PdfOxide::PdfDocument.open(fixture(name)) do |doc|
        err = FFI::MemoryPointer.new(:int32)

        words = doc.words(0)
        wl = list(doc, :pdf_document_extract_words, 0)
        expect(words.size).to eq(bindings.pdf_oxide_word_count(wl))
        words.each_with_index do |w, i|
          expect(w).to eq(text: take(bindings.pdf_oxide_word_get_text(wl, i, err)),
                          bbox: bbox(:pdf_oxide_word_get_bbox, wl, i, err),
                          font_name: take(bindings.pdf_oxide_word_get_font_name(wl, i, err)),
                          font_size: bindings.pdf_oxide_word_get_font_size(wl, i, err),
                          bold: bindings.pdf_oxide_word_is_bold(wl, i, err))
        end
        bindings.pdf_oxide_word_list_free(wl)

        lines = doc.text_lines(0)
        ll = list(doc, :pdf_document_extract_text_lines, 0)
        expect(lines.size).to eq(bindings.pdf_oxide_line_count(ll))
        lines.each_with_index do |l, i|
          expect(l).to eq(text: take(bindings.pdf_oxide_line_get_text(ll, i, err)),
                          bbox: bbox(:pdf_oxide_line_get_bbox, ll, i, err),
                          word_count: bindings.pdf_oxide_line_get_word_count(ll, i, err))
        end
        bindings.pdf_oxide_line_list_free(ll)

        chars = doc.extract_chars(0)
        cl = list(doc, :pdf_document_extract_chars_with_reading_order, 0, 0)
        expect(chars.size).to eq(bindings.pdf_oxide_char_count(cl))
        chars.each_with_index do |c, i|
          expect(c[:character]).to eq(bindings.pdf_oxide_char_get_char(cl, i, err))
          expect(c[:bbox]).to eq(bbox(:pdf_oxide_char_get_bbox, cl, i, err))
          expect(c[:font_name]).to eq(take(bindings.pdf_oxide_char_get_font_name(cl, i, err)))
          expect(c[:font_size]).to eq(bindings.pdf_oxide_char_get_font_size(cl, i, err))
          expect(c[:synthetic]).to eq(bindings.pdf_oxide_char_get_synthetic(cl, i, err))
          expect(c[:ascent]).to eq(bindings.pdf_oxide_char_get_ascent(cl, i, err))
          expect(c[:descent]).to eq(bindings.pdf_oxide_char_get_descent(cl, i, err))
          expect(c[:rendered_advance]).to eq(bindings.pdf_oxide_char_get_rendered_advance(cl, i, err))
          expect(c[:sequence]).to eq(bindings.pdf_oxide_char_get_sequence(cl, i, err))
          m = FFI::MemoryPointer.new(:float, 6)
          expect(c[:matrix]).to eq(bindings.pdf_oxide_char_get_matrix(cl, i, m, err) ? m.read_array_of_float(6) : nil)
          rgb = FFI::MemoryPointer.new(:float, 3)
          bindings.pdf_oxide_char_get_color(cl, i, rgb, err)
          expect(c[:color]).to eq(rgb.read_array_of_float(3))
          expect(c[:stroke_color]).to eq(
            bindings.pdf_oxide_char_get_stroke_color(cl, i, rgb, err) ? rgb.read_array_of_float(3) : nil
          )
          expect(c[:render_mode]).to eq(bindings.pdf_oxide_char_get_render_mode(cl, i, err))
        end
        bindings.pdf_oxide_char_list_free(cl)
      end
    end
  end

  it 'declares the records with the layout the library writes' do
    # The sizes are a 64-bit process's (8-byte pointers).
    skip 'the record sizes below are a 64-bit layout' unless FFI::Platform::ADDRESS_SIZE == 64
    expect(bindings::StrRecord.size).to eq(16)
    expect([bindings::WordRecord.size, bindings::WordRecord.offset_of(:is_bold)]).to eq([72, 64])
    expect([bindings::CharRecord.size, bindings::CharRecord.offset_of(:color),
            bindings::CharRecord.offset_of(:has_stroke_color)]).to eq([128, 96, 121])
    expect([bindings::LineRecord.size, bindings::LineRecord.offset_of(:word_count)]).to eq([40, 32])
  end
end
