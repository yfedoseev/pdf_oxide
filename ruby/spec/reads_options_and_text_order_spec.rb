# frozen_string_literal: true

require 'spec_helper'

# The document and page reads, the conversion options, the content-stream
# text order and the declared font metrics are reachable from Ruby. Surface
# only: each method exists, answers in its shape on the shared synthetic
# fixture, and one value round-trips; semantics are tested in Rust.
RSpec.describe PdfOxide::PdfDocument do
  include_context 'fixtures-present'

  def with_read_surface(&block)
    PdfOxide::PdfDocument.open(fixture('read_surface.pdf'), &block)
  end

  it 'answers every document and page read in its shape' do
    with_read_surface do |doc|
      document_reads = {
        effective_metadata: Hash, file_identifier: Array, optional_content: NilClass,
        document_additional_actions: Array, signature_field_constraints: Array,
        pdf_extensions: Array, collection_items: Array, alternate_presentations: Array,
        related_files: Array, document_javascript: Array, web_capture: NilClass,
        associated_files: Array, piece_info: Array
      }
      page_reads = {
        page_xmp_metadata: NilClass, page_thumbnail: NilClass, page_transition: Hash,
        page_user_unit: Float, page_tab_order: String, page_display_duration: Float,
        page_last_modified: Hash, page_font_descriptors: Array, page_viewports: Array,
        separation_info: NilClass, page_box_color_info: NilClass, page_additional_actions: Array,
        three_d: Array, rich_media: Array, associated_files: Array, piece_info: Array
      }
      document_reads.each { |name, shape| expect(doc.public_send(name)).to be_a(shape), name.to_s }
      page_reads.each { |name, shape| expect(doc.public_send(name, 0)).to be_a(shape), name.to_s }
      expect(doc.name_tree('Dests').first['name']).to eq('Intro')
      expect(doc.structure_element_by_id('no-such-id')).to be_nil
      expect(doc.piece_info.first['application']).to eq('SyntheticApp')
      expect { doc.name_tree('NoSuchTree') }.to raise_error(PdfOxide::Error)
    end
  end

  it 'round-trips the fixture values' do
    with_read_surface do |doc|
      expect(doc.effective_metadata['title']).to eq('Read surface')
      expect(doc.page_user_unit(0)).to eq(2.0)
      expect(doc.page_tab_order(0)).to eq('Structure')
    end
  end

  it 'takes conversion options and refuses an unknown one' do
    with_read_surface do |doc|
      off = { include_artifacts: false }
      expect(doc.to_plain_text(0)).to include('Running header')
      [doc.to_markdown(0, options: off), doc.to_html(0, options: off), doc.to_plain_text(0, options: off),
       doc.to_markdown(options: off), doc.to_html(options: off), doc.to_plain_text(options: off)].each do |out|
        expect(out).not_to include('Running header')
        expect(out).to include('Ledger')
      end
      expect { doc.to_html(0, options: { include_artefacts: false }) }.to raise_error(PdfOxide::Error)
    end
  end

  it 'gives spans and chars in content-stream order with their metrics' do
    with_read_surface do |doc|
      spans = doc.spans(0, reading_order: :content_stream)
      expect(spans.map { |s| s['text'] } & %w[tail Title Bo dy]).to eq(%w[tail Title Bo dy])
      sequences = spans.map { |s| s['sequence'] }
      expect(sequences).to eq(sequences.sort)
      chars = doc.extract_chars(0, reading_order: :content_stream).map { |c| c[:sequence] }
      expect(chars).to eq(chars.sort)
      expect { doc.extract_chars(0, reading_order: :column_aware) }.to raise_error(PdfOxide::ArgumentError)
      l = doc.extract_chars(0).find { |c| c[:character] == 'L'.ord }
      expect(l[:font_ascent]).to be_within(1e-4).of(0.8)
      expect(l[:font_descent]).to be_within(1e-4).of(-0.2)
      expect(l[:rendered_advance]).to be > 0
      expect(l[:matrix].length).to eq(6)
      expect(l[:color].length).to eq(3)
      expect(l[:color]).to all(be_between(0, 1))
      expect(l[:stroke_color].nil? || l[:stroke_color].length == 3).to be(true)
      expect(l[:render_mode]).to be_between(0, 7)
    end
  end

  it 'reads the characters without /ToUnicode when asked' do
    PdfOxide::PdfDocument.open(fixture('to_unicode_one_letter_off.pdf')) do |doc|
      read = ->(**options) { doc.extract_chars(0, **options).map { |c| [c[:character]].pack('U') }.join }
      expect(read.call).to eq('tbu')
      expect(read.call(use_to_unicode: false)).to eq('sat')
      expect { read.call(use_to_unicode: nil) }.to raise_error(PdfOxide::ArgumentError)
    end
  end
end
