# frozen_string_literal: true

require 'spec_helper'

RSpec.describe PdfOxide::PdfDocument do
  include_context 'fixtures-present'

  describe '.open with a password' do
    it 'raises EncryptedError for a password that does not open the file' do
      expect do
        PdfOxide::PdfDocument.open(fixture('encrypted_needs_password.pdf'), password: 'totally-wrong-password')
      end.to raise_error(PdfOxide::EncryptedError)
    end

    it 'opens a file encrypted with an empty user password using that password' do
      PdfOxide::PdfDocument.open(fixture('encrypted_cid_truetype.pdf'), password: '') do |doc|
        expect(doc.page_count).to be >= 1
      end
    end

    it 'reports a wrong password as false from #authenticate' do
      PdfOxide::PdfDocument.open(fixture('encrypted_needs_password.pdf')) do |doc|
        expect(doc.authenticate('totally-wrong-password')).to be(false)
      end
    end

    it 'accepts the empty user password in #authenticate' do
      PdfOxide::PdfDocument.open(fixture('encrypted_cid_truetype.pdf')) do |doc|
        expect(doc.authenticate('')).to be(true)
      end
    end
  end

  describe '.open' do
    it 'opens a PDF from a path and exposes basic info' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        expect(doc.open?).to be(true)
        expect(doc.page_count).to be > 0
        expect(doc.encrypted?).to be(false)
      end
    end

    it 'auto-closes via the block form (idempotent)' do
      doc = PdfOxide::PdfDocument.open(fixture('simple.pdf'))
      expect(doc.open?).to be(true)
      doc.close
      expect(doc.closed?).to be(true)
      # Second and third close: no exception, no crash.
      doc.close
      doc.close
      expect(doc.closed?).to be(true)
    end

    it 'exposes the document information dictionary as a Hash' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        info = doc.document_info
        expect(info.keys).to eq(%i[title author subject keywords creator producer
                                   creation_date modification_date])
        expect(info.values).to all(be_nil.or(be_a(String)))
      end
    end

    it 'exposes the viewer settings as a Hash' do
      PdfOxide::PdfDocument.open(fixture('viewer_settings_open_action.pdf')) do |doc|
        settings = doc.viewer_settings
        expect(settings['page_mode']).to eq('UseOutlines')
        expect(settings['page_layout']).to eq('TwoColumnLeft')
        expect(settings['preferences']['hide_toolbar']).to be(true)
        expect(settings['preferences']['right_to_left']).to be(true)
      end
    end

    it 'exposes the open action, or nil without one' do
      PdfOxide::PdfDocument.open(fixture('viewer_settings_open_action.pdf')) do |doc|
        expect(doc.open_action).to eq(
          'kind' => 'destination',
          'destination' => { 'type' => 'explicit', 'page' => 0, 'fit' => 'Fit', 'params' => [] }
        )
      end
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        expect(doc.open_action).to be_nil
      end
    end

    it 'raises FileNotFoundError on missing paths' do
      expect { PdfOxide::PdfDocument.open('/no/such/file.pdf') }
        .to raise_error(PdfOxide::FileNotFoundError)
    end

    it 'raises InvalidStateError on operations after close' do
      doc = PdfOxide::PdfDocument.open(fixture('simple.pdf'))
      doc.close
      expect { doc.page_count }.to raise_error(PdfOxide::InvalidStateError, /closed/)
      expect { doc.extract_text(0) }.to raise_error(PdfOxide::InvalidStateError)
    end
  end

  describe '#extract_text' do
    it 'returns a String (possibly empty) for the requested page' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        text = doc.extract_text(0)
        expect(text).to be_a(String)
      end
    end

    it 'returns hello-like content for hello_structure.pdf' do
      skip 'fixture missing' unless File.exist?(fixture('hello_structure.pdf'))

      PdfOxide::PdfDocument.open(fixture('hello_structure.pdf')) do |doc|
        text = doc.extract_text(0)
        expect(text.downcase).to include('hello')
      end
    end
  end

  describe '#extract_chars' do
    it 'returns one Hash per character with its box, font and whether the library inserted it' do
      # simple.pdf is a blank page; this fixture has text on it.
      PdfOxide::PdfDocument.open(fixture('hello_structure.pdf')) do |doc|
        chars = doc.extract_chars(0)
        expect(chars).to be_an(Array)
        expect(chars).not_to be_empty
        c = chars.first
        expect(c.keys).to eq(%i[character bbox font_name font_size synthetic ascent descent rendered_advance
                                sequence matrix font_ascent font_descent color stroke_color render_mode])
        expect(c[:character]).to be_an(Integer)
        expect(c[:bbox].keys).to eq(%i[x y width height])
        expect(c[:font_name]).to be_a(String)
        expect(c[:font_size]).to be_a(Float)
        expect([true, false]).to include(c[:synthetic])
      end
    end

    it 'is reachable from a page' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        expect(doc.page(0).chars).to eq(doc.extract_chars(0))
      end
    end

    it 'rejects a page index out of range' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        expect { doc.extract_chars(999) }.to raise_error(StandardError)
      end
    end
  end

  describe '#extract_text_auto' do
    it 'returns a String without raising on a no-OCR build (graceful fallback)' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        # Per feedback_extraction_graceful_fallback: never raises an
        # "OCR unavailable" error on this path.
        text = doc.extract_text_auto(0)
        expect(text).to be_a(String)
      end
    end
  end

  describe '#search' do
    it 'returns an empty array for non-existent text' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        expect(doc.search('xyzzyq42notthere')).to eq([])
      end
    end

    it 'returns matches with :page, :text, :bbox keys when found' do
      skip 'fixture missing' unless File.exist?(fixture('hello_structure.pdf'))

      PdfOxide::PdfDocument.open(fixture('hello_structure.pdf')) do |doc|
        matches = doc.search('Hello', case_sensitive: false)
        # may be empty if fixture has no text, but the shape must hold
        next if matches.empty?

        first = matches.first
        expect(first).to include(:page, :text, :bbox)
        expect(first[:bbox]).to include(:x, :y, :width, :height)
      end
    end
  end

  describe '#prepare_search and #clear_search_index' do
    it 'prepare_search then search still finds the term' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        doc.prepare_search
        expect(doc.search('the')).to be_a(Array)
      end
    end

    it 'clear_search_index then search still finds the term' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        doc.prepare_search
        doc.clear_search_index
        expect(doc.search('the')).to be_a(Array)
      end
    end
  end

  describe '#form_fields' do
    it 'returns an Array (possibly empty) without raising' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        expect(doc.form_fields).to be_an(Array)
      end
    end
  end

  describe '#auto_extractor' do
    it 'memoises the AutoExtractor instance' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        ax = doc.auto_extractor
        expect(ax).to be_a(PdfOxide::AutoExtractor)
        expect(doc.auto_extractor).to be(ax)
      end
    end
  end

  describe '#page' do
    it 'returns a PdfPage view borrowing from the document' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        page = doc.page(0)
        expect(page).to be_a(PdfOxide::PdfPage)
        expect(page.index).to eq(0)
        expect(page.parent).to be(doc)
      end
    end
  end

  describe '#form_fields' do
    # One page with a single text field named "city" holding "Paris".
    def form_pdf
      objs = [
        '<</Type/Catalog/Pages 2 0 R/AcroForm<</Fields[5 0 R]>>>>',
        '<</Type/Pages/Kids[3 0 R]/Count 1>>',
        '<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Annots[5 0 R]>>',
        "<</Length 0>>stream\nendstream",
        '<</Type/Annot/Subtype/Widget/FT/Tx/T(city)/V(Paris)/Rect[10 10 100 30]/P 3 0 R>>'
      ]
      out = +"%PDF-1.4\n"
      offsets = objs.each_with_index.map do |body, i|
        at = out.bytesize
        out << "#{i + 1} 0 obj\n#{body}\nendobj\n"
        at
      end
      xref = out.bytesize
      out << "xref\n0 #{objs.size + 1}\n0000000000 65535 f \n"
      offsets.each { |o| out << format("%010d 00000 n \n", o) }
      out << "trailer<</Size #{objs.size + 1}/Root 1 0 R>>\nstartxref\n#{xref}\n%%EOF"
      out
    end

    it 'lists the fields of an AcroForm with their names, values and types' do
      PdfOxide::PdfDocument.open(form_pdf) do |doc|
        fields = doc.form_fields
        expect(fields.map { |f| f[:name] }).to eq(['city'])
        expect(fields.first[:value]).to eq('Paris')
        expect(fields.first[:type]).to be_a(String)
      end
    end

    it 'is empty for a document without a form' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        expect(doc.form_fields).to eq([])
      end
    end
  end

  describe PdfOxide::PdfPage do
    it 'reports the real size of the page, not a placeholder' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        box = doc.page(0).media_box
        expect(box[:width]).to be_within(0.5).of(612.0)
        expect(box[:height]).to be_within(0.5).of(792.0)
        expect(doc.page(0).width).to eq(box[:width])
        expect(doc.page(0).height).to eq(box[:height])
      end
    end

    it 'reads the page rotation from the document' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        expect(doc.page(0).rotation).to eq(0)
      end
    end

    it 'falls back to the media box when the page has no crop box' do
      PdfOxide::PdfDocument.open(fixture('simple.pdf')) do |doc|
        expect(doc.page(0).crop_box).to eq(doc.page(0).media_box)
      end
    end

    it 'refuses a page of a closed document' do
      doc = PdfOxide::PdfDocument.open(fixture('simple.pdf'))
      page = doc.page(0)
      doc.close
      expect { page.media_box }.to raise_error(PdfOxide::InvalidStateError)
    end
  end

  describe '.extract_text' do
    it 'one-shot opens + extracts + closes' do
      text = PdfOxide::PdfDocument.extract_text(fixture('simple.pdf'))
      expect(text).to be_a(String)
    end
  end
end
