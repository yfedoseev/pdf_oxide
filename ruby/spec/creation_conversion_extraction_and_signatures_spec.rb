# frozen_string_literal: true

require 'spec_helper'
require 'json'
require 'tmpdir'

# The C ABI families the Ruby binding used to leave unbound: the document and
# page builders, the Office converters, word/line/path extraction, the font
# and annotation lists, every page box, the crypto provider queries, and the
# certificate, signature, timestamp and DSS reads. Surface only: each call
# reaches the library and comes back in the binding's shape; the semantics
# are tested in Rust.
RSpec.describe 'creation, conversion, extraction and signatures' do
  include_context 'fixtures-present'

  def sample_bytes
    PdfOxide::Pdf.from_markdown("# Alpha\n\nBravo charlie bravo.\n", &:to_bytes)
  end

  def with_sample(&block)
    PdfOxide::PdfDocument.open(sample_bytes, &block)
  end

  describe PdfOxide::DocumentBuilder do
    it 'builds a document from pages, text, shapes, fields, tables and annotations' do
      bytes = PdfOxide::DocumentBuilder.create do |b|
        b.set_title('Built').set_author('Ruby').set_subject('Surface')
         .set_keywords('a, b').set_creator('spec').language('en-US')
        b.a4_page do |pg|
          pg.font('Helvetica', 12).at(72, 760).heading(1, 'Heading')
            .paragraph('First paragraph.').space(6).horizontal_rule
            .text('Go to the start').link_named('start')
            .inline('plain ').inline_bold('bold ').inline_italic('italic ')
            .inline_color(0.2, 0.4, 0.6, 'colour').newline
            .columns(2, 12, 'one two three four')
            .footnote('1', 'A note.')
            .rect(50, 50, 20, 20).filled_rect(80, 50, 20, 20, 1, 0, 0)
            .line(50, 40, 150, 40).stroke_rect(110, 50, 20, 20, 1, 0, 0, 1)
            .stroke_line(50, 30, 150, 30, 1, 0, 1, 0)
            .stroke_rect_dashed(140, 50, 20, 20, 1, 0, 0, 0, [3, 2], 0)
            .stroke_line_dashed(50, 20, 150, 20, 1, 0, 0, 0, [2, 2], 1)
            .text_in_rect(300, 700, 200, 40, 'Centred', align: :center)
            .text_field('name', 300, 600, 150, 20, default_value: 'x')
            .checkbox('agree', 300, 570, 15, 15, checked: true)
            .combo_box('pick', 300, 540, 100, 20, %w[a b], selected: 'a')
            .radio_group('size', [['s', 300, 510, 15, 15], ['m', 320, 510, 15, 15]], selected: 'm')
            .push_button('go', 300, 480, 60, 20, 'Go')
            .signature_field('sig', 300, 440, 120, 30)
            .table(widths: [100, 100], aligns: %i[left right], rows: [%w[h1 h2], %w[a b]], header: true)
            .barcode_qr('hello', 400, 300, 60).barcode_1d(:code128, 'ABC123', 400, 200, 120, 40)
            .sticky_note('note').sticky_note_at(500, 700, 'at').stamp('Approved')
            .freetext(400, 650, 100, 30, 'free').watermark('DRAFT')
            .highlight(1, 1, 0).underline(0, 0, 1).strikeout(1, 0, 0).squiggly(0, 1, 0)
            .link_url('https://example.com').link_page(0).link_javascript('app.alert(1)')
            .on_open('void 0').on_close('void 0')
            .field_keystroke('void 0').field_format('void 0')
            .field_validate('void 0').field_calculate('void 0')
        end
        b.named_destination('start', 0)
        b.letter_page { |pg| pg.watermark_confidential.watermark_draft.paragraph('Second.') }
        b.page(300, 300) do |pg|
          pg.streaming_table(headers: %w[k v], widths: [80, 80], aligns: %i[left left],
                             repeat_header: true) do |t|
            t.batch_size = 2
            t.push_row(%w[1 one])
            t.push_row(%w[2 two], rowspans: [1, 1])
            expect(t.pending_row_count).to be >= 0
            expect(t.batch_count).to be >= 0
            t.flush
          end
          pg.new_page_same_size.paragraph('Next page.')
        end
        b.build
      end
      expect(bytes[0, 5]).to eq('%PDF-')
      expect(bytes).to include('/Dests')
      PdfOxide::PdfDocument.open(bytes) do |doc|
        expect(doc.page_count).to be >= 4
        expect(doc.extract_text(0)).to include('First paragraph')
      end
    end

    it 'fails the build for a named link with no registered destination' do
      PdfOxide::DocumentBuilder.create do |b|
        b.a4_page { |pg| pg.at(72, 720).text('Dangling').link_named('nowhere') }
        expect { b.build }.to raise_error(PdfOxide::Error)
      end
    end

    it 'saves, saves encrypted and builds encrypted bytes' do
      Dir.mktmpdir do |dir|
        plain = File.join(dir, 'plain.pdf')
        locked = File.join(dir, 'locked.pdf')
        PdfOxide::DocumentBuilder.create do |b|
          b.tagged_pdf_ua1.language('en').role_map('Custom', 'P').on_open('void 0')
          b.a4_page { |pg| pg.paragraph('Saved.') }
          b.save(plain)
        end
        expect(File.binread(plain, 5)).to eq('%PDF-')
        PdfOxide::DocumentBuilder.create do |b|
          b.a4_page { |pg| pg.paragraph('Locked.') }
          b.save_encrypted(locked, 'user', 'owner')
        end
        expect(File.binread(locked)).to include('/Encrypt')
        bytes = PdfOxide::DocumentBuilder.create do |b|
          b.a4_page { |pg| pg.paragraph('Locked bytes.') }
          b.to_bytes_encrypted('user', 'owner')
        end
        expect(bytes).to include('/Encrypt')
      end
    end

    it 'registers an embedded font from a file and from bytes' do
      path = fixture('fonts/DejaVuSans.ttf')
      skip 'font fixture not present' unless File.exist?(path)
      bytes = PdfOxide::DocumentBuilder.create do |b|
        b.register_embedded_font('Body', PdfOxide::EmbeddedFont.from_file(path))
        b.register_embedded_font('Copy', PdfOxide::EmbeddedFont.from_bytes(File.binread(path), name: 'Copy'))
        b.a4_page { |pg| pg.font('Body', 12).paragraph('Embedded.') }
        b.build
      end
      expect(bytes).to include('/FontFile2')
      expect { PdfOxide::EmbeddedFont.from_bytes("\x00\x01".b) }.to raise_error(PdfOxide::Error)
    end

    it 'places images, with and without alternative text' do
      png = PdfOxide::PdfDocument.open(sample_bytes) { |d| d.render(0, dpi: 10) }
      bytes = PdfOxide::DocumentBuilder.create do |b|
        b.a4_page do |pg|
          pg.image(png, 50, 50, 20, 20).image(png, 80, 50, 20, 20, alt: 'A dot')
            .image_artifact(png, 110, 50, 20, 20)
        end
        b.build
      end
      expect(bytes).to include('/Image')
    end

    it 'refuses a table cell that is a collection, before the native call' do
      PdfOxide::DocumentBuilder.create do |b|
        pg = b.a4_page
        [[[[], 'a']], [[%w[x y], 'a']], [['a', { k: 1 }]]].each do |rows|
          expect { pg.table(widths: [50, 50], aligns: %i[left left], rows: rows) }
            .to raise_error(PdfOxide::ArgumentError)
        end
        expect { pg.table(widths: [50, 50], aligns: %i[left left], rows: ['ab']) }
          .to raise_error(PdfOxide::ArgumentError)
        expect { pg.combo_box('c', 0, 0, 10, 10, [['a'], 'b']) }.to raise_error(PdfOxide::ArgumentError)
        pg.close
      end
    end

    it 'is closed by its block and refuses calls afterwards' do
      kept = nil
      PdfOxide::DocumentBuilder.create { |b| kept = b }
      expect { kept.a4_page }.to raise_error(PdfOxide::InvalidStateError)
      kept.close
    end
  end

  describe PdfOxide::PdfDocument do
    it 'reads every page box' do
      with_sample do |doc|
        media = doc.page_box(0, :media)
        %i[crop art bleed trim].each { |box| expect(doc.page_box(0, box)).to eq(media) }
      end
    end

    it 'converts to Office formats' do
      with_sample do |doc|
        [doc.to_docx, doc.to_pptx, doc.to_xlsx].each do |bytes|
          expect(bytes.encoding).to eq(Encoding::BINARY)
          expect(bytes[0, 2]).to eq('PK')
        end
      end
    end

    it 'reads words, lines and paths' do
      with_sample do |doc|
        words = doc.words(0)
        expect(words.map { |w| w[:text] }).to include('Bravo')
        expect(words.first.keys).to include(:bbox, :font_name, :font_size, :bold)
        lines = doc.text_lines(0)
        expect(lines.first.keys).to include(:text, :bbox, :word_count)
        paths = doc.paths(0)
        expect(paths).to be_an(Array)
      end
      PdfOxide::PdfDocument.open(PdfOxide::DocumentBuilder.create do |b|
        b.a4_page { |pg| pg.stroke_rect(50, 50, 100, 100, 2, 0, 0, 0) }
        b.build
      end) do |doc|
        path = doc.paths(0).first
        expect(path.keys).to include(:bbox, :stroke_width, :stroke, :fill, :operation_count)
        expect(path[:stroke]).to be(true)
      end
    end

    it 'reads fonts and annotations as one list each, and searches' do
      with_sample do |doc|
        expect(doc.fonts(0).first).to include('name')
        expect(doc.annotations(0)).to eq([])
        hits = doc.search('bravo')
        expect(hits.length).to eq(2)
        expect(hits.first[:bbox].keys).to eq(%i[x y width height])
      end
    end

    it 'reads signatures and the DSS of a signed document' do
      cert = PdfOxide::Certificate.load(File.binread(fixture('test_signing.p12')), 'testpass')
      begin
        expect(cert.subject).to be_a(String)
        expect(cert.issuer).to be_a(String)
        expect(cert.serial).to be_a(String)
        expect(cert.validity).to all(be_a(Time))
        expect([true, false]).to include(cert.valid?)
        signed = cert.sign_bytes(sample_bytes, reason: 'Approval', location: 'Here')
      ensure
        cert.close
      end
      PdfOxide::PdfDocument.open(signed) do |doc|
        expect(doc.signature_count).to eq(1)
        doc.signatures.each do |sig|
          expect(sig.signing_reason).to eq('Approval')
          expect(sig.signing_location).to eq('Here')
          expect(sig.signer_name).to be_a(String).or be_nil
          expect(sig.signing_time).to be_a(Time).or be_nil
          expect(%i[valid invalid unknown]).to include(sig.verify)
          expect(%i[valid invalid unknown]).to include(sig.verify_detached(signed))
          # The core does not read a signature's timestamp yet: it refuses.
          expect { sig.timestamp? }.to raise_error(PdfOxide::UnsupportedFeatureError)
          expect(sig.certificate.subject).to be_a(String)
        end
        expect(doc.dss).to be_nil
      end
    end

    it 'loads a certificate from PEM' do
      pem = File.read(fixture('test_signing_cert.pem'))
      key = File.read(fixture('test_signing_key.pem'))
      cert = PdfOxide::Certificate.load_from_pem(pem, key)
      expect(cert.subject).to be_a(String)
      cert.close
      expect { PdfOxide::Certificate.load_from_pem('nope', 'nope') }.to raise_error(PdfOxide::Error)
    end

    it 'authenticates with a certificate' do
      with_sample do |doc|
        expect(doc.authenticate_with_certificate('cert'.b, 'key'.b)).to be(true)
      end
    end
  end

  describe PdfOxide::Timestamp do
    it 'refuses bytes that are not a timestamp token' do
      expect { PdfOxide::Timestamp.parse("\x30\x00".b) }.to raise_error(PdfOxide::Error)
    end
  end

  describe PdfOxide::TsaClient do
    it 'is created from its options and closed' do
      client = PdfOxide::TsaClient.new('https://tsa.example.invalid', timeout: 5)
      expect(client).not_to be_closed
      client.close
      expect(client).to be_closed
    end
  end

  describe PdfOxide::PdfPolicy do
    it 'reports the crypto provider, FIPS availability, inventory and CBOM' do
      expect(PdfOxide::PdfPolicy.active_provider).to be_a(String)
      expect([true, false]).to include(PdfOxide::PdfPolicy.fips_available?)
      expect(PdfOxide::PdfPolicy.crypto_inventory).to be_an(Array)
      expect(JSON.parse(PdfOxide::PdfPolicy.cbom)).to be_a(Hash)
      expect(PdfOxide::PdfPolicy).to respond_to(:use_fips!)
    end
  end
end
