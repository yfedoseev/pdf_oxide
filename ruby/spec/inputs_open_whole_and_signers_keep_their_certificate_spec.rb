# frozen_string_literal: true

require 'tmpdir'
require 'zlib'
require_relative 'spec_helper'

# PDF bytes that contain NUL bytes (every real PDF) open in the editor and the
# document, a queued redaction must be applied before a save, a PDF built from
# several images has a page per image, and a signer holds its certificate so it
# is not freed under a signature.
RSpec.describe 'inputs open whole, and signers keep their certificate' do
  def fixture(name) = File.expand_path("../../tests/fixtures/#{name}", __dir__)

  # A one-page PDF whose content stream holds a NUL byte, as binary PDFs do.
  def pdf_with_nul = one_page_pdf("BT /F1 12 Tf 72 720 Td (Kept) Tj ET\n% \x00 binary\n")

  # A one-page PDF with the given content stream.
  def one_page_pdf(content)
    stream = content.b
    objects = [
      '<< /Type /Catalog /Pages 2 0 R >>',
      '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
      '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R ' \
      '/Resources << /Font << /F1 5 0 R >> >> >>',
      "<< /Length #{stream.bytesize} >>\nstream\n".b + stream + "\nendstream".b,
      '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>'
    ]
    out = "%PDF-1.7\n".b
    offsets = objects.each_with_index.map do |body, i|
      at = out.bytesize
      out << "#{i + 1} 0 obj\n".b << body.b << "\nendobj\n".b
      at
    end
    xref = out.bytesize
    out << "xref\n0 #{objects.size + 1}\n0000000000 65535 f \n".b
    offsets.each { |o| out << format("%010d 00000 n \n", o).b }
    out << "trailer << /Size #{objects.size + 1} /Root 1 0 R >>\nstartxref\n#{xref}\n%%EOF\n".b
  end

  # A width x height RGB PNG of one colour.
  def png(width, height, rgb)
    chunk = lambda do |type, data|
      [data.bytesize].pack('N') + type + data + [Zlib.crc32(type + data)].pack('N')
    end
    rows = ("\x00".b + (rgb.pack('C3') * width)) * height
    "\x89PNG\r\n\x1a\n".b +
      chunk.call('IHDR'.b, [width, height, 8, 2, 0, 0, 0].pack('NNCCCCC')) +
      chunk.call('IDAT'.b, Zlib::Deflate.deflate(rows)) +
      chunk.call('IEND'.b, ''.b)
  end

  it 'opens PDF bytes with a NUL byte in the editor and saves them' do
    saved = PdfOxide::DocumentEditor.open(pdf_with_nul, &:to_bytes)
    expect(saved.byteslice(0, 5)).to eq('%PDF-')
  end

  it 'opens PDF bytes with a NUL byte as a document' do
    doc = PdfOxide::PdfDocument.new(pdf_with_nul)
    expect(doc.page_count).to eq(1)
  ensure
    doc&.close
  end

  it 'opens PDF bytes whose header follows leading bytes as a document' do
    doc = PdfOxide::PdfDocument.new("\r\n\x00\x00junk".b + pdf_with_nul)
    expect(doc.page_count).to eq(1)
  ensure
    doc&.close
  end

  it 'opens a file whose path contains a PDF header as a file' do
    Dir.mktmpdir do |dir|
      path = File.join(dir, '%PDF-1.7 scan.pdf')
      File.binwrite(path, one_page_pdf("BT /F1 12 Tf 72 720 Td (FromFile) Tj ET\n"))
      PdfOxide::DocumentEditor.open(path) { |editor| expect(editor.to_bytes.byteslice(0, 5)).to eq('%PDF-') }
      doc = PdfOxide::PdfDocument.new(path)
      expect(doc.page_count).to eq(1)
      doc.close
    end
  end

  it 'reports binary input that is neither a file nor a PDF by its size, not its bytes' do
    expect { PdfOxide::PdfDocument.new("\xFF\xFEnot a pdf".b) }
      .to raise_error(PdfOxide::Error) { |e| expect(e.message).to match(/\(\d+ bytes\)/).and(satisfy { |m| !m.include?('not a pdf') }) }
  end

  # Without a NUL byte the old editor opened these bytes too, so the save is
  # what is tested.
  let(:plain_pdf) { one_page_pdf("BT /F1 12 Tf 72 720 Td (Secret) Tj ET\n") }

  it 'refuses to save a queued redaction that was not applied' do
    PdfOxide::DocumentEditor.open(plain_pdf) do |editor|
      editor.add_redaction(page: 0, rect: [0, 0, 612, 792])
      expect { editor.to_bytes }.to raise_error(PdfOxide::StateError)
      Dir.mktmpdir { |dir| expect { editor.save_to(File.join(dir, 'out.pdf')) }.to raise_error(PdfOxide::StateError) }
      editor.apply_redactions!
      expect(editor.to_bytes.byteslice(0, 5)).to eq('%PDF-')
    end
  end

  it 'does not count a metadata scrub as applying a queued redaction' do
    PdfOxide::DocumentEditor.open(plain_pdf) do |editor|
      editor.add_redaction(page: 0, rect: [0, 0, 612, 792])
      editor.scrub_metadata
      expect { editor.to_bytes }.to raise_error(PdfOxide::StateError)
    end
  end

  it 'builds a page for every image' do
    images = [png(4, 3, [255, 0, 0]), png(3, 4, [0, 0, 255])]
    bytes = PdfOxide::Pdf.from_images(images, &:to_bytes)
    doc = PdfOxide::PdfDocument.new(bytes)
    expect(doc.page_count).to eq(2)
  ensure
    doc&.close
  end

  it 'refuses a set of images with one it cannot read, instead of keeping the readable ones' do
    expect { PdfOxide::Pdf.from_images([png(2, 2, [0, 0, 0]), 'not an image'.b]) }.to raise_error(PdfOxide::Error)
  end

  let(:p12) { File.binread(fixture('test_signing.p12')) }
  let(:field_pdf) { File.binread(fixture('empty_signature_field.pdf')) }

  it 'signs with a Certificate only the signer still holds, after a collection' do
    signer = PdfOxide::PdfSigner.new(PdfOxide::Certificate.load(p12, 'testpass'))
    GC.start(full_mark: true, immediate_sweep: true)
    signed = signer.sign_into_field(field_pdf, field_name: 'Approval', reason: 'Approved')
    expect(signed.byteslice(0, 5)).to eq('%PDF-')
  end

  it 'refuses an object that is not a Certificate as the signing certificate' do
    PdfOxide::DocumentEditor.open(plain_pdf) do |editor|
      expect { PdfOxide::PdfSigner.new(editor) }.to raise_error(PdfOxide::ArgumentError, /Certificate/)
    end
  end

  it 'refuses bytes or a number as the signing certificate' do
    expect { PdfOxide::PdfSigner.new(p12) }.to raise_error(PdfOxide::ArgumentError, /Certificate/)
    expect { PdfOxide::PdfSigner.new(12_345) }.to raise_error(PdfOxide::ArgumentError, /Certificate/)
  end

  it 'names the caller in the raw-pointer deprecation warning' do
    PdfOxide::PdfSigner.instance_variable_set(:@warned_raw_handle, false)
    line = __LINE__ + 1
    expect { PdfOxide::PdfSigner.new(::FFI::Pointer.new(0xdead_beef)) }.to output(/#{File.basename(__FILE__)}:#{line}:/).to_stderr
  end

  it 'reports a missing UTF-16 path as not found' do
    expect { PdfOxide::PdfDocument.new("\u3042\u3044".encode('UTF-16LE')) }.to raise_error(PdfOxide::FileNotFoundError)
  end

  it 'refuses to sign with a Certificate closed since the signer took it' do
    cert = PdfOxide::Certificate.load(p12, 'testpass')
    signer = PdfOxide::PdfSigner.new(cert)
    pdf = field_pdf
    cert.close
    expect { signer.sign_into_field(pdf, field_name: 'Approval') }.to raise_error(PdfOxide::InvalidStateError)
  end
end
