# frozen_string_literal: true

require 'spec_helper'

# A document prepared for signing is signed into its own empty signature
# field by name; a field the document does not have raises.
RSpec.describe 'signing into an existing signature field' do
  include_context 'fixtures-present'

  let(:pdf) { File.binread(fixture('empty_signature_field.pdf')) }

  around do |example|
    p12 = File.binread(fixture('test_signing.p12'))
    buf = ::FFI::MemoryPointer.new(:uint8, p12.bytesize)
    buf.write_bytes(p12)
    err = ::FFI::MemoryPointer.new(:int32)
    @cert = PdfOxide::Bindings.pdf_certificate_load_from_bytes(buf, p12.bytesize, 'testpass', err)
    raise "certificate load failed (#{err.read_int32})" if @cert.null?

    example.run
  ensure
    PdfOxide::Bindings.pdf_certificate_free(@cert) if @cert && !@cert.null?
  end

  it 'signs into the named field and round-trips' do
    signed = PdfOxide::PdfSigner.new(@cert).sign_into_field(pdf, field_name: 'Approval', reason: 'Approved')
    expect(signed.encoding).to eq(Encoding::BINARY)
    expect(signed.byteslice(0, pdf.bytesize)).to eq(pdf)
    expect(signed).to include('/ByteRange')
    PdfOxide::PdfDocument.open(signed) { |doc| expect(doc.page_count).to eq(1) }
  end

  it 'raises for a field the document does not have' do
    expect do
      PdfOxide::PdfSigner.new(@cert).sign_into_field(pdf, field_name: 'Missing')
    end.to raise_error(PdfOxide::SignatureError) { |e| expect(e.code).not_to eq(0) }
  end
end
