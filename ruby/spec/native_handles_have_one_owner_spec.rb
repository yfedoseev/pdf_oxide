# frozen_string_literal: true

require 'spec_helper'

# A native handle has one owner. A copy of the object holding it would hold
# the same handle, and Ruby copies the finalizer with it: collecting the copy
# would free the handle the original still reads.
RSpec.describe 'Native handles have one owner' do
  owners = [PdfOxide::PdfDocument, PdfOxide::Pdf, PdfOxide::DocumentEditor, PdfOxide::DocumentBuilder,
            PdfOxide::PageBuilder, PdfOxide::EmbeddedFont, PdfOxide::Certificate, PdfOxide::Signature,
            PdfOxide::Timestamp, PdfOxide::TsaClient]

  owners.each do |klass|
    it "#{klass} is not copied by dup or clone" do
      object = klass.allocate
      expect { object.dup }.to raise_error(NoMethodError)
      expect { object.clone }.to raise_error(NoMethodError)
    end
  end

  it 'a document still reads after a refused copy and a collection' do
    pdf = PdfOxide::Pdf.from_text('only one owner')
    doc = PdfOxide::PdfDocument.open(pdf.to_bytes)
    begin
      expect { doc.dup }.to raise_error(NoMethodError)
      GC.start
      expect(doc.extract_text(0)).to include('only one owner')
    ensure
      doc.close
      pdf.close
    end
  end
end
