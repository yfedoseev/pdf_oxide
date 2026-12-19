# frozen_string_literal: true

require 'spec_helper'

# Binding surface only: these wrappers called C symbols the library never
# exported, so they raised NoMethodError or answered a fixed default.
# What the C ABI does with the call is tested in Rust.
RSpec.describe 'wrappers reach the C ABI' do
  include_context 'fixtures-present'

  it 'DocumentEditor#set_form_field calls the library (a missing field is its error)' do
    PdfOxide::DocumentEditor.open(fixture('simple.pdf')) do |ed|
      expect { ed.set_form_field('no-such-field', 'x') }.to raise_error(PdfOxide::InternalError)
      expect { ed.set_form_field('no-such-field', true) }.to raise_error(PdfOxide::InternalError)
    end
  end

  it 'DocumentEditor#import_fdf and #import_xfdf take form data and refuse other bytes' do
    PdfOxide::DocumentEditor.open(fixture('simple.pdf')) do |ed|
      fdf = "%FDF-1.2\n1 0 obj\n<< /FDF << /Fields [ << /T (unknown) /V (x) >> ] >> >>\nendobj\n"
      xfdf = '<xfdf xmlns="http://ns.adobe.com/xfdf/"><fields><field name="unknown"><value>x</value></field></fields></xfdf>'
      expect(ed.import_fdf(fdf)).to equal(ed)
      expect(ed.import_xfdf(xfdf)).to equal(ed)
      expect { ed.import_fdf('not an fdf') }.to raise_error(PdfOxide::ParseError)
      expect { ed.import_xfdf('not xml') }.to raise_error(PdfOxide::ParseError)
      expect { ed.import_fdf('') }.to raise_error(PdfOxide::ArgumentError)
    end
  end

  it 'PdfPolicy.current reads the process policy' do
    expect(PdfOxide::PdfPolicy::MODES.keys).to include(PdfOxide::PdfPolicy.current)
  end
end
