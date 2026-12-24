# frozen_string_literal: true

require 'spec_helper'
require 'tmpdir'

# The library reads a string up to its first NUL. One with a NUL inside is
# refused, never cut there: a password would be cut short and a path would
# name another file than the one the caller checked.
RSpec.describe 'Strings with a NUL are refused' do
  # Kernel's for a `:string` argument (raised by the ffi gem), this library's
  # for the strings it copies itself.
  def expect_refused
    yield
  rescue ArgumentError, PdfOxide::ArgumentError => e
    expect(e.message).to match(/null byte|NUL/)
  else
    raise 'the string was not refused'
  end

  def builder
    PdfOxide::DocumentBuilder.create.tap { |b| b.letter_page { |page| page.at(72, 700).text('private text') } }
  end

  it 'an encryption password' do
    expect_refused { builder.to_bytes_encrypted("\0secret", 'owner') }
    expect_refused { builder.to_bytes_encrypted('user', "ow\0ner") }
  end

  it 'a path, and nothing is written' do
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'report.pdf')
      expect_refused { builder.save("#{path}\0.txt") }
      expect(File.exist?(path)).to be(false)
    end
  end

  it 'a string of an array, and one copied for a signing option' do
    expect_refused { PdfOxide::NativeCall.string_array(['a', "b\0c"]) }
    expect_refused { PdfOxide::StringMarshaller.to_c_string("http://tsa.example\0.com") }
  end

  it 'a layer name' do
    doc = PdfOxide::PdfDocument.open(builder.build)
    begin
      expect_refused { doc.render_with_layers(0, excluded_layers: ["Water\0mark"]) }
    ensure
      doc.close
    end
  end

  it 'but not bytes, which have a length' do
    doc = PdfOxide::PdfDocument.open("#{builder.build}\n%\0\n".b)
    begin
      expect(doc.extract_text(0)).to include('private text')
    ensure
      doc.close
    end
  end
end
