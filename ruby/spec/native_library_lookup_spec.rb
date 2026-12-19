# frozen_string_literal: true

require 'tmpdir'
require 'fileutils'
require_relative '../lib/pdf_oxide/ffi/library'

# The loader looks for the native library where every binding looks:
# PDF_OXIDE_LIB_PATH (the file), then PDF_OXIDE_LIB_DIR (a directory holding
# it), then the gem and the system. Only the lookup runs; nothing is loaded.
RSpec.describe 'native library lookup' do
  let(:library) { PdfOxide::FFI::Library }
  let(:vars) { %w[PDF_OXIDE_LIB_PATH PDF_OXIDE_LIB_DIR PDF_OXIDE_CDYLIB_PATH] }

  around do |example|
    saved = vars.to_h { |v| [v, ENV.fetch(v, nil)] }
    vars.each { |v| ENV.delete(v) }
    Dir.mktmpdir do |dir|
      @dir = dir
      example.run
    end
  ensure
    saved.each { |k, v| v.nil? ? ENV.delete(k) : ENV[k] = v }
  end

  def touch(name)
    path = File.join(@dir, name)
    FileUtils.touch(path)
    path
  end

  it 'loads the file PDF_OXIDE_LIB_PATH names' do
    lib = touch('custom-name.so')
    ENV['PDF_OXIDE_LIB_PATH'] = lib
    expect(library.find_library_path).to eq(lib)
  end

  it 'fails naming PDF_OXIDE_LIB_PATH when it names a file that does not exist' do
    ENV['PDF_OXIDE_LIB_PATH'] = File.join(@dir, 'absent.so')
    expect { library.find_library_path }.to raise_error(LoadError, /PDF_OXIDE_LIB_PATH/)
  end

  it 'looks in the directory PDF_OXIDE_LIB_DIR names' do
    lib = touch(library.find_library.first)
    ENV['PDF_OXIDE_LIB_DIR'] = @dir
    expect(library.find_library_path).to eq(lib)
  end

  it 'prefers PDF_OXIDE_LIB_PATH to PDF_OXIDE_LIB_DIR' do
    touch(library.find_library.first)
    lib = touch('chosen.so')
    ENV['PDF_OXIDE_LIB_DIR'] = @dir
    ENV['PDF_OXIDE_LIB_PATH'] = lib
    expect(library.find_library_path).to eq(lib)
  end
  it 'refuses a library of another version, naming both versions and the path' do
    msg = library.version_mismatch('0.3.70', '/opt/dev/libpdf_oxide.so')
    expect(msg).to include('0.3.70', PdfOxide::VERSION, '/opt/dev/libpdf_oxide.so')
    expect(library.version_mismatch(PdfOxide::VERSION, '/x.so')).to be_nil
  end

  it 'still reads the former PDF_OXIDE_CDYLIB_PATH, with a deprecation warning' do
    lib = touch('old-name.so')
    ENV['PDF_OXIDE_CDYLIB_PATH'] = lib
    expect { expect(library.find_library_path).to eq(lib) }.to output(/PDF_OXIDE_CDYLIB_PATH.*deprecated/).to_stderr
  end

  it 'prefers PDF_OXIDE_LIB_PATH to a different PDF_OXIDE_CDYLIB_PATH and names both' do
    new_lib = touch('new.so')
    ENV['PDF_OXIDE_CDYLIB_PATH'] = touch('old.so')
    ENV['PDF_OXIDE_LIB_PATH'] = new_lib
    expect { expect(library.find_library_path).to eq(new_lib) }
      .to output(/PDF_OXIDE_CDYLIB_PATH.*PDF_OXIDE_LIB_PATH/).to_stderr
  end

  it 'searches the gem and a source checkout before the system' do
    order = library.search_order(library.find_library.first)
    gem_at = order.index { |p| p.include?('ext/pdf_oxide') }
    checkout_at = order.index { |p| p.include?('target/release') }
    expect(gem_at).to be < checkout_at
    expect(order.last).to eq(:system)
  end
end
