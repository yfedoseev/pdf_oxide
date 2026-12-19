# frozen_string_literal: true

require 'spec_helper'

# A failed or unreachable native call raises; it is never answered with a
# false verdict, an empty violation list or a made-up classification.
RSpec.describe 'failures are raised, not answered' do
  let(:pdf_bytes) do
    PdfOxide::Pdf.from_markdown("# Heading\n\nBody text for the checks.\n", &:to_bytes)
  end

  it 'test_validate_pdf_a_reports_the_violations_of_a_non_conforming_document' do
    PdfOxide::PdfDocument.open(pdf_bytes) do |doc|
      result = PdfOxide::PdfValidator.validate_pdf_a(doc)
      expect(result[:compliant]).to be(false)
      expect(result[:violations]).not_to be_empty
      expect(result[:violations]).to all(be_a(String))
    end
  end

  it 'test_validate_pdf_ua_reports_the_violations_of_an_untagged_document' do
    PdfOxide::PdfDocument.open(pdf_bytes) do |doc|
      result = PdfOxide::PdfValidator.validate_pdf_ua(doc)
      expect(result[:compliant]).to be(false)
      expect(result[:violations]).not_to be_empty
    end
  end

  it 'test_a_missing_validator_raises_unsupported_instead_of_answering_false' do
    PdfOxide::PdfDocument.open(pdf_bytes) do |doc|
      allow(PdfOxide::FFI::Bindings).to receive(:pdf_validate_pdf_a_level)
        .and_raise(::FFI::NotFoundError.new('pdf_validate_pdf_a_level', ['libpdf_oxide']))
      expect { PdfOxide::PdfValidator.pdf_a?(doc) }
        .to raise_error(PdfOxide::UnsupportedFeatureError)
    end
  end

  it 'test_a_classifier_failure_reaches_the_caller_of_extract_text' do
    PdfOxide::PdfDocument.open(pdf_bytes) do |doc|
      extractor = PdfOxide::AutoExtractor.new(doc)
      allow(extractor).to receive(:classify_page).and_raise(PdfOxide::InternalError, 'classify failed')
      expect { extractor.extract_text(0) }.to raise_error(PdfOxide::InternalError, /classify failed/)
    end
  end

  it 'test_unreadable_classifier_json_raises_instead_of_classifying_as_mixed' do
    PdfOxide::PdfDocument.open(pdf_bytes) do |doc|
      extractor = PdfOxide::AutoExtractor.new(doc)
      allow(extractor).to receive(:call_text).and_return('not json')
      expect { extractor.classify_page(0) }.to raise_error(PdfOxide::InternalError)
    end
  end
end

RSpec.describe 'classification tokens and missing symbols' do
  let(:pdf_bytes) do
    PdfOxide::Pdf.from_markdown("# Heading\n\nBody text.\n", &:to_bytes)
  end

  def classification(extractor, json)
    extractor.send(:build_classification, json)
  end

  it 'test_every_reason_the_core_emits_is_accepted' do
    PdfOxide::PdfDocument.open(pdf_bytes) do |doc|
      extractor = PdfOxide::AutoExtractor.new(doc)
      cls = classification(extractor, { 'reason' => 'ocr_low_confidence', 'kind' => 'scanned', 'confidence' => 0.4 })
      expect(cls[:reason]).to eq(:ocr_low_confidence)
    end
  end

  it 'test_a_reason_from_a_later_core_is_kept_as_its_token_not_defaulted' do
    PdfOxide::PdfDocument.open(pdf_bytes) do |doc|
      extractor = PdfOxide::AutoExtractor.new(doc)
      cls = classification(extractor, { 'reason' => 'a_later_reason', 'kind' => 'a_later_kind', 'confidence' => 0.5 })
      expect(cls[:reason]).to eq(:a_later_reason)
      expect(cls[:kind]).to eq(:a_later_kind)
    end
  end

  it 'test_a_missing_version_symbol_raises_unsupported_instead_of_unknown' do
    PdfOxide::PdfDocument.open(pdf_bytes) do |doc|
      allow(PdfOxide::FFI::Bindings).to receive(:pdf_document_get_version)
        .and_raise(::FFI::NotFoundError.new('pdf_document_get_version', ['libpdf_oxide']))
      expect { doc.pdf_version }.to raise_error(PdfOxide::UnsupportedFeatureError)
    end
  end

  it 'test_an_unreadable_split_plan_raises_an_internal_error' do
    allow(PdfOxide::StringMarshaller).to receive(:from_c_string).and_return('not json')
    expect { PdfOxide::Pdf.plan_split_by_bookmarks_count(pdf_bytes, 1) }
      .to raise_error(PdfOxide::InternalError, /plan_split_by_bookmarks/)
  end
end
