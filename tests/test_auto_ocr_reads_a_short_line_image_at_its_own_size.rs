//! Automatic OCR reads a small image of one line of text as the image is,
//! without enlarging it first: a Tamil line reads its words, an English line
//! reads its words with nothing invented between them, and a Telugu line
//! reads as an engine with the default sizing reads it. Enlarging every
//! image until its shorter side reached 736 px turned the Tamil line into
//! nothing and split pieces of the English one into extra tokens.
//!
//! Model-gated: each check needs the detection model and the language's
//! recognition model and dictionary in the model cache directory
//! (`scripts/setup_ocr_models.sh <dir> ta te`). Requires the `ocr` feature.
#![cfg(feature = "ocr")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::extractors::auto::{AutoExtractOptions, AutoExtractor, ExtractSource};
use pdf_oxide::ocr::{OcrConfig, OcrEngine, OcrExtractOptions};

fn dir() -> std::path::PathBuf {
    AutoExtractor::model_cache_dir()
}

/// Auto-extract page 1 of `fixture` with OCR in `lang`: the text and where
/// it came from.
fn auto_text(lang: &str, rec: &str, dict: &str, fixture: &str) -> (String, ExtractSource) {
    for f in ["det.onnx", rec, dict] {
        assert!(
            dir().join(f).is_file(),
            "{f} not provisioned in {} — run scripts/setup_ocr_models.sh",
            dir().display()
        );
    }
    let doc = PdfDocument::open(fixture).unwrap_or_else(|e| panic!("open {fixture}: {e}"));
    let opts = AutoExtractOptions::builder().ocr_languages([lang]).build();
    let page = AutoExtractor::with(opts)
        .extract_page(&doc, 0)
        .unwrap_or_else(|e| panic!("[{lang}] extract_page: {e}"));
    (page.text.trim().to_string(), page.regions[0].source)
}

#[test]
#[cfg_attr(not(feature = "ocr-model-tests"), ignore)]
fn test_a_tamil_line_image_reads_its_words() {
    let (text, source) = auto_text(
        "tamil",
        "rec_ta.onnx",
        "ta_dict.txt",
        "tests/fixtures/ocr/auto_image_text_ta.pdf",
    );
    assert_eq!(source, ExtractSource::Ocr, "{text:?}");
    // The recogniser writes the vowel signs in the order they are drawn: the
    // sign drawn before its consonant comes first.
    assert_eq!(
        text,
        "\u{0BA4}\u{0BAE}\u{0BBF}\u{0BB4}\u{0BCD} \u{0BC7}\u{0B9A}\u{0BBE}\u{0BA4}\u{0BC8}\u{0BA9}"
    );
}

#[test]
#[cfg_attr(not(feature = "ocr-model-tests"), ignore)]
fn test_an_english_line_image_reads_its_words_and_nothing_else() {
    let (text, source) = auto_text(
        "english",
        "rec.onnx",
        "en_dict.txt",
        "tests/fixtures/ocr/auto_image_text_en.pdf",
    );
    assert_eq!(source, ExtractSource::Ocr, "{text:?}");
    assert_eq!(text, "OCR fidelity test hello world 2024");
}

#[test]
#[cfg_attr(not(feature = "ocr-model-tests"), ignore)]
fn test_a_telugu_line_image_reads_as_the_default_sizing_reads_it() {
    let fixture = "tests/fixtures/ocr/auto_image_text_te.pdf";
    let (text, source) = auto_text("telugu", "rec_te.onnx", "te_dict.txt", fixture);
    assert_eq!(source, ExtractSource::Ocr, "{text:?}");
    let engine = OcrEngine::new(
        dir().join("det.onnx"),
        dir().join("rec_te.onnx"),
        dir().join("te_dict.txt"),
        OcrConfig::default(),
    )
    .expect("engine");
    let doc = PdfDocument::open(fixture).expect("open");
    let default_text =
        pdf_oxide::ocr::ocr_page(&doc, 0, &engine, &OcrExtractOptions::default()).expect("ocr");
    assert_eq!(text, default_text.trim());
}
