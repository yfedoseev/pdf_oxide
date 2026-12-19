//! OCR inference on a real scanned page, checked against the page's own
//! text layer.
//!
//! A scanned book from Archive.org carries the archive's OCR text under each
//! page image, which gives a reference: running our engine on the image must
//! recover most of the words that layer holds.
//!
//! Two external inputs, two gates. The models are found where the engine
//! looks for them (`PDF_OXIDE_MODEL_DIR`, else the model cache) — provisioned
//! by `scripts/setup_ocr_models.sh` — under the `ocr-model-tests` feature; the
//! book is found by name under `PDF_OXIDE_CORPUS` under `corpus-tests`.
//! Without both the tests are reported as ignored; with both, a missing model
//! or book fails them — never a pass that checked nothing.

#![cfg(feature = "ocr")]

#[path = "common/corpus.rs"]
mod corpus;

use pdf_oxide::extractors::auto::AutoExtractor;
use pdf_oxide::ocr::{OcrConfig, OcrEngine};
use pdf_oxide::PdfDocument;
use std::collections::HashSet;

const BOOK: &str = "pride_prejudice.pdf";

fn engine() -> OcrEngine {
    let dir = AutoExtractor::model_cache_dir();
    let model = |name: &str| {
        let path = dir.join(name);
        assert!(
            path.is_file(),
            "OCR model {} missing — run scripts/setup_ocr_models.sh or set PDF_OXIDE_MODEL_DIR",
            path.display()
        );
        path
    };
    let config = OcrConfig::builder()
        .det_threshold(0.30)
        .box_threshold(0.45)
        .rec_threshold(0.45)
        .num_threads(4)
        .build();
    OcrEngine::new(model("det.onnx"), model("rec.onnx"), model("en_dict.txt"), config)
        .expect("load the OCR models")
}

/// The words of `text` worth comparing: alphabetic, four letters or more,
/// lowercased.
fn words(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphabetic())
        .filter(|w| w.chars().count() >= 4)
        .map(str::to_lowercase)
        .collect()
}

#[test]
#[cfg_attr(
    not(all(feature = "ocr-model-tests", feature = "corpus-tests")),
    ignore
)]
fn test_ocr_of_a_scanned_page_recovers_its_text_layer() {
    let doc = PdfDocument::open(corpus::document(BOOK)).expect("open the scanned book");
    let page = 10;
    let reference = words(&doc.extract_text(page).expect("text layer"));
    assert!(reference.len() > 50, "page {page} has a text layer to compare with");

    let images = doc.extract_images(page).expect("extract_images");
    let scan = images
        .iter()
        .max_by_key(|i| u64::from(i.width()) * u64::from(i.height()))
        .unwrap_or_else(|| panic!("page {page} is a scan"));
    let picture = scan.to_dynamic_image().expect("decode the scan");
    let recognised = words(&engine().ocr_image(&picture).expect("OCR the scan").text());

    let found = reference.intersection(&recognised).count();
    assert!(
        found * 2 >= reference.len(),
        "OCR recovered {found} of the text layer's {} words",
        reference.len()
    );
}
