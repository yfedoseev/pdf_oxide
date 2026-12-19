//! A page with a text layer and images that carry text: the text of each
//! image is recovered where that image is drawn, as lines of its own, and
//! real image text is not dropped because the same words occur in the body.
//!
//! The recovered text used to be joined into one synthetic 12 pt span
//! anchored at the largest image, so a second figure's text was filed under
//! the first; it was dropped when it was a substring of the native text; only
//! the largest image was read at all; and `extract_page` gave both its native
//! and its figure region the whole media box and appended the figure text
//! after the page rather than placing it.
#![cfg(feature = "ocr")]

mod common;

use common::scan::{line, scan_page, Placed, Scripted};
use pdf_oxide::extractors::auto::{AutoExtractor, ExtractSource, PageKind, RegionKind};
use pdf_oxide::PdfDocument;
use std::sync::Arc;

const NATIVE: &str = "BT /F1 12 Tf 72 740 Td (Quarterly summary of the regional results.) Tj ET\n\
     BT /F1 12 Tf 72 715 Td (As shown above, see Figure 3 for the details of the year.) Tj ET\n\
     BT /F1 12 Tf 72 470 Td (Body text between the two figures continues in this paragraph.) Tj ET\n";

/// Two 300 x 180 pt figures with text, one above the body text, one below.
fn page() -> PdfDocument {
    let bytes = scan_page(
        NATIVE,
        &[
            Placed::upright(1000, 600, 72.0, 520.0, 300.0, 180.0, 201),
            Placed::upright(1000, 600, 72.0, 150.0, 300.0, 180.0, 202),
        ],
    );
    PdfDocument::from_bytes(bytes).expect("open")
}

fn engine() -> Arc<Scripted> {
    Arc::new(Scripted::new(vec![
        (
            201,
            vec![
                line("Figure 3", 100.0, 100.0, 400.0, 180.0),
                line("Revenue by region", 100.0, 250.0, 700.0, 330.0),
            ],
        ),
        (202, vec![line("Total of all regions 42", 100.0, 100.0, 700.0, 180.0)]),
    ]))
}

fn extractor() -> AutoExtractor {
    AutoExtractor::new().with_ocr_engine(engine())
}

#[test]
fn test_the_page_is_a_hybrid_page() {
    // Guard: the fixture classifies as a text layer with image regions.
    let cls = page().classify_page(0).expect("classify");
    assert!(matches!(cls.kind, PageKind::ImageText | PageKind::Mixed), "{:?}", cls.kind);
}

#[test]
fn test_each_figures_text_is_placed_at_its_figure_as_lines() {
    let text = extractor().extract_text(&page(), 0).expect("text");
    let at = |needle: &str| {
        text.find(needle)
            .unwrap_or_else(|| panic!("{needle:?} in {text:?}"))
    };
    // First figure above the body paragraph, second below it.
    assert!(at("Revenue by region") < at("Body text between"), "{text:?}");
    assert!(at("Body text between") < at("Total of all regions 42"), "{text:?}");
    // The lines of one figure stay lines of their own, in order, not run
    // together into one.
    let (label, caption) = (at("Figure 3\n"), at("Revenue by region"));
    assert!(
        label < caption && text[label + 8..caption].chars().all(|c| c == '\n'),
        "{text:?}"
    );
}

#[test]
fn test_image_text_is_kept_when_the_body_mentions_the_same_words() {
    let text = extractor().extract_text(&page(), 0).expect("text");
    assert_eq!(text.matches("Figure 3").count(), 2, "body mention and figure label: {text:?}");
}

#[test]
fn test_the_native_text_is_kept_byte_for_byte() {
    let doc = page();
    let native = doc.extract_text(0).expect("native");
    let text = extractor().extract_text(&doc, 0).expect("text");
    for native_line in native.lines().filter(|l| !l.trim().is_empty()) {
        assert!(text.contains(native_line), "{native_line:?} missing from {text:?}");
    }
}

#[test]
fn test_the_rich_page_has_a_region_per_source_and_the_text_of_the_plain_path() {
    let doc = page();
    let ae = extractor();
    let pe = ae.extract_page(&doc, 0).expect("page");
    assert_eq!(pe.text, ae.extract_text(&doc, 0).expect("text"));

    let extent = |r: &pdf_oxide::extractors::auto::Region| {
        let xs = r.bbox.points.map(|p| p[0]);
        let ys = r.bbox.points.map(|p| p[1]);
        (
            xs.iter().cloned().fold(f32::MAX, f32::min),
            ys.iter().cloned().fold(f32::MAX, f32::min),
            xs.iter().cloned().fold(f32::MIN, f32::max),
            ys.iter().cloned().fold(f32::MIN, f32::max),
        )
    };
    let figures: Vec<_> = pe
        .regions
        .iter()
        .filter(|r| r.kind == RegionKind::Figure && r.source == ExtractSource::Ocr)
        .collect();
    assert_eq!(figures.len(), 2, "{:?}", pe.regions);
    let mut boxes: Vec<_> = figures.iter().map(|r| extent(r)).collect();
    boxes.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    assert_eq!(boxes[0], (72.0, 150.0, 372.0, 330.0));
    assert_eq!(boxes[1], (72.0, 520.0, 372.0, 700.0));
    assert!(figures.iter().any(|r| r.text.contains("Revenue by region")));
    assert!(figures
        .iter()
        .any(|r| r.text.contains("Total of all regions 42")));

    let native = pe
        .regions
        .iter()
        .find(|r| r.source == ExtractSource::NativeText)
        .expect("a native region");
    let (x0, y0, x1, y1) = extent(native);
    assert!((x1 - x0) < 612.0 && (y1 - y0) < 792.0, "not the media box: {:?}", native.bbox);
    assert!(native.text.contains("Quarterly summary"));
}
