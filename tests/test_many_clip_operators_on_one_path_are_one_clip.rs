//! What a clip costs is that of its path, however often the operator is written.

#![cfg(all(feature = "rendering", feature = "test-support"))]

mod common;

use pdf_oxide::rendering::{render_page, render_separations, RenderOptions};
use pdf_oxide::work::{count, Work};
use pdf_oxide::PdfDocument;

/// §8.5.4: `W` marks the path for the painting operator that ends it. Written again and
/// again, it is one clip of one path; the last of them has the rule.
#[test]
fn test_many_clip_operators_on_one_path_copy_it_once() {
    let page = |clips: &str| {
        let content = format!("0 0 90 90 re 20 20 50 50 re {clips} n 1 0 0 rg 0 0 99 99 re f");
        let pdf = common::sized_page(&content, (100.0, 100.0), "", "", &[]);
        PdfDocument::from_bytes(pdf).unwrap()
    };
    let drawn = |clips: &str| {
        let doc = page(clips);
        let before = count(Work::ClipPathCopies);
        let options = RenderOptions::with_dpi(72).as_raw();
        let picture = render_page(&doc, 0, &options).unwrap().data;
        let plates = render_separations(&doc, 0, 72).unwrap();
        let plates: Vec<_> = plates.into_iter().map(|plate| plate.data).collect();
        let copies = count(Work::ClipPathCopies) - before;
        (picture, plates, copies)
    };
    let (whole, whole_plates, copies) = drawn("W");
    assert_eq!(copies, 2, "one for the page and one for its plates");
    let (ring, ring_plates, _) = drawn("W*");
    assert!(whole != ring && whole_plates != ring_plates);
    assert!(drawn(&"W ".repeat(500)) == (whole, whole_plates, 2));
    assert!(drawn(&format!("{} W*", "W ".repeat(500))) == (ring, ring_plates, 2));
}

/// The clip has the whole path, also what comes after `W`, and the text that is shown is read.
#[test]
fn test_a_path_goes_on_after_its_clip_operator() {
    let text = "n 1 0 0 rg BT /F1 12 Tf 20 50 Td (Shown) Tj ET";
    let read = |path: &str| {
        let pdf = common::sized_page(&format!("{path} {text}"), (100.0, 100.0), "", "", &[]);
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        let options = RenderOptions::with_dpi(72).as_raw();
        let picture = render_page(&doc, 0, &options).unwrap().data;
        let plates = render_separations(&doc, 0, 72).unwrap();
        let plates: Vec<_> = plates.into_iter().map(|plate| plate.data).collect();
        (picture, plates, doc.extract_visible_spans(0).unwrap().len())
    };
    let whole = read("0 0 99 99 re W");
    assert_eq!(whole.2, 1);
    assert!(read("10 10 5 5 re W 0 0 99 99 re") == whole);
    assert_eq!(read("10 10 5 5 re W").2, 0);
}
