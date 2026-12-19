//! Runs drawn turned a quarter round. A stamp turned in the left margin,
//! whose extent crosses the body's lines, is read after the body and whole,
//! never inside a body word. On a page turned a quarter round, two halves of
//! one line drawn as turned runs a point apart across the line read in
//! order.

mod common;

use common::sized_page;
use pdf_oxide::PdfDocument;

const BODY: [&str; 6] = [
    "The ferry crossed the bay in calm wea-",
    "ther and reached the island before",
    "noon, where the passengers walked up",
    "the hill to the old lighthouse and",
    "looked out over the water toward the",
    "harbour on the far shore.",
];

fn body_page(with_stamp: bool) -> PdfDocument {
    let mut c = String::from("BT /F1 10 Tf\n");
    for (i, line) in BODY.iter().enumerate() {
        c.push_str(&format!("1 0 0 1 120 {} Tm ({line}) Tj\n", 700 - i * 14));
    }
    if with_stamp {
        c.push_str("0 1 -1 0 40 630 Tm (Draft copy 12 May for review) Tj\n");
    }
    c.push_str("ET\n");
    PdfDocument::from_bytes(sized_page(&c, (595.0, 792.0), "", "", &[])).expect("open")
}

fn flat(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_a_turned_margin_stamp_reads_after_the_body_and_whole() {
    let doc = body_page(true);
    // Premise: the stamp is turned and its extent crosses the body's lines.
    let spans = doc.extract_spans(0).expect("spans");
    let stamp = spans
        .iter()
        .find(|s| s.text.contains("Draft"))
        .expect("stamp span");
    assert_ne!(stamp.rotation_degrees, 0.0);
    let (lo, hi) = (stamp.bbox.y, stamp.bbox.y + stamp.bbox.height);
    assert!(spans
        .iter()
        .filter(|s| s.rotation_degrees == 0.0)
        .any(|s| s.bbox.y >= lo && s.bbox.y <= hi));

    let out = flat(&doc.extract_text(0).expect("text"));
    assert!(out.contains("weather"), "{out}");
    let stamp_at = out
        .find("Draft copy 12 May for review")
        .expect("stamp kept whole");
    let end = out.find("harbour on the far shore.").expect("body end");
    assert!(stamp_at > end, "{out}");
}

#[test]
fn test_a_page_with_no_turned_run_reads_as_before() {
    let out = flat(&body_page(false).extract_text(0).expect("text"));
    assert!(out.starts_with("The ferry crossed"), "{out}");
    assert!(out.contains("weather"), "{out}");
    assert!(out.ends_with("harbour on the far shore."), "{out}");
}

#[test]
fn test_two_halves_of_a_line_on_a_turned_page_read_in_order() {
    // On a page turned a quarter round, a label drawn turned to read upright
    // in the turned view: its second half is 1.1 pt across the line from the
    // first and further along it.
    let content = "BT /F1 12 Tf 0 1 -1 0 300.0 300 Tm (Boat Hou) Tj ET\n\
                   BT /F1 12 Tf 0 1 -1 0 301.1 352 Tm (se 12B) Tj ET\n";
    let doc = PdfDocument::from_bytes(sized_page(content, (612.0, 792.0), "/Rotate 90", "", &[]))
        .expect("open");
    let texts: Vec<String> = doc
        .extract_spans(0)
        .expect("spans")
        .into_iter()
        .map(|s| s.text)
        .collect();
    let first = texts.iter().position(|t| t.contains("Boat Hou"));
    let second = texts.iter().position(|t| t.contains("se 12B"));
    assert!(matches!((first, second), (Some(a), Some(b)) if a < b), "{texts:?}");
}
