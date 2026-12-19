//! Runs of one line advance along it (a point or less apart in height does
//! not make a new line), and a rotated column header is read with its table.
//! Every surface reads the same page the same way.

mod layout_support;

use layout_support::{in_order, page, page_from_stream, run};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::ReadingOrder;
use pdf_oxide::PdfDocument;

fn joined(spans: &[pdf_oxide::layout::TextSpan]) -> String {
    spans
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Ten lines of 10 pt type; `rightN` stands 1.1 pt higher than `leftN`.
/// The pitch is chosen so every phase of a 3 pt grid occurs.
fn stepped_lines() -> Vec<u8> {
    let mut runs = Vec::new();
    for n in 0..10 {
        let y = 700.0 - 14.3 * n as f32;
        runs.push(run(72.0, y, 10.0, &format!("left{n}")));
        runs.push(run(200.0, y + 1.1, 10.0, &format!("right{n}")));
    }
    page(&runs)
}

fn pairs_in_order(out: &str) -> Result<(), String> {
    let mut needles = Vec::new();
    for n in 0..10 {
        needles.push(format!("left{n}"));
        needles.push(format!("right{n}"));
    }
    let refs: Vec<&str> = needles.iter().map(String::as_str).collect();
    in_order(out, &refs)
}

#[test]
fn test_runs_a_point_apart_read_along_their_line_in_top_to_bottom_spans() {
    let doc = PdfDocument::from_bytes(stepped_lines()).unwrap();
    let spans = doc
        .extract_spans_with_reading_order(0, ReadingOrder::TopToBottom)
        .unwrap();
    if let Err(e) = pairs_in_order(&joined(&spans)) {
        panic!("top-to-bottom spans: {e}");
    }
}

#[test]
fn test_runs_a_point_apart_read_along_their_line_on_every_text_surface() {
    let doc = PdfDocument::from_bytes(stepped_lines()).unwrap();
    let opts = ConversionOptions::default();
    for (what, out) in [
        ("extract_text", doc.extract_text(0).unwrap()),
        ("text", doc.to_plain_text(0, &opts).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        if let Err(e) = pairs_in_order(&out) {
            panic!("{what}: {e}");
        }
    }
}

#[test]
fn test_runs_a_point_apart_read_along_their_line_in_column_aware_spans() {
    let doc = PdfDocument::from_bytes(stepped_lines()).unwrap();
    let spans = doc
        .extract_spans_with_reading_order(0, ReadingOrder::ColumnAware)
        .unwrap();
    if let Err(e) = pairs_in_order(&joined(&spans)) {
        panic!("column-aware spans: {e}");
    }
}

// ---- a rotated column header belongs to its table -------------------------

fn rotated_headers() -> Vec<u8> {
    let mut c = String::new();
    c.push_str("BT /F1 10 Tf 1 0 0 1 72 720 Tm (Opening paragraph of the page ends here.) Tj ET\n");
    for (x, name) in [
        (100.0, "HeadAlpha"),
        (250.0, "HeadBeta"),
        (400.0, "HeadGamma"),
    ] {
        c.push_str(&format!("BT /F1 10 Tf 0 1 -1 0 {x} 600 Tm ({name}) Tj ET\n"));
    }
    for (r, y) in [560.0, 545.0, 530.0].iter().enumerate() {
        for (x, col) in [(100.0, "a"), (250.0, "b"), (400.0, "c")] {
            c.push_str(&format!("BT /F1 10 Tf 1 0 0 1 {x} {y} Tm (cell{col}{r}) Tj ET\n"));
        }
    }
    c.push_str("BT /F1 10 Tf 1 0 0 1 72 480 Tm (Closing paragraph of the page.) Tj ET\n");
    page_from_stream(&c)
}

const HEADER_ORDER: [&str; 7] = [
    "Opening paragraph",
    "HeadAlpha",
    "HeadBeta",
    "HeadGamma",
    "cella0",
    "cellc2",
    "Closing paragraph",
];

#[test]
fn test_rotated_headers_read_before_their_table_body_on_every_surface() {
    let doc = PdfDocument::from_bytes(rotated_headers()).unwrap();
    let opts = ConversionOptions::default();
    let needles = &HEADER_ORDER;
    for (what, out) in [
        ("extract_text", doc.extract_text(0).unwrap()),
        ("spans", joined(&doc.extract_spans(0).unwrap())),
        (
            "spans (column-aware)",
            joined(
                &doc.extract_spans_with_reading_order(0, ReadingOrder::ColumnAware)
                    .unwrap(),
            ),
        ),
        ("text", doc.to_plain_text(0, &opts).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
    ] {
        if let Err(e) = in_order(&out, needles) {
            panic!("{what}: {e}");
        }
    }
}
