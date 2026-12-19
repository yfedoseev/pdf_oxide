//! On a page read as single-column rows, a table is inlined where its rows
//! begin, even when its detected grid holds only the numeric columns.
//!
//! A budget table's rules enclose the figures and not the row labels to their
//! left, so the labels lie outside the grid the detector reports. Inlining a
//! table only for a run that overlaps it horizontally is right for a
//! two-column page, where a run beside the table belongs to the other column;
//! here the run beside it is its own row's label, and gated on overlap the
//! header landed between `Assurance......` and its figures.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let text =
        |x: f32, y: f32, t: &str| format!("BT /F1 9 Tf 1 0 0 1 {x:.2} {y:.2} Tm ({t}) Tj ET ");
    let mut c = String::new();
    for (i, t) in [
        "Security and Safety Performance Assurance",
        "Overview",
        "Appropriation Summary by Program",
        "(dollars in thousands)",
    ]
    .iter()
    .enumerate()
    {
        c += &text(72.0, 720.0 - 14.0 * i as f32, t);
    }
    // The grid: header row and two figure rows, ruled, over x 300..560 only.
    let xs = [300.0f32, 390.0, 475.0, 560.0];
    let (top, row) = (650.0f32, 16.0f32);
    c += "0.5 w ";
    for x in xs {
        c += &format!("{x:.2} {:.2} m {x:.2} {top:.2} l S ", top - 3.0 * row);
    }
    for r in 0..=3 {
        let y = top - row * r as f32;
        c += &format!("{:.2} {y:.2} m {:.2} {y:.2} l S ", xs[0], xs[3]);
    }
    let cells = [
        ["FY 2005", "FY 2006", "FY 2007"],
        ["320,590", "307,095", "298,497"],
        ["320,590", "307,095", "298,497"],
    ];
    for (r, row_cells) in cells.iter().enumerate() {
        let y = top - row * (r as f32 + 1.0) + 4.0;
        for (k, t) in row_cells.iter().enumerate() {
            c += &text(xs[k] + 6.0, y, t);
        }
    }
    // Row labels, left of the grid on the figure rows.
    c += &text(72.0, top - 2.0 * row + 4.0, "Assurance..................");
    c += &text(72.0, top - 3.0 * row + 4.0, "Total, Other Defense Activities...");
    c += &text(72.0, 560.0, "Preface follows the table.");
    one_page(&c)
}

#[test]
fn test_the_header_comes_before_the_first_row_label() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let at = |n: &str| {
        text.find(n)
            .unwrap_or_else(|| panic!("{n:?} missing: {text:?}"))
    };
    assert!(
        at("FY 2005") < at("Assurance...."),
        "the table's header landed after its first row label:\n{text}"
    );
}
