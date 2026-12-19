//! The circular-reference report is the same on every run.
//!
//! `check_for_circular_references` walks the object graph depth first. It
//! took its starting objects from the cross-reference table's hash order and
//! followed each dictionary's references in the dictionary's hash order, so
//! which back-edges it met, and in what order, changed between runs of one
//! binary on one file. ISO 32000-1:2008 §7.3.7: a dictionary's entries "shall
//! be unordered … That ordering shall be ignored", so nothing may depend on it.
//!
//! The fixture is a small graph with three interlocking cycles hanging off the
//! catalog, so the walk meets a different back-edge first depending on which
//! entry it follows first.

mod common;

use common::{obj, write_xref};
use pdf_oxide::PdfDocument;

fn graph() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /A 3 0 R /B 4 0 R /C 5 0 R /D 6 0 R >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [] /Count 0 >>");
    obj(&mut buf, &mut off, 3, "<< /Next 4 0 R /Back 6 0 R >>");
    obj(&mut buf, &mut off, 4, "<< /Next 5 0 R >>");
    obj(&mut buf, &mut off, 5, "<< /Next 3 0 R /Side 6 0 R >>");
    obj(&mut buf, &mut off, 6, "<< /Next 4 0 R /Home 1 0 R >>");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_circular_reference_report_is_the_same_every_run() {
    let first = PdfDocument::from_bytes(graph())
        .expect("open")
        .check_for_circular_references();
    assert!(!first.is_empty(), "the graph has cycles");
    for run in 1..24 {
        let again = PdfDocument::from_bytes(graph())
            .expect("open")
            .check_for_circular_references();
        assert_eq!(again, first, "run {run} reported other back-edges or another order");
    }
}
