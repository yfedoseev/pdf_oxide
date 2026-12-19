//! A ruled table whose second column wraps its text with a hyphen at a line
//! end, the next row's label set between the cell's two lines: the wrapped
//! word is closed in its own cell, the hyphen dropped where it divides a
//! word and kept where the table draws the compound whole elsewhere, on
//! every surface that writes the table. Invented text.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    // A grid of two columns and three rows.
    for y in [700.0, 660.0, 620.0, 590.0] {
        c.push_str(&format!("72 {y} m 400 {y} l S\n"));
    }
    for x in [72.0, 160.0, 400.0] {
        c.push_str(&format!("{x} 590 m {x} 700 l S\n"));
    }
    let run = |c: &mut String, x: f32, y: f32, t: &str| {
        c.push_str(&format!("BT /F1 10 Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET\n"));
    };
    run(&mut c, 78.0, 676.0, "first");
    run(&mut c, 166.0, 686.0, "lorem ipsum do-");
    run(&mut c, 166.0, 672.0, "lor sit amet");
    run(&mut c, 78.0, 636.0, "second");
    run(&mut c, 166.0, 646.0, "a self-");
    run(&mut c, 166.0, 632.0, "contained unit");
    run(&mut c, 78.0, 601.0, "third");
    run(&mut c, 166.0, 601.0, "one self-contained part");
    one_page(&c)
}

#[test]
fn test_a_cells_wrap_hyphen_is_closed_by_the_hyphen_policy_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("dolor"), "the divided word is closed: {text:?}");
    assert!(!text.contains("do-"), "{text:?}");
    assert!(
        text.contains("a self-contained\n"),
        "the drawn compound keeps its hyphen, closed in its cell: {text:?}"
    );
    assert!(!text.contains("selfcontained"), "{text:?}");
    let tables = doc.extract_tables(0).expect("tables");
    assert!(!tables.is_empty(), "the grid is a table");
    for table in &tables {
        let rendered = table.render_text();
        assert!(!rendered.contains("do-"), "{rendered}");
        assert!(!rendered.contains("selfcontained"), "{rendered}");
    }
}
