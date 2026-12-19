//! A table set beside other content on its top row is not pulled into that
//! content's rows.
//!
//! On a page read as single-column rows, a pending table is inlined at the
//! first run whose top falls below the table's — so a budget table's header
//! comes before its first row label. When the table sits beside another block
//! instead, that rule fired inside the other block: a subscript on the
//! neighbour's header row dropped just below the table's top, and the whole
//! table landed between `Comp` and its subscript `L`, splitting the
//! neighbour's rows from its header. A table whose top row shares its line
//! with content beside it is read like a table in a column: brought in by a
//! run it overlaps.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let text = |size: f32, x: f32, y: f32, t: &str| {
        format!("BT /F1 {size} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({t}) Tj ET ")
    };
    let mut c = String::new();
    for (i, t) in [
        "Results are summarised in the two tables below, closed models on the left.",
        "Each table reports the score of every method against the naive baseline.",
    ]
    .iter()
    .enumerate()
    {
        c += &text(9.0, 72.0, 720.0 - 14.0 * i as f32, t);
    }
    // Right: a ruled grid over x 300..560 whose top rule sits at its header
    // text's top, so the table's top is the header's.
    let xs = [300.0f32, 390.0, 475.0, 560.0];
    let baselines = [638.0f32, 622.0, 606.0, 590.0];
    let rules = [644.0f32, 634.0, 618.0, 602.0, 586.0];
    c += "0.5 w ";
    for x in xs {
        c += &format!("{x:.2} {:.2} m {x:.2} {:.2} l S ", rules[4], rules[0]);
    }
    for y in rules {
        c += &format!("{:.2} {y:.2} m {:.2} {y:.2} l S ", xs[0], xs[3]);
    }
    let grid = [
        ["OpenModel", "Method", "Score"],
        ["Cedar", "Sift", "0.66"],
        ["Cedar", "Weave", "0.61"],
        ["Rowan", "Sift", "0.59"],
    ];
    for (r, cells) in grid.iter().enumerate() {
        for (k, t) in cells.iter().enumerate() {
            c += &text(9.0, xs[k] + 6.0, baselines[r], t);
        }
    }
    // Left: an unruled block on the same lines. Its header is set a size up,
    // so its top clears the table's; its subscript's does not.
    c += &text(10.0, 72.0, baselines[0], "ClosedModel");
    c += &text(10.0, 150.0, baselines[0], "Method");
    c += &text(10.0, 210.0, baselines[0], "Comp");
    c += &text(6.0, 236.0, baselines[0] - 2.0, "L");
    for (r, (m, meth, v)) in [
        ("Alder", "Sift", "0.75"),
        ("Alder", "Weave", "0.78"),
        ("Birch", "Sift", "0.76"),
    ]
    .iter()
    .enumerate()
    {
        let y = baselines[r + 1];
        c += &text(9.0, 72.0, y, m);
        c += &text(9.0, 150.0, y, meth);
        c += &text(9.0, 210.0, y, v);
    }
    c += &text(
        9.0,
        72.0,
        540.0,
        "Open models trail the closed ones on every method we measured here.",
    );
    one_page(&c)
}

#[test]
fn test_the_neighbour_block_keeps_its_header_with_its_rows() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let at = |n: &str| {
        text.find(n)
            .unwrap_or_else(|| panic!("{n:?} missing: {text:?}"))
    };
    // The right-hand table must not land between the left block's header
    // (`Comp`) and its first row (`Alder`).
    let (comp, alder, grid) = (at("Comp"), at("Alder"), at("OpenModel"));
    assert!(
        !(comp < grid && grid < alder),
        "the table beside it was inlined inside the left block:\n{text}"
    );
}
