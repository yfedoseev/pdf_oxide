//! A small raised or lowered run is read with the base it marks: a mark
//! that leads its base binds forward to it, once, and not back to the cell
//! before it; a mark that trails its base still binds back; two digits
//! stacked over and under one letter read alike; and a subscript drawn in a
//! gap its own line leaves follows its letter, not the end of the line. All
//! text is invented.

mod common;

use common::run_page;
use common::stream_page::{page, Font};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Two cells on one line, "Plot" and "318.25", with a raised mark: leading
/// the second cell, or trailing the first.
fn cells(lead: bool) -> String {
    let mark = if lead {
        "R0\t6\t100\t140\t704\tb"
    } else {
        "R0\t6\t100\t57.5\t704\t34"
    };
    let rows = format!("R0\t10\t100\t40\t700\tPlot\n{mark}\nR0\t10\t100\t144\t700\t318.25\n");
    run_page::folded(&run_page::read(&rows, "text"))
}

#[test]
fn test_a_mark_leading_its_base_binds_forward_to_it() {
    let t = cells(true);
    assert!(t.contains("b318.25"), "{t:?}");
}

#[test]
fn test_a_mark_leading_its_base_does_not_join_the_cell_before() {
    let t = cells(true);
    assert!(!t.contains("Plotb"), "{t:?}");
}

#[test]
fn test_a_mark_trailing_its_base_still_binds_back() {
    let t = cells(false);
    assert!(t.contains("Plot34"), "{t:?}");
}

#[test]
fn test_a_leading_mark_is_read_once_and_both_cells_kept() {
    let t = cells(true);
    assert_eq!(t.matches('b').count(), 1, "{t:?}");
    for lead in [true, false] {
        let t = cells(lead);
        assert!(t.contains("Plot") && t.contains("318.25"), "{t:?}");
    }
}

#[test]
fn test_two_digits_stacked_on_one_letter_read_alike() {
    let t = run_page::read(
        "\
R0\t11\t100\t72\t700\tthe tank holds
R1\t11\t100\t150\t700\tW
R0\t8\t100\t160.6\t704\t2
R0\t8\t100\t160\t697\t1
",
        "text",
    );
    assert!(!t.contains("W\u{2081}2"), "the index is not cut: {t:?}");
    assert!(
        t.contains("W12") || t.contains("W\u{2081}\u{00B2}") || t.contains("W\u{00B2}\u{2081}"),
        "both digits read the same way: {t:?}"
    );
}

const EQUATION: &[(u32, f32, &str)] = &[
    (32, 278.0, " "),
    (33, 667.0, "P"),
    (34, 556.0, "b"),
    (35, 833.0, "m"),
    (51, 556.0, "3"),
    (61, 584.0, "="),
];
const UNIT: &[(u32, f32, &str)] = &[(87, 768.0, "Ω")];

fn subscript_in_a_gap() -> PdfDocument {
    let stream = "\
BT /S1 7 Tf 1 0 0 1 100 400 Tm [<21> -900 <3D203322>] TJ ET\n\
BT /S1 5 Tf 1 0 0 1 104.67 398 Tm <23> Tj ET\n\
BT /S2 7 Tf 1 0 0 1 126.9 400 Tm <57> Tj ET\n";
    let font = |name, face, glyphs| Font {
        name,
        face,
        cid: false,
        glyphs,
        flags: 32,
        italic: 0.0,
        ascent: 750.0,
        descent: -220.0,
        cap: 700.0,
        bbox: [0.0, -220.0, 900.0, 750.0],
    };
    let fonts = [
        font("S1", "Mathface", EQUATION),
        font("S2", "Unitface", UNIT),
    ];
    PdfDocument::from_bytes(page(stream, &fonts, [0.0, 0.0, 612.0, 792.0])).expect("open")
}

#[test]
fn test_a_subscript_drawn_in_a_gap_of_its_line_follows_its_letter_in_text() {
    let t = subscript_in_a_gap().extract_text(0).expect("text");
    assert!(!t.contains("3bΩm"), "{t:?}");
    assert!(t.contains("Pm ="), "{t:?}");
}

#[test]
#[ignore = "open: HTML sets the subscript after its letter but parts them with a space"]
fn test_a_subscript_drawn_in_a_gap_of_its_line_follows_its_letter_in_html() {
    let t = subscript_in_a_gap()
        .to_html(0, &ConversionOptions::default())
        .expect("html");
    assert!(!t.contains("3bΩm"), "{t:?}");
    assert!(t.contains("Pm =") || t.contains("P<sub>m</sub> ="), "{t:?}");
}
