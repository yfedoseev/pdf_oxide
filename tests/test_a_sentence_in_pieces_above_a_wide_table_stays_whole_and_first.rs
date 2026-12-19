//! A full-width sentence drawn in pieces (base, subscript, base) above a wide
//! table is read whole and before the table, whatever column gaps of the table
//! fall under it, on every surface.

mod layout_support;

use layout_support::{in_order, page_from_stream};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn check(pdf: Vec<u8>, needles: &[&str]) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = ConversionOptions::default();
    let surfaces = [
        ("extract_text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ];
    let failed: Vec<&str> = surfaces
        .iter()
        .filter(|(_, out)| in_order(out, needles).is_err())
        .map(|(what, _)| *what)
        .collect();
    assert!(failed.is_empty(), "these surfaces read the sentence out of order: {failed:?}");
}

#[test]
fn test_a_sentence_in_pieces_above_a_wide_table_stays_whole_and_first() {
    // A full-width sentence drawn as one text object whose runs follow one
    // another (two of them lowered subscripts, set with a text rise) above a
    // six-column table whose column gaps fall under the sentence.
    let mut c = String::from(
        "BT /F1 9 Tf 1 0 0 1 72 740 Tm (\\(PA = 1.8V, TWO) Tj -1.5 Ts /F1 6 Tf (1) Tj 0 Ts /F1 9 Tf \
( = 1kHz\\), PARAMx_ONE = 14.6us, C) Tj -1.5 Ts /F1 6 Tf (PD) Tj 0 Ts /F1 9 Tf \
( = 65pF, unless stated otherwise.\\)) Tj ET\n",
    );
    let heads = ["PARAMETER", "SYMBOL", "MIN", "TYP", "MAX", "UNITS"];
    let xs = [72.0f32, 190.0, 270.0, 340.0, 410.0, 480.0];
    for (h, x) in heads.iter().zip(xs) {
        c.push_str(&format!("BT /F2 8 Tf 1 0 0 1 {x} 700 Tm ({h}) Tj ET\n"));
    }
    for r in 0..8 {
        let y = 684.0 - 14.0 * r as f32;
        for (col, x) in xs.iter().enumerate() {
            c.push_str(&format!("BT /F1 8 Tf 1 0 0 1 {x} {y} Tm (r{r}c{col}) Tj ET\n"));
        }
    }
    check(
        page_from_stream(&c),
        &[
            "(PA = 1.8V",
            "= 1kHz)",
            "= 65pF",
            "unless stated otherwise.)",
            "PARAMETER",
        ],
    );
}
