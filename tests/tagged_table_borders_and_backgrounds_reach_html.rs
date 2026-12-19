//! A tagged table's border and background attributes (ISO 32000-1:2008
//! §14.8.5.4.2-3, Tables 343-344) say how its cells are boxed: `TBorderStyle`
//! and `TPadding` on the table or a cell, `BorderStyle` and `Padding` on a
//! cell (superseding them), `BackgroundColor`. HTML takes them as CSS. A cell
//! edge declared `None` or `Hidden` is no rule: a hairline drawn there does not
//! make a second, geometric table.

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

fn opts() -> ConversionOptions {
    ConversionOptions::default()
}

/// A tagged 2 x 2 table with the given entries on the Table element and on
/// its second cell, and `rules` drawn before the text.
fn table(table_attrs: &str, cell_attrs: &str, rules: &str) -> Vec<u8> {
    let content = format!(
        "{rules}BT /F1 12 Tf\n\
         /TD <</MCID 0>> BDC 1 0 0 1 72 700 Tm (Name) Tj EMC\n\
         /TD <</MCID 1>> BDC 1 0 0 1 250 700 Tm (Value) Tj EMC\n\
         /TD <</MCID 2>> BDC 1 0 0 1 72 680 Tm (Alpha) Tj EMC\n\
         /TD <</MCID 3>> BDC 1 0 0 1 250 680 Tm (One) Tj EMC\n\
         ET\n"
    );
    build(&Doc {
        content: Box::leak(content.into_boxed_str()),
        root: "/K [8 0 R]",
        objects: vec![
            (
                8,
                format!(
                    "<< /Type /StructElem /S /Table /P 7 0 R /K [9 0 R 10 0 R] {table_attrs} >>"
                ),
            ),
            (9, "<< /Type /StructElem /S /TR /P 8 0 R /K [11 0 R 12 0 R] >>".into()),
            (10, "<< /Type /StructElem /S /TR /P 8 0 R /K [13 0 R 14 0 R] >>".into()),
            (11, "<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R /K 0 >>".into()),
            (
                12,
                format!("<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R /K 1 {cell_attrs} >>"),
            ),
            (13, "<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K 2 >>".into()),
            (14, "<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K 3 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_table_declared_solid_has_solid_cell_borders_in_html() {
    let pdf = table("/A << /O /Table /TBorderStyle /Solid /TPadding 2 >>", "", "");
    let html = PdfDocument::from_bytes(pdf)
        .unwrap()
        .to_html(0, &opts())
        .unwrap();
    assert!(html.contains("<table"), "{html}");
    assert!(html.contains("border: 1pt solid") && html.contains(">Name<"), "{html}");
    assert!(html.contains("padding: 2pt"), "{html}");
}

#[test]
fn test_a_cell_background_is_its_html_background() {
    let pdf = table("", "/A << /O /Layout /BackgroundColor [1 1 0] >>", "");
    let html = PdfDocument::from_bytes(pdf)
        .unwrap()
        .to_html(0, &opts())
        .unwrap();
    assert!(html.contains("background-color: rgb(255, 255, 0)\">Value<"), "{html}");
}

#[test]
fn test_a_table_declared_unruled_has_no_borders_and_no_second_table() {
    // Hairlines on every cell edge, as a producer draws them for the screen.
    let mut rules = String::new();
    for y in [714.0f32, 694.0, 674.0] {
        rules.push_str(&format!("0.25 w 66 {y} m 340 {y} l S\n"));
    }
    for x in [66.0f32, 240.0, 340.0] {
        rules.push_str(&format!("0.25 w {x} 674 m {x} 714 l S\n"));
    }
    let pdf = table("/A << /O /Table /TBorderStyle /None >>", "", &rules);
    let html = PdfDocument::from_bytes(pdf)
        .unwrap()
        .to_html(0, &opts())
        .unwrap();
    assert_eq!(html.matches("<table").count(), 1, "{html}");
    assert!(!html.contains("border: 1pt solid"), "{html}");
    assert!(html.contains("border: none\">Value<"), "{html}");
    assert_eq!(html.matches(">Value<").count(), 1, "{html}");
}

#[test]
fn test_per_edge_borders_are_per_side_css() {
    // Rules above and below each cell only, 0.5 pt, the common unruled-sides
    // table.
    let pdf = table(
        "/A << /O /Table /TBorderStyle [/Solid /Solid /None /None] /BorderThickness 0.5 >>",
        "",
        "",
    );
    let html = PdfDocument::from_bytes(pdf)
        .unwrap()
        .to_html(0, &opts())
        .unwrap();
    assert!(
        html.contains("border-top: 0.5pt solid; border-bottom: 0.5pt solid; border-left: none; border-right: none"),
        "{html}"
    );
}
