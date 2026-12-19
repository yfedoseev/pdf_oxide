//! The depth of a list item is set by the indent of its marker against the open
//! items, however long the item before it, and four indents give four levels.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// `lines`: (x, y, font size, bold, text).
fn pdf(lines: &[(f32, f32, f32, bool, &str)]) -> Vec<u8> {
    let mut c = String::new();
    for (x, y, size, bold, text) in lines {
        let f = if *bold { "F2" } else { "F1" };
        c.push_str(&format!("BT /{f} {size} Tf {x} {y} Td ({text}) Tj ET\n"));
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

fn md(lines: &[(f32, f32, f32, bool, &str)]) -> String {
    let doc = PdfDocument::from_bytes(pdf(lines)).expect("open");
    doc.to_markdown(0, &ConversionOptions::default())
        .expect("md")
}

fn html(lines: &[(f32, f32, f32, bool, &str)]) -> String {
    let doc = PdfDocument::from_bytes(pdf(lines)).expect("open");
    doc.to_html(0, &ConversionOptions::default()).expect("html")
}

type Line = (f32, f32, f32, bool, &'static str);

fn long_item() -> Vec<Line> {
    vec![
        (72.0, 720.0, 10.0, false, "\\225"),
        (84.0, 720.0, 10.0, false, "Parent item of the list"),
        (90.0, 708.0, 10.0, false, "\\225"),
        (102.0, 708.0, 10.0, false, "First child whose text is long and runs on"),
        (102.0, 696.0, 10.0, false, "over a second line of the same item and then"),
        (102.0, 684.0, 10.0, false, "over a third line of the same item and then"),
        (102.0, 672.0, 10.0, false, "over a fourth line of the same item and then"),
        (102.0, 660.0, 10.0, false, "ends on the fifth line of the item"),
        (90.0, 648.0, 10.0, false, "\\225"),
        (102.0, 648.0, 10.0, false, "Second child"),
        (72.0, 636.0, 10.0, false, "\\225"),
        (84.0, 636.0, 10.0, false, "Next parent"),
    ]
}

fn four_levels() -> Vec<Line> {
    vec![
        (72.0, 720.0, 10.0, false, "\\225"),
        (84.0, 720.0, 10.0, false, "Level one"),
        (90.0, 708.0, 10.0, false, "\\225"),
        (102.0, 708.0, 10.0, false, "Level two"),
        (108.0, 696.0, 10.0, false, "\\225"),
        (120.0, 696.0, 10.0, false, "Level three"),
        (126.0, 684.0, 10.0, false, "\\225"),
        (138.0, 684.0, 10.0, false, "Level four"),
    ]
}

#[test]
fn test_markdown_nests_the_second_child_after_a_long_item() {
    let out = md(&long_item());
    assert!(
        out.contains("\n  - Second child") || out.contains("\n  - \u{2022} Second child"),
        "child stays nested: {out}"
    );
    assert!(
        out.lines().any(|l| l.starts_with("- Next parent")),
        "parent stays top level: {out}"
    );
}

#[test]
fn test_html_nests_the_second_child_after_a_long_item() {
    let out = html(&long_item());
    assert_eq!(out.matches("<ul").count(), 2, "one nested list: {out}");
}

#[test]
fn test_markdown_gives_four_indents_four_levels() {
    let out = md(&four_levels());
    assert!(out.contains("\n      - Level four"), "level four indented six spaces: {out}");
}

#[test]
fn test_html_gives_four_indents_four_nested_lists() {
    let out = html(&four_levels());
    assert_eq!(out.matches("<ul").count(), 4, "four lists: {out}");
}
