//! Two columns under a figure that spans the page are read column by column,
//! even where the first line of the left column reaches into the gutter.
//!
//! Page: a figure (a filled box) across the middle of the page, four narrow
//! lines of text beside its foot on both sides, and a four-line caption
//! under it across the gutter. Then two columns of six 11 pt Courier lines,
//! 14 pt apart, the right column starting 14.2 pt past the left column's
//! lines. The first left line is one glyph longer than the others, which
//! leaves 7.6 pt between it and the right column's first line: less than a
//! line height. The gutter found in the page's white space therefore stops
//! one line under the top of the columns, and no gutter runs the length of
//! the page, because the figure's caption crosses it.
//!
//! Expected: no line of the text joins the two columns. The row the gutter
//! stops under is still split by it: the space between its two runs holds
//! the gutter's middle and is wider than a word space.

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

/// `text` padded with full stops to `glyphs` glyphs (Courier advances 6.6 pt
/// a glyph at 11 pt).
fn line(text: &str, glyphs: usize) -> String {
    format!("{text:.<glyphs$}")
}

fn page() -> Vec<u8> {
    page_with(false)
}

/// The page, its columns set as prose lines or, with `table`, as a table of
/// short cells: a label ending at the gutter and a figure beside it.
fn page_with(table: bool) -> Vec<u8> {
    let mut c = String::new();
    // The figure across the middle of the page, narrow lines of text beside
    // it on both sides, and its caption under it, across the gutter.
    c += "0.8 g 150 440 300 240 re f 0 g\n";
    for k in 0..4 {
        let y = 502 - 14 * k;
        let left = line(&format!("wrap {k} left"), 13);
        let right = line(&format!("wrap {k} right"), 13);
        c += &format!("BT /F1 11 Tf 48 {y} Td ({left}) Tj ET\n");
        c += &format!("BT /F1 11 Tf 460 {y} Td ({right}) Tj ET\n");
    }
    for k in 0..4 {
        let y = 428 - 10 * k;
        c += &format!(
            "BT /F1 9 Tf 150 {y} Td ({}) Tj ET\n",
            line(&format!("caption line {k} under the figure says what it shows"), 55)
        );
    }
    for k in 0..6 {
        let y = 370 - 14 * k;
        let glyphs = if k == 0 { 38 } else { 37 };
        if table {
            // A label of ten glyphs ending at the gutter (the first a glyph
            // further in), and its figure.
            let label = line(&format!("model {k}"), 10);
            let end = if k == 0 { 298.8 } else { 292.2 };
            let x = end - 6.6 * label.len() as f32;
            c += &format!("BT /F1 11 Tf {x:.1} {y} Td ({label}) Tj ET\n");
            c += &format!("BT /F1 11 Tf 306.4 {y} Td (5{k}.14) Tj ET\n");
            continue;
        }
        let left = line(&format!("the first story, line {k}, runs on"), glyphs);
        let right = line(&format!("the other story, line {k}, goes on"), 37);
        c += &format!("BT /F1 11 Tf 48 {y} Td ({left}) Tj ET\n");
        c += &format!("BT /F1 11 Tf 306.4 {y} Td ({right}) Tj ET\n");
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_vec(),
    ])
}

#[test]
fn test_no_line_joins_the_columns_where_a_left_line_reaches_into_the_gutter() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    for l in text.lines() {
        assert!(
            !(l.contains("first story") && l.contains("other story")),
            "a line joins the two columns: {l:?}\n{text}"
        );
    }
    let first = text.find("first story, line 5").expect("left column read");
    let other = text.find("other story, line 0").expect("right column read");
    assert!(first < other, "the left column is read before the right: {text}");
}

/// A table set under the figure keeps its rows: a label that reaches into the
/// space before its figure is a cell of the row, not a column's line.
#[test]
fn test_a_table_row_under_the_figure_keeps_its_cells_on_one_line() {
    let doc = PdfDocument::from_bytes(page_with(true)).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(
        text.lines()
            .any(|l| l.contains("model 0") && l.contains("50.14")),
        "the first row keeps its two cells: {text}"
    );
}
