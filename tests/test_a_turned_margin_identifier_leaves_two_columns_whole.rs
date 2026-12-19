//! A two-column page with an identifier turned up its left margin is read
//! column by column, the identifier after the page.
//!
//! Page: two columns of twelve 10 pt lines, and in the left margin a line
//! of text turned a quarter turn (its text matrix rotated 90°), running up
//! the page beside the left column. Shown turned, the identifier occupies a
//! narrow strip in the margin. Its run's box laid along x would reach
//! across both columns, and ordered by that box it would cut the page into
//! bands across the gutter.
//!
//! Expected: the left column's lines are all read before the right
//! column's, and the identifier is read whole.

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

fn page() -> Vec<u8> {
    let mut c = String::new();
    // The identifier, turned a quarter turn, from (32, 600) up the margin,
    // beside the columns.
    c += "BT /F1 18 Tf 0 1 -1 0 32 600 Tm (margin identifier of the page, set turned) Tj ET\n";
    for k in 0..12 {
        let y = 700 - 14 * k;
        c += &format!("BT /F1 10 Tf 72 {y} Td (left column line {k} runs on here) Tj ET\n");
        c += &format!("BT /F1 10 Tf 320 {y} Td (right column line {k} goes on there) Tj ET\n");
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ])
}

#[test]
fn test_a_turned_margin_identifier_leaves_the_columns_whole() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    for surface in ["text", "markdown"] {
        let out = if surface == "text" {
            doc.extract_text(0).expect("text")
        } else {
            doc.to_markdown(0, &Default::default()).expect("markdown")
        };
        let last_left = out.find("left column line 11").expect("left column read");
        let first_right = out.find("right column line 0").expect("right column read");
        assert!(last_left < first_right, "{surface}: the left column is read first: {out}");
    }
}
