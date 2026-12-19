//! A tagged document whose title element (`/H`, here reached through the
//! role map) wraps every section under it: each section a grouping element
//! (a custom type mapped to `Div`) holding paragraphs (`P`). A grouping
//! element holds blocks of its own, not the heading's text, so its
//! paragraphs are paragraphs; read as the title's, the whole document came
//! out as one heading in HTML and every paragraph as one in Markdown.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const PARAS: [&str; 3] = [
    "The first paragraph of the section says what the rules are for.",
    "The second paragraph sets out who the rules apply to and when.",
    "The third paragraph closes the section with a short summary.",
];

fn page() -> Vec<u8> {
    let mut content = String::new();
    for (k, para) in PARAS.iter().enumerate() {
        let y = 700 - 30 * k;
        content.push_str(&format!(
            "/para <</MCID {k}>> BDC BT /F1 11 Tf 1 0 0 1 72 {y} Tm ({para}) Tj ET EMC\n"
        ));
    }
    let mut buf = Vec::new();
    let mut off = vec![0usize; 16];
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 9 0 R >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        9,
        "<< /Type /StructTreeRoot /K [10 0 R] \
         /RoleMap << /doc /Document /doctitle /H /section /Div /para /P >> >>",
    );
    obj(&mut buf, &mut off, 10, "<< /Type /StructElem /S /doc /P 9 0 R /K [11 0 R] >>");
    obj(
        &mut buf,
        &mut off,
        11,
        "<< /Type /StructElem /S /doctitle /P 10 0 R /K [12 0 R] >>",
    );
    obj(
        &mut buf,
        &mut off,
        12,
        "<< /Type /StructElem /S /section /P 11 0 R /K [13 0 R 14 0 R 15 0 R] >>",
    );
    for k in 0..3 {
        obj(
            &mut buf,
            &mut off,
            13 + k,
            &format!("<< /Type /StructElem /S /para /P 12 0 R /Pg 3 0 R /K {k} >>"),
        );
    }
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_paragraphs_in_a_section_under_a_title_element_are_no_heading() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    let md = doc.to_markdown(0, &opts).unwrap();
    let html = doc.to_html(0, &opts).unwrap();
    assert!(!html.contains("<h"), "no paragraph is a heading: {html}");
    assert!(!md.contains('#'), "no paragraph is a heading: {md}");
    for para in PARAS {
        assert!(html.contains(para) && md.contains(para), "{para}: {html}\n{md}");
    }
}
