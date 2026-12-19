//! A structure element of type `Code` (ISO 32000-1:2008 §14.8.4.4, Table 338)
//! is code whatever font its text is set in: a fenced block in Markdown and
//! `<pre><code>` in HTML, one line of the page per line of the block.

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "BT /F1 11 Tf\n\
        /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (A line of prose before the code.) Tj EMC\n\
        /Code <</MCID 1>> BDC 1 0 0 1 72 680 Tm (echo start) Tj EMC\n\
        /Code <</MCID 2>> BDC 1 0 0 1 96 668 Tm (echo middle) Tj EMC\n\
        /Code <</MCID 3>> BDC 1 0 0 1 72 656 Tm (echo end) Tj EMC\n\
        ET\n";
    build_pdf_from_objects(&[
        (
            1,
            0,
            b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
                .to_vec(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /StructParents 0 >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (6, 0, b"<< /Type /StructTreeRoot /K [7 0 R 8 0 R] >>".to_vec()),
        (7, 0, b"<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [0] >>".to_vec()),
        (8, 0, b"<< /Type /StructElem /S /Code /P 6 0 R /Pg 3 0 R /K [1 2 3] >>".to_vec()),
    ])
}

#[test]
fn test_a_tagged_code_element_is_code_whatever_its_font() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let body: Vec<&str> = md
        .lines()
        .skip_while(|l| !l.starts_with("```"))
        .skip(1)
        .take_while(|l| !l.starts_with("```"))
        .collect();
    let trimmed: Vec<&str> = body.iter().map(|l| l.trim()).collect();
    assert_eq!(trimmed, ["echo start", "echo middle", "echo end"], "{md:?}");
    assert!(body[1].starts_with(' ') && !body[0].starts_with(' '), "indent lost: {md:?}");
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    let start = html
        .find("<pre><code>")
        .unwrap_or_else(|| panic!("no code block: {html:?}"));
    assert!(html[start..].contains("echo start"), "{html:?}");
    let end = html[start..].find("</code></pre>").unwrap() + start;
    let code = &html[start..end];
    assert!(code.contains("echo start") && code.contains("echo end"), "{html:?}");
    assert!(!html[..start].contains("echo"), "code left outside the block: {html:?}");
}
