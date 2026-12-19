//! A `Code` element (ISO 32000-1:2008 Table 338) inside a sentence is inline
//! code: Markdown writes it between backticks, HTML as `<code>`, and neither
//! lets its characters (`**`, `\`, `~`) act as Markdown syntax in the prose.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const CODES: [&str; 3] = ["**kwargs", "C:\\Users", "~/x~"];

fn page() -> Vec<u8> {
    let mut content = String::from("BT /F1 11 Tf\n");
    for (i, code) in CODES.iter().enumerate() {
        let y = 700 - 20 * i;
        let escaped = code.replace('\\', "\\\\");
        content.push_str(&format!(
            "/P <</MCID {a}>> BDC 1 0 0 1 72 {y} Tm (Use ) Tj EMC\n\
             /Code <</MCID {b}>> BDC 1 0 0 1 98 {y} Tm ({escaped}) Tj EMC\n\
             /P <</MCID {c}>> BDC 1 0 0 1 170 {y} Tm ( to pass the options along.) Tj EMC\n",
            a = 3 * i,
            b = 3 * i + 1,
            c = 3 * i + 2
        ));
    }
    content.push_str("ET\n");
    let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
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
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ];
    let paragraphs: Vec<String> = (0..3).map(|i| format!("{} 0 R", 7 + 2 * i)).collect();
    objects.push((
        6,
        0,
        format!("<< /Type /StructTreeRoot /K [{}] >>", paragraphs.join(" ")).into_bytes(),
    ));
    for i in 0..3u32 {
        let (p, code) = (7 + 2 * i, 8 + 2 * i);
        objects.push((
            p,
            0,
            format!(
                "<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [{} {code} 0 R {}] >>",
                3 * i,
                3 * i + 2
            )
            .into_bytes(),
        ));
        objects.push((
            code,
            0,
            format!("<< /Type /StructElem /S /Code /P {p} 0 R /Pg 3 0 R /K [{}] >>", 3 * i + 1)
                .into_bytes(),
        ));
    }
    build_pdf_from_objects(&objects)
}

#[test]
fn test_inline_tagged_code_is_code_in_markdown_and_html() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    for code in CODES {
        assert!(md.contains(&format!("`{code}`")), "{code}: not inline code in markdown: {md:?}");
        assert!(
            html.contains(&format!("<code>{code}</code>")),
            "{code}: not <code> in html: {html:?}"
        );
    }
    // The sentence around each is not made code, nor does its text change.
    assert!(md.contains("to pass the options along."), "{md:?}");
    assert!(!md.contains("```"), "inline code was fenced: {md:?}");
}
