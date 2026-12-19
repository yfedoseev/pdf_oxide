//! A page set in small type whose section headings are single bold words a
//! size or two over the body (`Transformation`, `Compositing`) keeps them as
//! headings in markdown: a lone bold word at that size is a title, where a
//! folio or a stacked form label is no larger than the text around it.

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

fn sheet() -> Vec<u8> {
    let mut c = String::new();
    c.push_str("BT /F2 15 Tf 40 760 Td (Canvas Cheat Sheet) Tj ET\n");
    let mut y = 730.0;
    for (k, head) in ["Elements", "Transformation", "Compositing"]
        .iter()
        .enumerate()
    {
        c.push_str(&format!("BT /F2 11 Tf 40 {y} Td ({head}) Tj ET\n"));
        y -= 14.0;
        for l in 0..5 {
            c.push_str(&format!(
                "BT /F1 8 Tf 40 {y} Td (method{k}{l}  type  default value of the call) Tj ET\n"
            ));
            y -= 10.0;
        }
        y -= 12.0;
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".to_vec(),
    ])
}

#[test]
fn test_single_bold_words_over_small_body_type_are_headings() {
    let doc = PdfDocument::from_bytes(sheet()).expect("open");
    let md = doc
        .to_markdown(
            0,
            &ConversionOptions {
                detect_headings: true,
                ..Default::default()
            },
        )
        .expect("md");
    for head in ["Elements", "Transformation", "Compositing"] {
        assert!(
            md.lines().any(|l| l.starts_with('#') && l.contains(head)),
            "{head} is a heading: {md}"
        );
    }
}
