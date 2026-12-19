//! One tagged heading element is one heading over every line it wraps to
//! (ISO 32000-1:2008 §14.8.4.3.2, Table 335). A bold heading set in a narrow
//! column wraps after a short first line; on a page whose body runs the full
//! measure, the next line's first word "would have fitted" after it, and the
//! untagged wrap test read the two lines as two headings. The tag says one.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// One structure element per entry: its tag and its lines `(text, x, y)`, one
/// marked-content sequence per line: `/F1` 11 pt Times for body tags, `/F2`
/// 16 pt Helvetica-Bold for heading tags.
fn tagged(elems: &[(&str, Vec<(&str, f32, f32)>)]) -> Vec<u8> {
    let mut content = String::new();
    let mut mcid = 0;
    let mut kids_of: Vec<Vec<usize>> = Vec::new();
    for (tag, lines) in elems {
        let mut ids = Vec::new();
        for (text, x, y) in lines {
            content.push_str(&format!(
                "/{tag} <</MCID {mcid}>> BDC BT {font} Tf {x} {y} Td ({text}) Tj ET EMC\n",
                font = if tag.starts_with('H') {
                    "/F2 16"
                } else {
                    "/F1 11"
                }
            ));
            ids.push(mcid);
            mcid += 1;
        }
        kids_of.push(ids);
    }
    let first = 8usize;
    let elem_refs: Vec<String> = (0..elems.len())
        .map(|i| format!("{} 0 R", first + i))
        .collect();
    let mut objs: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R /F2 7 0 R >> >> /Contents 4 0 R /StructParents 0 >>".into(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>".into(),
        format!("<< /Type /StructTreeRoot /K [{}] /ParentTree << /Nums [0 []] >> >>", elem_refs.join(" ")),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>".into(),
    ];
    for ((tag, _), ids) in elems.iter().zip(&kids_of) {
        let k: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
        objs.push(format!(
            "<< /Type /StructElem /S /{tag} /P 6 0 R /Pg 3 0 R /K [{}] >>",
            k.join(" ")
        ));
    }
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

fn narrow_tagged_heading() -> Vec<u8> {
    tagged(&[
        ("H1", vec![("Quick to File,", 72.0, 720.0), ("Safe and Secure", 72.0, 702.0)]),
        ("P", vec![("The body of the page runs across the whole measure of the page, line after line here.", 72.0, 670.0)]),
        ("P", vec![("A second paragraph of body text follows the first one across the page as well.", 72.0, 656.0)]),
    ])
}

#[test]
fn test_one_tagged_heading_in_a_narrow_column_is_one_heading() {
    let doc = PdfDocument::from_bytes(narrow_tagged_heading()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    let headings: Vec<&str> = md.lines().filter(|l| l.starts_with('#')).collect();
    assert_eq!(headings.len(), 1, "one heading: {md}");
    assert!(
        headings[0].contains("Quick to File,") && headings[0].contains("Safe and Secure"),
        "both lines in it: {md}"
    );
}
