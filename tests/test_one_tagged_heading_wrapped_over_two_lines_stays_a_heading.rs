//! The structure type is authoritative (ISO 32000-1 §14.8.4.3, Table 335): one
//! tagged heading that wraps over two lines of body-size type stays a heading.
//! Only a page where heading tags are plainly meant for body text (several
//! consecutive headings in body type) demotes them.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// One structure element per entry: its tag and its lines `(text, x, y)`, one
/// marked-content sequence per line, all at 11 pt Times.
fn tagged(elems: &[(&str, Vec<(&str, f32, f32)>)]) -> Vec<u8> {
    let mut content = String::new();
    let mut mcid = 0;
    let mut kids_of: Vec<Vec<usize>> = Vec::new();
    for (tag, lines) in elems {
        let mut ids = Vec::new();
        for (text, x, y) in lines {
            content.push_str(&format!(
                "/{tag} <</MCID {mcid}>> BDC BT /F1 11 Tf {x} {y} Td ({text}) Tj ET EMC\n"
            ));
            ids.push(mcid);
            mcid += 1;
        }
        kids_of.push(ids);
    }
    let first = 7usize;
    let elem_refs: Vec<String> = (0..elems.len())
        .map(|i| format!("{} 0 R", first + i))
        .collect();
    let mut objs: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /StructParents 0 >>".into(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>".into(),
        format!("<< /Type /StructTreeRoot /K [{}] /ParentTree << /Nums [0 []] >> >>", elem_refs.join(" ")),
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

fn one_wrapped_heading() -> Vec<u8> {
    tagged(&[
        (
            "H2",
            vec![
                ("Conditions for Shared Equipment", 72.0, 720.0),
                ("Use in the Laboratory", 72.0, 707.0),
            ],
        ),
        ("P", vec![("The equipment of the laboratory may be shared by", 72.0, 685.0)]),
        ("P", vec![("the groups of the department under the rules here", 72.0, 672.0)]),
        ("P", vec![("and the head of the laboratory keeps the booking.", 72.0, 659.0)]),
    ])
}

#[test]
fn test_one_tagged_heading_wrapped_over_two_lines_stays_a_markdown_heading() {
    let doc = PdfDocument::from_bytes(one_wrapped_heading()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(
        md.lines()
            .any(|l| l.starts_with("## ") && l.contains("Conditions for Shared Equipment")),
        "{md}"
    );
}

#[test]
fn test_one_tagged_heading_wrapped_over_two_lines_stays_an_html_heading() {
    let doc = PdfDocument::from_bytes(one_wrapped_heading()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(
        html.contains("<h2>") && html.contains("Conditions for Shared Equipment"),
        "{html}"
    );
}

/// A producer that tags every paragraph as a heading is still not believed:
/// several consecutive headings of body text are paragraphs.
#[test]
fn test_every_paragraph_tagged_as_a_heading_is_still_body_text() {
    let doc = PdfDocument::from_bytes(tagged(&[
        (
            "P",
            vec![
                ("An ordinary paragraph precedes them, and it is long enough", 72.0, 745.0),
                ("to show what the body text of the page looks like.", 72.0, 732.0),
            ],
        ),
        (
            "H1",
            vec![
                ("The first paragraph is tagged as a heading but is plainly", 72.0, 720.0),
                ("a paragraph of body text in the same size.", 72.0, 707.0),
            ],
        ),
        (
            "H1",
            vec![
                ("The second paragraph is tagged as a heading too and is", 72.0, 685.0),
                ("a paragraph of body text in the same size.", 72.0, 672.0),
            ],
        ),
        (
            "H1",
            vec![
                ("The third paragraph is tagged as a heading as well and is", 72.0, 650.0),
                ("a paragraph of body text in the same size.", 72.0, 637.0),
            ],
        ),
    ]))
    .expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(!md.lines().any(|l| l.starts_with('#')), "{md}");
}
