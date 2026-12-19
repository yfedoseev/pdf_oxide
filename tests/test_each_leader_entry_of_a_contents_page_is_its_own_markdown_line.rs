//! Each entry of a contents page set with dot leaders is its own line in
//! markdown, with its page number at its end.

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

fn page() -> Vec<u8> {
    let mut c = String::new();
    c.push_str("BT /F2 14 Tf 54 740 Td (Contents) Tj ET\n");
    let leaders = ". ".repeat(60);
    let entries = [
        ("1 Introduction", "1"),
        ("2 Background and related work", "7"),
        ("3 The method in detail", "15"),
        ("4 Experiments on the benchmark", "27"),
        ("5 Discussion of the results", "41"),
        ("6 Conclusions", "55"),
    ];
    for (k, (title, page)) in entries.iter().enumerate() {
        let y = 700 - 16 * k;
        c.push_str(&format!("BT /F1 11 Tf 54 {y} Td ({title} {leaders}) Tj ET\n"));
        c.push_str(&format!("BT /F1 11 Tf 500 {y} Td ({page}) Tj ET\n"));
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
fn test_each_leader_entry_of_a_contents_page_is_its_own_html_paragraph() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    for (title, page) in [
        ("Introduction", "1"),
        ("Conclusions", "55"),
        ("Experiments", "27"),
    ] {
        assert!(
            html.lines().any(|l| l.starts_with("<p>")
                && l.contains(title)
                && l.trim_end().ends_with(&format!("{page}</p>"))),
            "{title} ends with {page} in a paragraph of its own: {html}"
        );
    }
}

#[test]
fn test_each_leader_entry_of_a_contents_page_is_its_own_markdown_line() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    for (title, page) in [
        ("Introduction", "1"),
        ("Background", "7"),
        ("Conclusions", "55"),
        ("Experiments", "27"),
    ] {
        assert!(
            md.lines()
                .any(|l| l.contains(title) && l.trim_end().ends_with(page)),
            "{title} keeps its page number {page} on its line: {md}"
        );
    }
    let entries = md.lines().filter(|l| l.contains(". . . .")).count();
    assert_eq!(entries, 6, "one entry to a line: {md}");
}
