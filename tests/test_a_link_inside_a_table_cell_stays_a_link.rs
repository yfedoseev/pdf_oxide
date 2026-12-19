//! A table ruled on every side, its second column holding addresses, each
//! under a link annotation (ISO 32000-1:2008 §12.5.6.5) whose target is a
//! longer address than the text shows. Read as a table, a cell's linked
//! text stays a link: markdown writes `[text](target)`, HTML an anchor, as
//! body text writes them.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

const H: f32 = 792.0;
const XS: [f32; 3] = [72.0, 220.0, 460.0];
const YS: [f32; 4] = [100.0, 120.0, 140.0, 160.0];
const ROWS: [(&str, &str, &str); 3] = [
    ("Resource", "Location", ""),
    ("Lantern guide", "www.example.org/guide", "https://example.org/docs/guide?id=17"),
    (
        "Harbour list",
        "www.example.org/list",
        "https://example.org/docs/list?region=north",
    ),
];

fn pdf() -> Vec<u8> {
    let mut c = String::from("0 G 0.5 w\n");
    for y in YS {
        c.push_str(&format!("{} {} m {} {} l S\n", XS[0], H - y, XS[2], H - y));
    }
    for x in XS {
        c.push_str(&format!("{x} {} m {x} {} l S\n", H - YS[0], H - YS[3]));
    }
    c.push_str("0 g BT /F1 10 Tf\n");
    for (r, (a, b, _)) in ROWS.iter().enumerate() {
        let base = H - YS[r] - 14.0;
        c.push_str(&format!("1 0 0 1 {} {base} Tm ({a}) Tj\n", XS[0] + 4.0));
        c.push_str(&format!("1 0 0 1 {} {base} Tm ({b}) Tj\n", XS[1] + 4.0));
    }
    c.push_str("ET");
    // Link annotations over the addresses of rows 1 and 2.
    let mut annots = Vec::new();
    for (r, (_, b, uri)) in ROWS.iter().enumerate().skip(1) {
        let base = H - YS[r] - 14.0;
        let w = 5.0 * b.len() as f32;
        annots.push(format!(
            "<< /Type /Annot /Subtype /Link /Rect [{} {} {} {}] /Border [0 0 0] /A << /S /URI /URI ({uri}) >> >>",
            XS[1] + 3.0,
            base - 3.0,
            XS[1] + 5.0 + w,
            base + 10.0
        ));
    }
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R 7 0 R] >>"
            .into(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
        annots[0].clone(),
        annots[1].clone(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];
    for (n, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", n + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f\r\n", offsets.len()).as_bytes());
    for off in &offsets[1..] {
        out.extend_from_slice(format!("{off:010} 00000 n\r\n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", offsets.len())
            .as_bytes(),
    );
    out
}

#[test]
fn test_a_link_inside_a_table_cell_stays_a_link() {
    let doc = PdfDocument::from_bytes(pdf()).expect("parse");
    let opts = ConversionOptions::default();
    let md = doc.to_markdown(0, &opts).unwrap();
    let html = doc.to_html(0, &opts).unwrap();
    assert!(md.contains("| Lantern guide |"), "read as a table: {md}");
    for (_, text, uri) in &ROWS[1..] {
        assert!(md.contains(&format!("[{text}]({uri})")), "markdown link {text}: {md}");
        assert!(
            html.split("<table")
                .nth(1)
                .is_some_and(|t| t.contains(&format!("<a href=\"{uri}\""))),
            "html anchor in its cell {text}: {html}"
        );
    }
}
