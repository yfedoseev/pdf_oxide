//! A wrapped list item whose bullet is a dingbat glyph drawn as its own run, with
//! the item's text indented well past the bullet (a hanging indent), keeps its
//! second line: the text's own left edge, not the bullet's, bounds the lines
//! that belong to the item.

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

const CMAP: &str = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
/CMapName /Adobe-Identity-UCS def /CMapType 2 def \
1 begincodespacerange <00> <FF> endcodespacerange \
1 beginbfchar <A7> <F0A7> endbfchar \
endcmap CMapName currentdict /CMap defineresource pop end end\n";

fn page() -> Vec<u8> {
    let items = [
        (
            "Share and spread the news of the harbour opening times with all of the crews",
            "and the keepers of the lighthouse",
        ),
        (
            "Keep the ferries of the harbour running in the event of a storm or high water",
            "or a sudden closing of the locks",
        ),
        (
            "Make sure the harbour can welcome more of the boats in a safe and calm way",
            "through the coming year",
        ),
    ];
    let mut c = String::from("BT /F1 12 Tf 72 740 Td (Objectives) Tj ET\n");
    let mut y = 715.0_f32;
    for (first, rest) in items {
        c.push_str(&format!("BT /F2 12 Tf 72 {y} Td (\\247) Tj ET\n"));
        c.push_str(&format!("BT /F1 12 Tf 90 {y} Td ({first}) Tj ET\n"));
        y -= 13.5;
        c.push_str(&format!("BT /F1 12 Tf 90 {y} Td ({rest}) Tj ET\n"));
        y -= 13.5;
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_vec(),
        // A Wingdings bullet: code 167 reads as the private-use U+F0A7.
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Wingdings-Regular /FirstChar 167 /LastChar 167 \
           /Widths [460] /ToUnicode 7 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{CMAP}endstream", CMAP.len()).into_bytes(),
    ])
}

#[test]
fn test_a_wrapped_dingbat_bullet_item_with_a_hanging_indent_keeps_its_second_line() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert_eq!(html.matches("<li").count(), 3, "html: three items: {html}");
    assert!(
        html.contains("of the crews and the keepers")
            || html.contains("of the crews\nand the keepers"),
        "html: the continuation stays in its item: {html}"
    );
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(
        md.contains("of the crews and the keepers"),
        "markdown: continuation in the item: {md}"
    );
}
