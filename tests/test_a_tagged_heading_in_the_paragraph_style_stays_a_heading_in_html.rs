//! A tagged heading set in the size, weight and face of the page's
//! paragraphs is a heading on every surface: the structure tree decides
//! (ISO 32000-1:2008 §14.8.4.3.2), and the paragraph-style rule that makes
//! such an untagged line body text does not demote it. Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// One page: an /H3 at the body's size and face, then a /P of two lines.
fn tagged_pdf() -> Vec<u8> {
    let content = b"BT /F1 11 Tf\n\
        /H3 <</MCID 0>> BDC 1 0 0 1 72 700 Tm (Results of the survey) Tj EMC\n\
        /P <</MCID 1>> BDC 1 0 0 1 72 676 Tm (The survey reached every household along the river and the) Tj \
        1 0 0 1 72 662.8 Tm (harbour, and each one kept a ledger of the tides for a year.) Tj EMC\n\
        ET\n";
    let mut buf: Vec<u8> = Vec::new();
    let mut off = vec![0usize; 11];
    let obj = |buf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: &str| {
        off[id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    buf.extend_from_slice(b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /StructParents 0 >>",
    );
    off[4] = buf.len();
    buf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    buf.extend_from_slice(content);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /StructTreeRoot /K [7 0 R] /ParentTree 10 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /StructElem /S /Document /P 6 0 R /K [8 0 R 9 0 R] >>",
    );
    obj(&mut buf, &mut off, 8, "<< /Type /StructElem /S /H3 /P 7 0 R /Pg 3 0 R /K 0 >>");
    obj(&mut buf, &mut off, 9, "<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 1 >>");
    obj(&mut buf, &mut off, 10, "<< /Nums [0 [8 0 R 9 0 R]] >>");
    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 11\n0000000000 65535 f \n");
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size 11 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

#[test]
fn test_a_tagged_heading_in_the_paragraph_style_stays_a_heading_in_html() {
    let doc = PdfDocument::from_bytes(tagged_pdf()).expect("open");
    let options = ConversionOptions::default();
    let md = doc.to_markdown(0, &options).expect("markdown");
    assert!(md.contains("### Results of the survey"), "markdown: {md}");
    let html = doc.to_html(0, &options).expect("html");
    assert!(
        html.lines()
            .any(|l| l.contains("<h3") && l.contains("Results of the survey")),
        "html: {html}"
    );
}
