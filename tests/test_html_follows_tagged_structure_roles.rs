//! HTML reads a tagged page's headings and list items from its structure
//! tree, as markdown does.
//!
//! The structure roles (§14.8.4 standard structure types) were attached to
//! the page's runs only on the markdown path, so the HTML converter's role
//! handling never saw one: a heading set in body-size type came out as `# `
//! in markdown and as `<p>` in HTML, and a tagged list lost its `<ul>`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// One page: an /H1 set at the body size, a /P, and an /L of two /LI.
fn tagged_pdf() -> Vec<u8> {
    let content = b"BT /F1 11 Tf\n\
        /H1 <</MCID 0>> BDC 1 0 0 1 72 700 Tm (Results of the survey) Tj EMC\n\
        /P <</MCID 1>> BDC 1 0 0 1 72 680 Tm (The survey reached every household in the district.) Tj EMC\n\
        /LBody <</MCID 2>> BDC 1 0 0 1 90 660 Tm (Water supply) Tj EMC\n\
        /LBody <</MCID 3>> BDC 1 0 0 1 90 646 Tm (Road repairs) Tj EMC\n\
        ET\n";

    let mut buf: Vec<u8> = Vec::new();
    let mut off = vec![0usize; 16];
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
        "<< /Type /StructTreeRoot /K [7 0 R] /ParentTree 15 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /StructElem /S /Document /P 6 0 R /K [8 0 R 9 0 R 10 0 R] >>",
    );
    obj(&mut buf, &mut off, 8, "<< /Type /StructElem /S /H1 /P 7 0 R /Pg 3 0 R /K 0 >>");
    obj(&mut buf, &mut off, 9, "<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 1 >>");
    obj(
        &mut buf,
        &mut off,
        10,
        "<< /Type /StructElem /S /L /P 7 0 R /K [11 0 R 12 0 R] >>",
    );
    obj(&mut buf, &mut off, 11, "<< /Type /StructElem /S /LI /P 10 0 R /K [13 0 R] >>");
    obj(&mut buf, &mut off, 12, "<< /Type /StructElem /S /LI /P 10 0 R /K [14 0 R] >>");
    obj(
        &mut buf,
        &mut off,
        13,
        "<< /Type /StructElem /S /LBody /P 11 0 R /Pg 3 0 R /K 2 >>",
    );
    obj(
        &mut buf,
        &mut off,
        14,
        "<< /Type /StructElem /S /LBody /P 12 0 R /Pg 3 0 R /K 3 >>",
    );
    obj(&mut buf, &mut off, 15, "<< /Nums [0 [8 0 R 9 0 R 13 0 R 14 0 R]] >>");

    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 16\n0000000000 65535 f \n");
    for o in &off[1..16] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(b"trailer\n<< /Size 16 /Root 1 0 R >>\nstartxref\n");
    buf.extend_from_slice(format!("{xref}\n%%EOF\n").as_bytes());
    buf
}

#[test]
fn test_html_takes_headings_and_list_items_from_the_structure_tree() {
    let doc = PdfDocument::from_bytes(tagged_pdf()).expect("open");
    let options = ConversionOptions::default();
    let md = doc.to_markdown(0, &options).expect("markdown");
    assert!(md.contains("# Results of the survey"), "markdown reads the /H1:\n{md}");

    let html = doc.to_html(0, &options).expect("html");
    assert!(
        html.contains("<h1>Results of the survey</h1>"),
        "the /H1 is a heading in HTML too:\n{html}"
    );
    assert!(html.contains("<li>Water supply</li>"), "the /LI is a list item:\n{html}");
}
