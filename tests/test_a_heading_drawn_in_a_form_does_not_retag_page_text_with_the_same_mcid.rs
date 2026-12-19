//! A marked-content identifier is scoped to the content stream it is drawn in
//! (ISO 32000-1:2008 §14.7.4.2), and a marked-content reference names that
//! stream with `/Stm` (§14.7.4.3, Table 324). A heading drawn in a Form
//! XObject with MCID 0 does not make the page's own MCID 0 a heading.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let page_content = "/P <</MCID 0>> BDC BT /F1 10 Tf 72 700 Td (Plain note text) Tj ET EMC\n\
                        /P <</MCID 1>> BDC BT /F1 10 Tf 72 680 Td (Second note line) Tj ET EMC\n\
                        q 1 0 0 1 0 0 cm /Banner Do Q";
    let form_content = "/H1 <</MCID 0>> BDC BT /F2 16 Tf 72 740 Td (Section Banner) Tj ET EMC";
    let objects = [
        // 1 catalog, 2 pages, 3 page, 4 page content, 5 font, 6 bold font,
        // 7 form, 8 struct tree root, 9 document, 10 H1, 11 P, 12 P,
        // 13 parent tree
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 8 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /StructParents 0 \
         /Resources << /Font << /F1 5 0 R >> /XObject << /Banner 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{page_content}\nendstream", page_content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] /StructParents 1 \
             /Resources << /Font << /F2 6 0 R >> >> /Length {} >>\nstream\n{form_content}\nendstream",
            form_content.len()
        ),
        "<< /Type /StructTreeRoot /K [9 0 R] /ParentTree 13 0 R /ParentTreeNextKey 2 >>".to_string(),
        "<< /Type /StructElem /S /Document /P 8 0 R /K [10 0 R 11 0 R 12 0 R] >>".to_string(),
        "<< /Type /StructElem /S /H1 /P 9 0 R /Pg 3 0 R \
         /K << /Type /MCR /Pg 3 0 R /Stm 7 0 R /MCID 0 >> >>"
            .to_string(),
        "<< /Type /StructElem /S /P /P 9 0 R /Pg 3 0 R /K 0 >>".to_string(),
        "<< /Type /StructElem /S /P /P 9 0 R /Pg 3 0 R /K 1 >>".to_string(),
        "<< /Nums [0 [11 0 R 12 0 R] 1 [10 0 R]] >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_heading_drawn_in_a_form_does_not_retag_page_text_with_the_same_mcid() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = ConversionOptions::default();
    let md = doc.to_markdown(0, &opts).unwrap();
    assert!(md.contains("# Section Banner"), "the form's text is the heading: {md:?}");
    assert!(!md.contains("# Plain note text"), "the page's /P took the heading: {md:?}");
    let html = doc.to_html(0, &opts).unwrap();
    assert!(!html.contains("<h1>Plain note text"), "{html}");
}
