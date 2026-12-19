//! A chain of role-map entries is followed to the standard type.
//!
//! §14.7.3 NOTE 2: a reader "should follow the chain of associations until it
//! either finds a structure type it recognizes or returns to one it has
//! already encountered". The role map was consulted once, so `/Chap` →
//! `/Section` → `/H1` stopped at `/Section`, a type nothing recognises, and a
//! chapter heading was read as plain text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn tagged() -> Vec<u8> {
    let content = "/Chap <</MCID 0>> BDC BT /F1 18 Tf 72 700 Td (Chapter One) Tj ET EMC\n\
                   /P <</MCID 1>> BDC BT /F1 11 Tf 72 670 Td (Body text of the chapter.) Tj ET EMC";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 5 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /StructParents 0 \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /StructTreeRoot /K [6 0 R] /RoleMap << /Chap /Section /Section /H1 >> \
         /ParentTree << /Nums [0 [7 0 R 8 0 R]] >> >>"
            .to_string(),
        "<< /Type /StructElem /S /Document /P 5 0 R /K [7 0 R 8 0 R] >>".to_string(),
        "<< /Type /StructElem /S /Chap /P 6 0 R /Pg 3 0 R /K 0 >>".to_string(),
        "<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K 1 >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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
fn test_a_two_step_role_map_reaches_the_heading() {
    let doc = PdfDocument::from_bytes(tagged()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let line = md
        .lines()
        .find(|l| l.contains("Chapter One"))
        .expect("heading text");
    assert!(line.starts_with("# "), "the chained role did not reach /H1: {md:?}");
}
