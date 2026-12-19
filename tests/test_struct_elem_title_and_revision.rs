//! A structure element's title, revision and ID are read.
//!
//! Table 323: /T is the element's title, /R its revision number (0 when
//! absent), /ID its identifier. /T and /R were never read.

use pdf_oxide::structure::StructChild;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let content = "/P <</MCID 0>> BDC BT /F1 11 Tf 72 700 Td (Body) Tj ET EMC";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 5 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /StructParents 0 \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /StructTreeRoot /K [6 0 R] /ParentTree << /Nums [0 [7 0 R]] >> >>".to_string(),
        "<< /Type /StructElem /S /Sect /P 5 0 R /K [7 0 R] /T (Chapter One) /R 2 /ID (sect-1) >>"
            .to_string(),
        "<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K 0 >>".to_string(),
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
fn test_a_structure_elements_title_revision_and_id_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let tree = doc.structure_tree().unwrap().expect("a structure tree");
    let sect = &tree.root_elements[0];
    assert_eq!(sect.title.as_deref(), Some("Chapter One"));
    assert_eq!(sect.revision, 2);
    assert_eq!(sect.id.as_deref(), Some(&b"sect-1"[..]));
    let StructChild::StructElem(p) = &sect.children[0] else {
        panic!("the paragraph child");
    };
    assert_eq!(p.title, None);
    assert_eq!(p.revision, 0, "absent /R is 0");
}
