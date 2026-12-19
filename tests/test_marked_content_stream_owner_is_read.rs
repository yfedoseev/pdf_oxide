//! A marked-content reference's stream owner is read.
//!
//! ISO 32000-1 §14.7.4.3, Table 324: a marked-content reference whose MCID
//! lives in another content stream names it with `/Stm`, and `/StmOwn`
//! names the object owning that stream, such as the annotation an
//! appearance stream belongs to. `/StmOwn` was ignored, so marked content
//! inside an annotation's appearance could not be attributed to the
//! annotation.

use pdf_oxide::object::ObjectRef;
use pdf_oxide::structure::{McidScope, StructChild};
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let appearance = "/Tx BMC BT /Helv 10 Tf 2 4 Td (Signed) Tj ET EMC";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 7 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] \
         /StructParents 0 >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /Rect [10 10 110 30] \
         /AP << /N 5 0 R >> /StructParent 1 >>"
            .to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 100 20] /Length {} >>\nstream\n\
             {appearance}\nendstream",
            appearance.len()
        ),
        "<< /Type /StructElem /S /Form /P 7 0 R /Pg 3 0 R \
         /K [<< /Type /MCR /Pg 3 0 R /MCID 0 /Stm 5 0 R /StmOwn 4 0 R >>] >>"
            .to_string(),
        "<< /Type /StructTreeRoot /K [6 0 R] >>".to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_an_appearance_streams_marked_content_names_its_annotation() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let tree = doc.structure_tree().unwrap().expect("no structure tree");
    let form = &tree.root_elements[0];
    let Some(StructChild::MarkedContentRef { scope, .. }) = form.children.first() else {
        panic!("no marked-content reference: {:?}", form.children);
    };
    let appearance = ObjectRef::new(5, 0);
    assert_eq!(*scope, McidScope::Form(appearance));
    assert_eq!(
        tree.stream_owners.get(&appearance),
        Some(&ObjectRef::new(4, 0)),
        "/StmOwn was not read"
    );
}
