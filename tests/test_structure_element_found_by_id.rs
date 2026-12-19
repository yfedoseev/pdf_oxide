//! A structure element is found by its identifier through the `/IDTree`.
//!
//! ISO 32000-1 Table 322: when structure elements carry `/ID`, the structure
//! tree root's `/IDTree` name tree maps each identifier to its element. It was
//! never read, so an element named by a structure-targeted destination or
//! link could not be resolved.

mod common;

use pdf_oxide::structure::StructType;
use pdf_oxide::PdfDocument;

fn tagged_pdf() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 8];
    common::obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 5 0 R >>",
    );
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /StructParents 0 >>",
    );
    common::stream(&mut buf, &mut off, 4, b"");
    common::obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /StructTreeRoot /K [6 0 R 7 0 R] /IDTree << /Names [(sec-intro) 6 0 R (sec-method) 7 0 R] >> >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /StructElem /S /Sect /P 5 0 R /ID (sec-intro) /T (Introduction) /Pg 3 0 R >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /StructElem /S /Sect /P 5 0 R /ID (sec-method) /T (Method) /Pg 3 0 R >>",
    );
    common::write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_structure_element_is_found_by_its_id() {
    let doc = PdfDocument::from_bytes(tagged_pdf()).unwrap();
    let elem = doc
        .structure_element_by_id(b"sec-method")
        .unwrap()
        .expect("found");
    assert_eq!(elem.struct_type, StructType::Sect);
    assert_eq!(elem.title.as_deref(), Some("Method"));
    assert_eq!(elem.id.as_deref(), Some(&b"sec-method"[..]));
}

#[test]
fn test_an_unknown_id_finds_nothing() {
    let doc = PdfDocument::from_bytes(tagged_pdf()).unwrap();
    assert!(doc
        .structure_element_by_id(b"no-such-id")
        .unwrap()
        .is_none());
}
