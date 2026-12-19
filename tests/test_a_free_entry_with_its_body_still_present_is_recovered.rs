//! A free cross-reference entry whose object body is still in the file, in a
//! file with one revision, reads back that body — a recovery documented in
//! `docs/spec-deviations.md`.
//!
//! ISO 32000-1 §7.5.4: a free entry holds the generation the object number
//! takes next; §7.3.10: a reference to an object that is not defined is the
//! null object. In a single-revision file whose only table marks object 5
//! free while `5 0 obj` is present, the entry may be damage (§7.5.6 lets a
//! reader reconstruct) or a deletion. The library reads it as damage and
//! recovers the body; an object an incremental update frees is null
//! (`test_freed_object_is_null`).

use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut off = [0usize; 6];
    let mut obj = |pdf: &mut Vec<u8>, id: usize, body: &str| {
        off[id] = pdf.len();
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    obj(&mut pdf, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut pdf, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(&mut pdf, 3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>");
    obj(&mut pdf, 4, "<< /Kind /Kept >>");
    obj(&mut pdf, 5, "<< /Kind /Freed >>");
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for id in 1..=4 {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(b"0000000000 00001 f \n");
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_free_entry_with_its_body_still_present_is_recovered() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let got = doc.load_object(ObjectRef::new(5, 0)).expect("object 5");
    let kind = match &got {
        Object::Dictionary(d) => d.get("Kind").cloned(),
        _ => None,
    };
    assert!(matches!(kind, Some(Object::Name(ref n)) if n == "Freed"), "{got:?}");
}
