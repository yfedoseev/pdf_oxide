//! The circular-reference check walks a long chain of references.
//!
//! `check_for_circular_references` searched the object graph depth first by
//! calling itself once per reference followed, so a chain of objects each
//! referring to the next was as deep in the stack as it was long, and a long
//! enough chain ran the stack out. It now keeps its own stack.

use pdf_oxide::object::ObjectRef;
use pdf_oxide::PdfDocument;

/// Objects 1..=`len` where each is an array holding a reference to the next,
/// and the last refers back to object 1; the page tree is objects
/// `len + 1`..=`len + 3`.
fn chain(len: u32) -> Vec<u8> {
    let catalog = len + 1;
    let mut bodies: Vec<(u32, String)> = (1..=len)
        .map(|id| (id, format!("[{} 0 R]", if id == len { 1 } else { id + 1 })))
        .collect();
    bodies.push((catalog, format!("<< /Type /Catalog /Pages {} 0 R >>", len + 2)));
    bodies.push((len + 2, format!("<< /Type /Pages /Kids [{} 0 R] /Count 1 >>", len + 3)));
    bodies.push((
        len + 3,
        format!("<< /Type /Page /Parent {} 0 R /MediaBox [0 0 100 100] >>", len + 2),
    ));
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (id, body) in &bodies {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = pdf.len();
    let n = bodies.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root {catalog} 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

#[test]
fn test_a_long_reference_chain_is_checked_and_its_cycle_found() {
    let len = 30_000;
    let doc = PdfDocument::from_bytes(chain(len)).expect("open");
    let cycles = doc.check_for_circular_references();
    // The chain's back-edge, and the page tree's own `/Parent` edge.
    assert_eq!(
        cycles,
        [
            (ObjectRef::new(len, 0), ObjectRef::new(1, 0)),
            (ObjectRef::new(len + 3, 0), ObjectRef::new(len + 2, 0)),
        ]
    );
}
