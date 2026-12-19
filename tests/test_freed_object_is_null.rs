//! An object an incremental update frees is the null object.
//!
//! A free cross-reference entry holds the generation the object number
//! takes next (ISO 32000-1 §7.5.4), and a reference to an object that is not
//! defined is a reference to the null object (§7.3.10). The reader treated
//! every free entry as a possibly corrupt table and scanned the file for the
//! object's body — which an incremental update leaves in place — so an
//! object the update deleted came back.

use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::PdfDocument;

/// Revision 1 draws page contents from object 4; revision 2 frees object 4
/// with next generation `next_gen` and draws from object 6.
fn two_revisions(next_gen: u16) -> Vec<u8> {
    let old = "BT /F1 12 Tf 72 700 Td (OLD CONTENT) Tj ET";
    let new = "BT /F1 12 Tf 72 700 Td (NEW CONTENT) Tj ET";
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut off = [0usize; 7];
    let obj = |pdf: &mut Vec<u8>, id: usize, body: String| -> usize {
        let at = pdf.len();
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
        at
    };
    off[1] = obj(&mut pdf, 1, "<< /Type /Catalog /Pages 2 0 R >>".into());
    off[2] = obj(&mut pdf, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into());
    off[3] = obj(
        &mut pdf,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .into(),
    );
    off[4] = obj(
        &mut pdf,
        4,
        format!("<< /Length {} >>\nstream\n{old}\nendstream", old.len() + 1),
    );
    off[5] = obj(
        &mut pdf,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
    );
    let xref1 = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for id in 1..=5 {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref1}\n%%EOF\n").as_bytes(),
    );
    // Revision 2: the page draws object 6; object 4 is freed.
    off[3] = obj(
        &mut pdf,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .into(),
    );
    off[6] = obj(
        &mut pdf,
        6,
        format!("<< /Length {} >>\nstream\n{new}\nendstream", new.len() + 1),
    );
    let xref2 = pdf.len();
    pdf.extend_from_slice(
        format!(
            "xref\n0 1\n0000000000 65535 f \n3 2\n{:010} 00000 n \n0000000000 {next_gen:05} f \n\
             6 1\n{:010} 00000 n \n",
            off[3], off[6]
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R /Prev {xref1} >>\nstartxref\n{xref2}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

#[test]
fn test_an_object_freed_for_good_is_null() {
    let doc = PdfDocument::from_bytes(two_revisions(65535)).expect("open");
    assert!(matches!(doc.load_object(ObjectRef::new(4, 0)), Ok(Object::Null)));
    assert!(doc.extract_text(0).expect("text").contains("NEW CONTENT"));
}

#[test]
fn test_an_object_freed_to_a_later_generation_is_null() {
    // Deleting generation 0 frees the number with next generation 1.
    let doc = PdfDocument::from_bytes(two_revisions(1)).expect("open");
    assert!(matches!(doc.load_object(ObjectRef::new(4, 0)), Ok(Object::Null)));
}
