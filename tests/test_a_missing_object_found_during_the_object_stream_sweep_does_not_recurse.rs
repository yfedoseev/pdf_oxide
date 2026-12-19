//! An object missing from the cross-reference table, named while the object
//! streams are being swept for another missing object, does not start the
//! sweep again.
//!
//! An object the table does not list is looked for in the file's object
//! streams before it is read as null (ISO 32000-1:2008 §7.3.10, §7.5.7).
//! Loading an object stream there resolves its dictionary, and an indirect
//! `/Length` naming another missing object started the sweep again from
//! inside itself, without end, until the stack overflowed.
//!
//! The file: the catalog's `/Pages` is not in the table or the file, and the
//! one object stream's `/Length` names an object that is not either.

use pdf_oxide::PdfDocument;

#[test]
fn test_a_missing_object_found_during_the_object_stream_sweep_does_not_recurse() {
    let objstm_data = b"9 0 << /Type /Font >>";
    let objects: [Vec<u8>; 2] = [
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        [
            b"<< /Type /ObjStm /N 1 /First 4 /Length 7 0 R >>\nstream\n".to_vec(),
            objstm_data.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];
    let numbers = [1u32, 5];
    let mut pdf = b"%PDF-1.5\n".to_vec();
    let mut off = Vec::new();
    for (num, body) in numbers.iter().zip(&objects) {
        off.push(pdf.len());
        pdf.extend_from_slice(format!("{num} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 2\n0000000000 65535 f \n");
    pdf.extend_from_slice(format!("{:010} 00000 n \n", off[0]).as_bytes());
    pdf.extend_from_slice(b"5 1\n");
    pdf.extend_from_slice(format!("{:010} 00000 n \n", off[1]).as_bytes());
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    // The page tree is missing; what matters is that this returns at all.
    let _ = doc.page_count();
}
