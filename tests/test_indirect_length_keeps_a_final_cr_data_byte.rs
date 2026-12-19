//! A stream whose `/Length` is an indirect object keeps a final CR that is
//! part of its data.
//!
//! ISO 32000-1:2008 §7.3.8.1–7.3.8.2: `/Length` (which may be indirect)
//! counts the bytes from the line after `stream` to the last byte before the
//! end-of-line marker that precedes `endstream`; that marker is not data. A
//! producer that writes a bare LF before `endstream` after data ending in
//! 0x0D leaves the 0x0D as data. Read by scanning for `endstream` instead of
//! by the resolved `/Length`, it was taken for part of a CRLF and cut — the
//! last byte of a Flate stream's checksum, or of an AES block.

use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::PdfDocument;

/// A document whose object 4 is a stream of `data` with `/Length 5 0 R`,
/// framed `stream\n` … `\nendstream`.
fn document(data: &[u8]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let mut push = |pdf: &mut Vec<u8>, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    push(&mut pdf, b"<< /Type /Catalog /Pages 2 0 R >>");
    push(&mut pdf, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    push(
        &mut pdf,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>",
    );
    let mut stream = b"<< /Length 5 0 R >>\nstream\n".to_vec();
    stream.extend_from_slice(data);
    stream.extend_from_slice(b"\nendstream");
    push(&mut pdf, &stream);
    push(&mut pdf, data.len().to_string().as_bytes());
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len() + 1).as_bytes(),
    );
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

fn stream_data(pdf: Vec<u8>) -> Vec<u8> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    match doc.load_object(ObjectRef::new(4, 0)).unwrap() {
        Object::Stream { data, .. } => data.to_vec(),
        other => panic!("object 4 is not a stream: {other:?}"),
    }
}

#[test]
fn test_a_final_cr_before_a_bare_lf_is_data() {
    let data = b"0 0 m 10 10 l S\r".to_vec();
    assert_eq!(stream_data(document(&data)), data);
}

#[test]
fn test_a_final_crlf_inside_the_length_is_data() {
    // Both bytes are counted by /Length, so both are data; only the LF
    // after them is the end-of-line marker.
    let data = b"0 0 m 10 10 l S\r\n".to_vec();
    assert_eq!(stream_data(document(&data)), data);
}

#[test]
fn test_binary_data_ending_in_cr_keeps_every_byte() {
    let data: Vec<u8> = (0u8..=255).chain([0x0D]).collect();
    assert_eq!(stream_data(document(&data)), data);
}
