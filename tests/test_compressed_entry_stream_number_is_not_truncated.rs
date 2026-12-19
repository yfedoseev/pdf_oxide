//! A compressed cross-reference entry naming an object stream number past
//! the object-number range is refused, not truncated.
//!
//! §7.5.8.3, Table 18: a type 2 entry's second field is "the object number of
//! the object stream in which this object is stored". Object numbers fit in 32
//! bits; the field is read wider and was cut to 32 bits, so a value of 2^32 + 7
//! loaded the object from object stream 7, which never held it.

use pdf_oxide::object::ObjectRef;
use pdf_oxide::PdfDocument;

/// Objects 1–3 are the page tree; 7 is an object stream holding objects 10
/// (`(inside)`) and 11 (`(other)`); object 11's xref entry names stream
/// 2^32 + 7, index 1.
fn document() -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = std::collections::BTreeMap::new();
    let mut put = |pdf: &mut Vec<u8>, id: u32, body: &[u8]| {
        offsets.insert(id, pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    put(&mut pdf, 1, b"<< /Type /Catalog /Pages 2 0 R >>");
    put(&mut pdf, 2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    put(&mut pdf, 3, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>");
    let objstm_body = b"10 0 11 8 (inside)(other)";
    let header_len = "10 0 11 8 ".len();
    put(
        &mut pdf,
        7,
        &[
            format!(
                "<< /Type /ObjStm /N 2 /First {header_len} /Length {} >>\nstream\n",
                objstm_body.len()
            )
            .into_bytes(),
            objstm_body.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
    );

    // Cross-reference stream, object 12: /W [1 8 2].
    let xref_offset = pdf.len();
    let mut rows = Vec::new();
    let mut row = |t: u8, f2: u64, f3: u16| {
        rows.push(t);
        rows.extend_from_slice(&f2.to_be_bytes());
        rows.extend_from_slice(&f3.to_be_bytes());
    };
    for id in 0..=12u32 {
        match id {
            10 => row(2, 7, 0),
            11 => row(2, (1u64 << 32) + 7, 1),
            12 => row(1, xref_offset as u64, 0),
            _ => match offsets.get(&id) {
                Some(&off) => row(1, off as u64, 0),
                None => row(0, 0, if id == 0 { 65535 } else { 0 }),
            },
        }
    }
    pdf.extend_from_slice(
        format!(
            "12 0 obj\n<< /Type /XRef /Size 13 /W [1 8 2] /Root 1 0 R /Length {} >>\nstream\n",
            rows.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&rows);
    pdf.extend_from_slice(
        format!("\nendstream\nendobj\nstartxref\n{xref_offset}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_an_object_stream_number_past_32_bits_is_not_cut_down() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    // **The control.** Object 10 is in object stream 7.
    let inside = doc.load_object(ObjectRef::new(10, 0)).expect("object 10");
    assert!(matches!(inside, pdf_oxide::object::Object::String(ref s) if s == b"inside"));
    // Object 11 names a stream number no object can have; it is not read
    // from stream 7, where the truncated number points.
    let wrong = doc.load_object(ObjectRef::new(11, 0));
    assert!(
        !matches!(wrong, Ok(pdf_oxide::object::Object::String(_))),
        "object 11 was read from object stream 7: {wrong:?}"
    );
}
