//! An object read once keeps that answer for the life of the document. A
//! signature field that points at a missing object sends the reader through
//! its object-stream recovery, which scans the file for `N 0 obj ... /ObjStm`;
//! a damaged file can hold a second `1 0 obj`, an object stream, beside the
//! catalog the table lists as object 1. Reading that candidate must not
//! replace the catalog already read, or the next call sees another catalog.

use pdf_oxide::PdfDocument;

/// A one-page file whose catalog (object 1) has a form with one field, object
/// 4, which is not in the file; after the cross-reference table a second
/// object numbered 1 is an object stream.
fn catalog_beside_a_second_object_one() -> Vec<u8> {
    let mut pdf = b"%PDF-1.5\n".to_vec();
    let mut offsets = Vec::new();
    let mut add = |pdf: &mut Vec<u8>, body: &str| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(body.as_bytes());
    };
    add(
        &mut pdf,
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /SigFlags 3 >> >>\nendobj\n",
    );
    add(&mut pdf, "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    add(
        &mut pdf,
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>\nendobj\n",
    );
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    // A second object 1, an object stream holding one object, written after
    // the end of the file the table describes.
    let objects = "9 0 null";
    pdf.extend_from_slice(
        format!(
            "1 0 obj\n<< /Type /ObjStm /N 1 /First 4 /Length {} >>\nstream\n{objects}\nendstream\nendobj\n",
            objects.len()
        )
        .as_bytes(),
    );
    pdf
}

fn is_catalog(doc: &PdfDocument) -> bool {
    doc.catalog()
        .ok()
        .and_then(|c| {
            c.as_dict()
                .and_then(|d| d.get("Type").and_then(|t| t.as_name().map(str::to_owned)))
        })
        .as_deref()
        == Some("Catalog")
}

#[test]
fn test_the_catalog_is_the_catalog_after_reading_a_field_that_is_missing() {
    let doc = PdfDocument::from_bytes(catalog_beside_a_second_object_one()).expect("opens");
    assert!(is_catalog(&doc), "the catalog before the field is read");
    // Reading the missing field object runs the recovery sweep.
    let _ = doc.load_object(pdf_oxide::object::ObjectRef::new(4, 0));
    assert!(is_catalog(&doc), "the catalog after the recovery sweep");
}

#[cfg(feature = "signatures")]
#[test]
fn test_enumerating_signatures_twice_answers_the_same() {
    let doc = PdfDocument::from_bytes(catalog_beside_a_second_object_one()).expect("opens");
    let first = format!("{:?}", pdf_oxide::signatures::enumerate_signatures(&doc));
    let second = format!("{:?}", pdf_oxide::signatures::enumerate_signatures(&doc));
    assert_eq!(first, second);
    assert!(is_catalog(&doc));
}
