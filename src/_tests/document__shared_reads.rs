//! Readers inside the library read cached objects where the cache keeps
//! them: a stream's dictionary looked up for its `/Subtype` is the cached
//! object itself, not a copy of its dictionary.
use super::*;

fn doc_with_a_form() -> PdfDocument {
    let form = "BT ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Length {} >>\nstream\n{form}\nendstream",
            form.len()
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).unwrap()
}

#[test]
fn test_a_cached_streams_dictionary_head_is_the_cached_object() {
    let doc = doc_with_a_form();
    let form = ObjectRef::new(4, 0);
    let cached = doc.load_object_shared(form).unwrap();
    let head = doc.stream_dictionary_head(form).expect("the form's head");
    match &head {
        StreamHead::Cached(o) => assert!(std::sync::Arc::ptr_eq(o, &cached), "a copy"),
        StreamHead::Read(_) => panic!("read from the file although cached"),
    }
    assert_eq!(head.dict().get("Subtype").and_then(|s| s.as_name()), Some("Form"));
    assert!(std::sync::Arc::ptr_eq(&cached, &doc.load_object_shared(form).unwrap()));
}
