//! A form field reached twice through `/Kids` is read once.
//!
//! The field tree (ISO 32000-1:2008 §12.7.3.1) is a tree, but a file may name
//! one field twice in a `/Kids` array, or name a field as its own kid. Reading
//! the fields followed every name, with only a depth cap, so a field listing
//! itself twice made a number of calls doubling at every level of that cap.

use pdf_oxide::extractors::forms::FormExtractor;
use pdf_oxide::PdfDocument;

/// A form whose field `a` lists itself twice as its kid, beside a text field.
fn document() -> Vec<u8> {
    let objs: Vec<&str> = vec![
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R 6 0 R] >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [6 0 R] >>",
        "<< >>",
        "<< /T (a) /Kids [5 0 R 5 0 R] >>",
        "<< /FT /Tx /T (name) /V (x) /Rect [10 10 90 30] /Type /Annot /Subtype /Widget /P 3 0 R >>",
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_a_field_that_lists_itself_twice_is_read_once() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let doc = PdfDocument::from_bytes(document()).expect("open");
        let names: Vec<String> = FormExtractor::extract_fields(&doc)
            .expect("fields")
            .into_iter()
            .map(|f| f.full_name)
            .collect();
        let _ = tx.send(names);
    });
    let names = rx
        .recv_timeout(std::time::Duration::from_secs(20))
        .expect("reading the fields finishes");
    assert_eq!(names.iter().filter(|n| n.ends_with("name")).count(), 1, "{names:?}");
    assert_eq!(names.iter().filter(|n| n.as_str() == "a").count(), 1, "{names:?}");
}

/// A form whose field holds, inline, a kid naming the field's own indirect
/// `/Kids` array (object 7) again.
fn document_with_an_inline_kid_naming_its_parents_array() -> Vec<u8> {
    let objs: Vec<&str> = vec![
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>",
        "<< >>",
        "<< /T (a) /Kids 7 0 R >>",
        "<< >>",
        "[<< /T (b) /Kids 7 0 R >> << /T (c) /Kids 7 0 R >>]",
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_an_inline_kid_naming_its_parents_array_again_is_read_once() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let doc = PdfDocument::from_bytes(document_with_an_inline_kid_naming_its_parents_array())
            .expect("open");
        let names: Vec<String> = FormExtractor::extract_fields(&doc)
            .expect("fields")
            .into_iter()
            .map(|f| f.full_name)
            .collect();
        let _ = tx.send(names);
    });
    let names = rx
        .recv_timeout(std::time::Duration::from_secs(20))
        .expect("reading the fields finishes");
    for field in ["a", "a.b", "a.c"] {
        assert_eq!(
            names.iter().filter(|n| n.as_str() == field).count(),
            1,
            "{field} is read once: {names:?}"
        );
    }
}

/// A form whose /Fields lists a terminal field before its parent, which
/// also lists it among its kids.
fn document_listing_a_child_before_its_parent() -> Vec<u8> {
    let objs: Vec<&str> = vec![
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R 5 0 R] >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [6 0 R] >>",
        "<< >>",
        "<< /T (parent) /FT /Tx /Kids [6 0 R] >>",
        "<< /T (child) /Parent 5 0 R /V (x) /Rect [10 10 90 30] /Type /Annot /Subtype /Widget \
         /P 3 0 R >>",
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_a_field_listed_beside_its_parent_keeps_its_full_name_and_inherited_type() {
    let doc = PdfDocument::from_bytes(document_listing_a_child_before_its_parent()).expect("open");
    let fields = FormExtractor::extract_fields(&doc).expect("fields");
    let child: Vec<_> = fields
        .iter()
        .filter(|f| f.full_name.ends_with("child"))
        .collect();
    assert_eq!(
        child.len(),
        1,
        "the child is read once: {:?}",
        fields.iter().map(|f| &f.full_name).collect::<Vec<_>>()
    );
    assert_eq!(child[0].full_name, "parent.child", "the child keeps its full name");
    assert!(
        matches!(child[0].field_type, pdf_oxide::extractors::FieldType::Text),
        "the child keeps the type it inherits: {:?}",
        child[0].field_type
    );
}
