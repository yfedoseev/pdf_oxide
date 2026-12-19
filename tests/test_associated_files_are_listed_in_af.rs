//! An embedded file saved with an `/AFRelationship` is listed in the
//! catalog's `/AF` array.
//!
//! PDF 2.0 §14.13 associates a file with the document through an `/AF` array
//! of file specifications on the catalog; `/AFRelationship` on the file
//! specification says how. The writer set the relationship and never wrote the
//! array, so the file was associated with nothing, and PDF/A-3 validators
//! reject such output.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::Object;
use pdf_oxide::writer::{AFRelationship, EmbeddedFile};
use pdf_oxide::PdfDocument;

fn one_page() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// The file specifications the saved catalog's `/AF` lists, by `/F` name.
fn af_names(bytes: Vec<u8>) -> Vec<String> {
    let doc = PdfDocument::from_bytes(bytes).expect("re-open");
    let catalog = doc.catalog().expect("catalog");
    let Some(af) = catalog.as_dict().and_then(|d| d.get("AF")).cloned() else {
        return Vec::new();
    };
    let af = match af {
        Object::Reference(r) => doc.load_object(r).expect("AF"),
        other => other,
    };
    af.as_array()
        .expect("AF is an array")
        .iter()
        .map(|spec| {
            let spec = match spec {
                Object::Reference(r) => doc.load_object(*r).expect("filespec"),
                other => other.clone(),
            };
            let name = spec.as_dict().and_then(|d| d.get("F")).cloned();
            match name {
                Some(Object::String(s)) => String::from_utf8_lossy(&s).into_owned(),
                other => format!("{other:?}"),
            }
        })
        .collect()
}

#[test]
fn test_a_file_with_a_relationship_is_listed_in_the_catalog_af() {
    let mut editor = DocumentEditor::from_bytes(one_page()).expect("open");
    editor
        .embed_file_with_options(
            EmbeddedFile::new("invoice.xml", b"<invoice/>".to_vec())
                .with_af_relationship(AFRelationship::Data),
        )
        .expect("embed");
    // **The control.** A file with no relationship is not associated.
    editor
        .embed_file("notes.txt", b"plain".to_vec())
        .expect("embed");
    let names = af_names(editor.save_to_bytes().expect("save"));
    assert_eq!(names, ["invoice.xml"]);
}

/// The PDF/A-3 errors that name the `/AF` association.
fn af_errors(bytes: Vec<u8>) -> Vec<String> {
    use pdf_oxide::compliance::{PdfALevel, PdfAValidator};
    let doc = PdfDocument::from_bytes(bytes).expect("re-open");
    PdfAValidator::new()
        .validate(&doc, PdfALevel::A3b)
        .expect("validate")
        .errors
        .into_iter()
        .map(|e| e.message)
        .filter(|m| m.contains("/AF"))
        .collect()
}

#[test]
fn test_pdfa3_validation_requires_the_af_association() {
    // ISO 19005-3 §6.8: each embedded file shall be associated through /AF.
    let mut editor = DocumentEditor::from_bytes(one_page()).expect("open");
    editor
        .embed_file_with_options(
            EmbeddedFile::new("invoice.xml", b"<invoice/>".to_vec())
                .with_af_relationship(AFRelationship::Data),
        )
        .expect("embed");
    let saved = editor.save_to_bytes().expect("save");
    assert_eq!(af_errors(saved.clone()), Vec::<String>::new());

    // The same file with the catalog's /AF removed is not associated.
    let start = saved
        .windows(5)
        .position(|w| w == b"/AF [")
        .expect("an /AF array");
    let end = start
        + saved[start..]
            .iter()
            .position(|&b| b == b']')
            .expect("array end")
        + 1;
    let mut unanchored = saved.clone();
    unanchored[start..end].fill(b' ');
    let errors = af_errors(unanchored);
    assert_eq!(errors.len(), 1, "{errors:?}");
}
