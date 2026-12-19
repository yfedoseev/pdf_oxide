//! The files any object's `/AF` array associates with it are readable.
//!
//! PDF 2.0 §14.13: besides the document and its pages, a form XObject, an
//! annotation, a structure element and a marked-content property list may
//! carry an `/AF` array of associated files. Only the catalog's and the
//! pages' arrays were read.

use pdf_oxide::associated_files::AfOwner;
use pdf_oxide::object::ObjectRef;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let data = "a,b\n1,2\n";
    let form = "q Q";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 8 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Annots [4 0 R] \
         /Resources << /XObject << /Fm0 5 0 R >> >> >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Square /Rect [0 0 10 10] /AF [6 0 R] >>".to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /AF [6 0 R] /Length {} >>\n\
             stream\n{form}\nendstream",
            form.len()
        ),
        "<< /Type /Filespec /F (data.csv) /UF (data.csv) /AFRelationship /Data \
         /EF << /F 7 0 R >> >>"
            .to_string(),
        format!(
            "<< /Type /EmbeddedFile /Subtype /text#2Fcsv /Length {} >>\nstream\n{data}\nendstream",
            data.len()
        ),
        "<< /Type /StructTreeRoot /K [9 0 R] >>".to_string(),
        "<< /Type /StructElem /S /Table /P 8 0 R /AF [6 0 R] >>".to_string(),
    ];
    let mut out = b"%PDF-2.0\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_annotation_xobject_and_structure_element_files_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    for (owner, what) in [
        (4, "annotation"),
        (5, "form XObject"),
        (9, "structure element"),
    ] {
        let files = doc
            .associated_files(AfOwner::Object(ObjectRef::new(owner, 0)))
            .unwrap();
        assert_eq!(files.len(), 1, "the {what}'s /AF was not read");
        assert_eq!(files[0].name, "data.csv");
        assert_eq!(files[0].relationship, "Data");
        assert_eq!(files[0].mime_type.as_deref(), Some("text/csv"));
        assert_eq!(files[0].data, b"a,b\n1,2\n");
    }
    // **The control.** An object without /AF has none.
    assert!(doc
        .associated_files(AfOwner::Object(ObjectRef::new(8, 0)))
        .unwrap()
        .is_empty());
}
