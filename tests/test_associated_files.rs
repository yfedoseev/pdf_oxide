//! A document's and a page's associated files are read with their
//! relationship.
//!
//! PDF 2.0 §14.13 (and PDF/A-3, ZUGFeRD and Factur-X before it): an /AF array
//! on the catalog or a page lists file specifications, each with an
//! /AFRelationship saying how the file relates to its owner (Source, Data,
//! Alternative, Supplement, …). Only the /EmbeddedFiles name tree was read, so
//! an invoice's XML attached by /AF alone, and the relationship of any file,
//! were out of reach.

use pdf_oxide::associated_files::AfOwner;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let invoice = "<Invoice>42</Invoice>";
    let notes = "page notes";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AF [4 0 R] >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /AF [6 0 R] >>".to_string(),
        "<< /Type /Filespec /F (factur-x.xml) /UF (factur-x.xml) /AFRelationship /Data \
         /Desc (Invoice data) /EF << /F 5 0 R >> >>"
            .to_string(),
        format!(
            "<< /Type /EmbeddedFile /Subtype /text#2Fxml /Length {} >>\nstream\n{invoice}\nendstream",
            invoice.len()
        ),
        "<< /Type /Filespec /F (notes.txt) /EF << /F 7 0 R >> >>".to_string(),
        format!(
            "<< /Type /EmbeddedFile /Length {} >>\nstream\n{notes}\nendstream",
            notes.len()
        ),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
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
fn test_the_documents_associated_files_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let files = doc.associated_files(AfOwner::Document).unwrap();
    assert_eq!(files.len(), 1);
    let f = &files[0];
    assert_eq!(f.name, "factur-x.xml");
    assert_eq!(f.relationship, "Data");
    assert_eq!(f.mime_type.as_deref(), Some("text/xml"));
    assert_eq!(f.description.as_deref(), Some("Invoice data"));
    assert_eq!(f.data, b"<Invoice>42</Invoice>");
}

#[test]
fn test_a_pages_associated_files_are_read_with_the_default_relationship() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let files = doc.associated_files(AfOwner::Page(0)).unwrap();
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].name, "notes.txt");
    assert_eq!(files[0].relationship, "Unspecified", "PDF 2.0 Table 43's default");
    assert_eq!(files[0].data, b"page notes");
}
