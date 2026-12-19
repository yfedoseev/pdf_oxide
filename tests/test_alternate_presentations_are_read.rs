//! A document's alternate presentations (slide shows) are read.
//!
//! ISO 32000-1 §13.5, Table 297: the name dictionary's
//! `/AlternatePresentations` tree maps names to slide show dictionaries
//! (`/Type /SlideShow /Subtype /Embedded`) whose `/Resources` name tree
//! holds the presentation's files and whose `/StartResource` names the one
//! to start from. Only the tree's key was known; nothing read it.

mod common;

use pdf_oxide::PdfDocument;

fn pdf(names: &str) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 9];
    common::obj(&mut buf, &mut off, 1, &format!("<< /Type /Catalog /Pages 2 0 R {names} >>"));
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    common::stream(&mut buf, &mut off, 4, b"");
    common::obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /SlideShow /Subtype /Embedded \
         /Resources << /Names [(root.svg) 6 0 R (slide1.jpg) 8 0 R] >> \
         /StartResource (root.svg) >>",
    );
    common::obj(&mut buf, &mut off, 6, "<< /Type /Filespec /F (root.svg) /EF << /F 7 0 R >> >>");
    common::stream(&mut buf, &mut off, 7, b"svg-bytes");
    common::obj(&mut buf, &mut off, 8, "<< /Type /Filespec /F (slide1.jpg) >>");
    common::write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_slide_show_and_its_start_resource_are_read() {
    let doc = PdfDocument::from_bytes(pdf(
        "/Names << /AlternatePresentations << /Names [(Show) 5 0 R] >> >>",
    ))
    .unwrap();
    let shows = doc.alternate_presentations().unwrap();
    assert_eq!(shows.len(), 1);
    let show = &shows[0];
    assert_eq!(show.name, "Show");
    assert_eq!(show.start_resource, "root.svg");
    assert_eq!(show.resources, vec!["root.svg".to_string(), "slide1.jpg".to_string()]);
    assert_eq!(show.start_file_name.as_deref(), Some("root.svg"));
    assert_eq!(show.start_data.as_deref(), Some(&b"svg-bytes"[..]));
}

/// The start resource's file name is untrusted: it comes back as a bare
/// file name, never a path.
#[test]
fn test_start_file_name_is_a_safe_file_name() {
    let pdf = String::from_utf8_lossy(&pdf(
        "/Names << /AlternatePresentations << /Names [(Show) 5 0 R] >> >>",
    ))
    .replace("/F (root.svg) /EF", "/F (../a.svg) /EF"); // same length: offsets hold
    let doc = PdfDocument::from_bytes(pdf.into_bytes()).unwrap();
    let shows = doc.alternate_presentations().unwrap();
    let name = shows[0].start_file_name.clone().unwrap();
    assert_eq!(name, "a.svg");
}

/// **The control.** A catalog without the tree has no presentations.
#[test]
fn test_a_document_without_alternate_presentations_has_none() {
    let doc = PdfDocument::from_bytes(pdf("")).unwrap();
    assert!(doc.alternate_presentations().unwrap().is_empty());
}

/// An entry that is not an embedded slide show is left out.
#[test]
fn test_an_entry_that_is_not_a_slide_show_is_left_out() {
    let doc = PdfDocument::from_bytes(pdf(
        "/Names << /AlternatePresentations << /Names [(Other) 8 0 R] >> >>",
    ))
    .unwrap();
    assert!(doc.alternate_presentations().unwrap().is_empty());
}
