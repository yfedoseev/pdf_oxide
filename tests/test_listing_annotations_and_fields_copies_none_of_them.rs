//! A list of a page's annotations or a form's fields reads each object where
//! the object cache holds it: a page of many copies no more of them than a
//! page of few.

#![cfg(feature = "test-support")]

mod common;

use common::raw_pdf::{one_page, raw_pdf, HELVETICA};
use pdf_oxide::extractors::forms::FormExtractor;
use pdf_oxide::work::{self, Work};
use pdf_oxide::PdfDocument;

/// How many annotations or fields are listed, and what listing copied, once
/// the objects are in the cache.
fn copies(doc: &PdfDocument, list: impl Fn(&PdfDocument) -> usize) -> (usize, usize) {
    list(doc);
    work::reset();
    let listed = list(doc);
    (listed, work::count(Work::ObjectCopies))
}

/// A page with `count` link annotations, each an object of its own.
fn page_of_links(count: usize) -> PdfDocument {
    let links: Vec<String> = (0..count).map(|i| format!("{} 0 R", 6 + i)).collect();
    let entries = format!("/Resources << /Font << /F1 5 0 R >> >> /Annots [{}]", links.join(" "));
    let annotations = (0..count).map(|i| {
        format!(
            "<< /Type /Annot /Subtype /Link /Rect [72 {i} 200 {}] \
             /A << /S /URI /URI (https://example.com/{i}) >> >>",
            i + 10
        )
        .into_bytes()
    });
    let pdf =
        one_page(&entries, "BT /F1 12 Tf 72 700 Td (x) Tj ET", HELVETICA, annotations.collect());
    PdfDocument::from_bytes(pdf).expect("open")
}

/// A form of `count` text fields, each with one widget kid.
fn form_of(count: usize) -> PdfDocument {
    let refs = |first: usize| -> String {
        let refs: Vec<String> = (0..count)
            .map(|i| format!("{} 0 R", first + 2 * i))
            .collect();
        refs.join(" ")
    };
    let mut bodies: Vec<Vec<u8>> = vec![
        format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{}] >> >>", refs(4))
            .into_bytes(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [{}] >>", refs(5))
            .into_bytes(),
    ];
    for i in 0..count {
        let field = 4 + 2 * i;
        bodies.push(
            format!("<< /FT /Tx /T (field{i}) /V (value) /Kids [{} 0 R] >>", field + 1)
                .into_bytes(),
        );
        bodies.push(
            format!(
                "<< /Type /Annot /Subtype /Widget /Parent {field} 0 R /Rect [72 {i} 200 {}] \
                 /MK << /CA (caption) >> >>",
                i + 10
            )
            .into_bytes(),
        );
    }
    PdfDocument::from_bytes(raw_pdf(&bodies, 0)).expect("open")
}

#[test]
fn test_listing_a_page_s_annotations_copies_none_of_them() {
    let links = |doc: &PdfDocument| doc.get_annotations(0).expect("annotations").len();
    let (few, copied_few) = copies(&page_of_links(3), links);
    let (many, copied_many) = copies(&page_of_links(48), links);

    assert_eq!((few, many), (3, 48));
    assert_eq!((copied_few, copied_many), (0, 0));
}

#[test]
fn test_listing_a_form_s_fields_copies_none_of_them() {
    let fields = |doc: &PdfDocument| FormExtractor::extract_fields(doc).expect("fields").len();
    let (few, copied_few) = copies(&form_of(3), fields);
    let (many, copied_many) = copies(&form_of(48), fields);

    assert_eq!((few, many), (3, 48));
    assert_eq!((copied_few, copied_many), (0, 0));
}
