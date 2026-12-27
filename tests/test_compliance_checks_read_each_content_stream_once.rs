//! A compliance check parses each content stream of the document once.
//!
//! Every rule about content walked the resources and parsed the pages for
//! itself, so a check took several times as long as reading the document.

#![cfg(feature = "test-support")]

mod common;

use common::form_pages::form_of_pages;
use common::raw_pdf::{raw_pdf, stream_body, HELVETICA};
use pdf_oxide::compliance::{
    validate_pdf_a, validate_pdf_ua, validate_pdf_x, PdfALevel, PdfUaLevel, PdfXLevel,
};
use pdf_oxide::work::{count, reset, Work};
use pdf_oxide::PdfDocument;

const PAGES: usize = 12;

fn parses_of(check: impl Fn(&PdfDocument)) -> usize {
    let doc = PdfDocument::from_bytes(form_of_pages(PAGES)).expect("open");
    reset();
    check(&doc);
    count(Work::ContentStreamParses)
}

#[test]
fn test_each_check_parses_a_page_once() {
    let pdf_a = |level| parses_of(|doc| drop(validate_pdf_a(doc, level).expect("PDF/A")));
    assert_eq!(pdf_a(PdfALevel::A1b), PAGES, "PDF/A-1b");
    assert_eq!(pdf_a(PdfALevel::A2b), PAGES, "PDF/A-2b");
    assert_eq!(pdf_a(PdfALevel::A3b), PAGES, "PDF/A-3b");
    let pdf_x = |level| parses_of(|doc| drop(validate_pdf_x(doc, level).expect("PDF/X")));
    assert_eq!(pdf_x(PdfXLevel::X1a2003), PAGES, "PDF/X-1a:2003");
    assert_eq!(pdf_x(PdfXLevel::X4), PAGES, "PDF/X-4");
    let pdf_ua = parses_of(|doc| drop(validate_pdf_ua(doc, PdfUaLevel::Ua1).expect("PDF/UA")));
    assert_eq!(pdf_ua, PAGES, "PDF/UA-1");
}

/// Pages that name one content stream share the reading of it, whether they
/// name the stream, one array of streams, or have an array each.
#[test]
fn test_content_that_pages_share_is_parsed_once() {
    let text = b"BT /F1 12 Tf 72 700 Td (shared) Tj ET BI /W 1 /H 1 /BPC 8 /CS /G ID \x00 EI";
    for (contents, last) in [("4 0 R", "null"), ("6 0 R", "[4 0 R]"), ("[4 0 R]", "null")] {
        let mut bodies = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            Vec::new(),
            HELVETICA.as_bytes().to_vec(),
            stream_body("", text),
            b"null".to_vec(),
            last.as_bytes().to_vec(),
        ];
        let first = bodies.len() + 1;
        let kids: String = (first..first + PAGES)
            .map(|page| format!("{page} 0 R "))
            .collect();
        bodies[1] = format!("<< /Type /Pages /Count {PAGES} /Kids [{kids}] >>").into_bytes();
        for _ in 0..PAGES {
            bodies.push(
                format!(
                    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {contents} \
                     /Resources << /Font << /F1 3 0 R >> >> >>"
                )
                .into_bytes(),
            );
        }
        let doc = PdfDocument::from_bytes(raw_pdf(&bodies, 0)).expect("open");
        reset();
        validate_pdf_a(&doc, PdfALevel::A2b).expect("PDF/A");
        assert_eq!(count(Work::ContentStreamParses), 1, "/Contents {contents}");
    }
}
