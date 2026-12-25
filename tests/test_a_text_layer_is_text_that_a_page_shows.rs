//! `has_text_layer` is asked whether a page needs OCR: a text object that
//! shows nothing is no text layer (ISO 32000-1:2008 §9.4.1, §9.4.3).

use pdf_oxide::document::PdfDocument;

mod common;
use common::raw_pdf::{one_page, one_page_bodies, raw_pdf, stream_body, HELVETICA};

const FONT: &str = "/Resources << /Font << /F1 5 0 R >> >>";

fn has_text_layer(pdf: Vec<u8>) -> bool {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    doc.has_text_layer(0).expect("has_text_layer")
}

fn page_has_text_layer(content: &str) -> bool {
    has_text_layer(one_page(FONT, content, HELVETICA, vec![]))
}

#[test]
fn test_a_page_that_shows_nothing_has_no_text_layer() {
    for content in [
        "",
        "0 0 10 10 re f",
        "BT ET",
        "BT /F1 12 Tf 100 700 Td () Tj ET",
        "BT /F1 12 Tf 100 700 Td [() -500 ()] TJ ET",
        "BT /F1 12 Tf 100 700 Td (   ) Tj ET",
        // Text that extraction leaves out: under a clip, and off the page.
        "0 0 10 10 re W n BT /F1 12 Tf 100 700 Td (ab) Tj ET",
        "BT /F1 12 Tf 100 1700 Td (ab) Tj ET",
    ] {
        assert!(!page_has_text_layer(content), "{content}");
    }
}

#[test]
fn test_a_page_that_shows_text_has_a_text_layer() {
    for content in [
        "BT /F1 12 Tf 100 700 Td (ab) Tj ET",
        // The invisible text that OCR puts over a scan.
        "BT /F1 12 Tf 3 Tr 100 700 Td (ab) Tj ET",
    ] {
        assert!(page_has_text_layer(content), "{content}");
    }
}

#[test]
fn test_the_text_of_a_form_is_text_of_the_page() {
    let page = |form: &str| {
        let form = stream_body(
            "/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >>",
            form.as_bytes(),
        );
        let page_entries = "/Resources << /XObject << /Fm 6 0 R >> >>";
        raw_pdf(&one_page_bodies(page_entries, "/Fm Do", HELVETICA, vec![form]), 0)
    };
    assert!(has_text_layer(page("BT /F1 12 Tf 100 700 Td (ab) Tj ET")));
    assert!(!has_text_layer(page("BT ET")));
}

#[test]
fn test_text_in_a_hidden_layer_is_no_text_layer() {
    let page = |state: &str| {
        let resources = "/Resources << /Font << /F1 5 0 R >> /Properties << /L 6 0 R >> >>";
        let content = "/OC /L BDC BT /F1 12 Tf 100 700 Td (ab) Tj ET EMC";
        let layer = b"<< /Type /OCG /Name (Layer) >>".to_vec();
        let mut bodies = one_page_bodies(resources, content, HELVETICA, vec![layer]);
        bodies[0] = format!(
            "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R] /D << /{state} [6 0 R] >> >> >>"
        )
        .into_bytes();
        raw_pdf(&bodies, 0)
    };
    assert!(has_text_layer(page("ON")));
    assert!(!has_text_layer(page("OFF")));
}
