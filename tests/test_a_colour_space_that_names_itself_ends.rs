#![cfg(feature = "rendering")]
//! A colour space that is its own underlying space, or is named by its own name, is not
//! followed round and round: the page is drawn, and its plates too.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::rendering::{render_page, render_separations, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page that fills its left half black and then paints with the colour space `/CS`.
fn page(spaces: &str, object: &str) -> PdfDocument {
    let content = "0 g 0 0 50 100 re f /CS cs 0.5 scn 50 0 50 100 re f \
                   /CS CS 0.5 SCN 50 0 50 100 re S";
    let page = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /ColorSpace << {spaces} >> >> >>"
    );
    PdfDocument::from_bytes(build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (3, 0, page.into_bytes()),
        (4, 0, stream_body("", content.as_bytes())),
        (5, 0, object.as_bytes().to_vec()),
    ]))
    .expect("opened")
}

#[test]
fn test_spaces_that_lead_back_to_themselves_are_not_followed() {
    for (spaces, object) in [
        ("/CS 5 0 R", "[/Pattern 5 0 R]"),
        ("/CS [/Pattern 5 0 R]", "[/Pattern [/Pattern 5 0 R]]"),
        ("/CS /CS", "null"),
        ("/CS /Other /Other /CS", "null"),
        ("/CS [/Indexed 5 0 R 1 <0001>]", "[/Indexed 5 0 R 1 <0001>]"),
    ] {
        let doc = page(spaces, object);
        let options = RenderOptions::with_dpi(72).as_raw();
        let drawn = render_page(&doc, 0, &options).expect("drawn");
        let at = |x: usize, y: usize| drawn.data[(y * 100 + x) * 4..][..4].to_vec();
        assert_eq!(at(25, 50), [0, 0, 0, 255], "{spaces} {object}");
        let plates = render_separations(&doc, 0, 72).expect("plates");
        let black = plates
            .iter()
            .find(|plate| plate.ink_name == "Black")
            .expect("a black plate");
        assert_eq!(black.data[50 * 100 + 25], 255, "{spaces} {object}");
    }
}
