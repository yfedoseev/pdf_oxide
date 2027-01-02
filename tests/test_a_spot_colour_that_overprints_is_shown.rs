//! A Separation colour painted with overprint is shown on the page.
//!
//! ISO 32000-1:2008 §8.6.6.4: on "an additive device such as a computer display, a
//! Separation colour space never applies a process colorant directly; it always reverts to
//! the alternate colour space". A picture of the page is such a surface, also where the
//! document names the press it is meant for with a CMYK output intent.

#![cfg(feature = "rendering")]

mod common;

use common::press_profiles::printer;
use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// The pixels of a 40 by 20 page that shows `content`, in a document with a CMYK output
/// intent. `/Black` and `/Spot` are Separation spaces, and `/Over` turns overprint on.
fn page_of(content: &str) -> Vec<u8> {
    let separation = |name: &str, full: &str| {
        format!(
            "[/Separation /{name} /DeviceCMYK \
             << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [{full}] /N 1 >>]"
        )
    };
    let page = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 20] /Contents 4 0 R /Resources << \
         /Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> >> \
         /ColorSpace << /Black {} /Spot {} >> \
         /ExtGState << /Over << /OP true /op true /OPM 1 >> >> >> >>",
        separation("Black", "0 0 0 1"),
        separation("Spot", "0 1 0 0"),
    );
    let catalog = "<< /Type /Catalog /Pages 2 0 R /OutputIntents [<< /Type /OutputIntent \
                   /S /GTS_PDFX /OutputConditionIdentifier (Press) /DestOutputProfile 5 0 R >>] >>";
    let pdf = build_pdf_from_objects(&[
        (1, 0, catalog.into()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (3, 0, page.into_bytes()),
        (4, 0, stream_body("", content.as_bytes())),
        (5, 0, stream_body("/N 4", &printer(1.0, 0.02, 0.9))),
    ]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let options = RenderOptions::with_dpi(72).as_raw();
    render_page(&doc, 0, &options).unwrap().data
}

/// The colour in the middle of the page.
fn middle(pixels: &[u8]) -> [u8; 3] {
    let at = (10 * 40 + 20) * 4;
    [pixels[at], pixels[at + 1], pixels[at + 2]]
}

#[test]
fn test_a_spot_colour_is_shown_with_overprint_as_without() {
    let paper = page_of("");
    for space in ["Black", "Spot"] {
        for paint in [
            "5 5 30 10 re f",
            "4 w 5 10 m 35 10 l S",
            "5 5 30 10 re B",
            "BT /F 18 Tf 8 4 Td (MM) Tj ET",
            "BT /F 18 Tf 8 4 Td [(M) -20 (M)] TJ ET",
            "BT /F 18 Tf 1 Tr 8 4 Td (MM) Tj ET",
        ] {
            let coloured = format!("/{space} cs /{space} CS 1 scn 1 SCN {paint}");
            let plain = page_of(&coloured);
            assert!(plain != paper, "{space}: {paint}");
            assert!(page_of(&format!("/Over gs {coloured}")) == plain, "{space}: {paint}");
        }
    }
}

/// An ink that overprints a spot colour is laid over it: the magenta, which takes the green
/// out of the light, shows through the yellow.
#[test]
fn test_an_ink_printed_over_a_spot_colour_leaves_it() {
    let yellow = "0 0 1 0 k 0 0 40 20 re f";
    let over = page_of(&format!("/Over gs /Spot cs 1 scn 0 0 40 20 re f {yellow}"));
    let [green_over, green] = [middle(&over)[1], middle(&page_of(yellow))[1]];
    assert!(green_over + 40 < green, "{green_over} over the spot, {green} on paper");
}
