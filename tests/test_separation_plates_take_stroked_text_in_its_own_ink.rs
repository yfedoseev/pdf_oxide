//! Stroked text reaches each separation plate with that plate's share of the
//! stroke colour.
//!
//! `render_separations` drew text into each plate with a grey state that set
//! only the fill colour; text in a stroking render mode was stroked with the
//! page's stroke colour instead, so every plate got that colour's red
//! component under the glyph outlines, also the plates the stroke leaves bare
//! (ISO 32000-1:2008 §9.3.6 for the render modes; §11.7.4: with overprint off,
//! painting in one ink leaves the other plates at zero beneath it).

#![cfg(feature = "rendering")]

mod common;

use pdf_oxide::rendering::render_separations;
use pdf_oxide::PdfDocument;

/// A page whose text is stroked (render mode `mode`) in a Separation ink
/// `/Spot` while the fill colour is DeviceCMYK black.
fn page(mode: u8) -> PdfDocument {
    let content = format!("/CS0 CS 1 SCN 0 0 0 1 k 4 w {mode} Tr BT /F1 60 Tf 10 20 Td (HH) Tj ET");
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> /ColorSpace << /CS0 6 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
        (
            6,
            0,
            b"[/Separation /Spot /DeviceCMYK << /FunctionType 2 /Domain [0 1] \
              /C0 [0 0 0 0] /C1 [0 0.5 1 0] /N 1 >>]"
                .to_vec(),
        ),
    ];
    PdfDocument::from_bytes(common::build_pdf_from_objects(&objects)).expect("open")
}

fn plate<'a>(plates: &'a [pdf_oxide::rendering::SeparationPlate], name: &str) -> &'a [u8] {
    &plates
        .iter()
        .find(|p| p.ink_name == name)
        .unwrap_or_else(|| panic!("no {name} plate"))
        .data
}

#[test]
fn test_stroke_only_text_inks_its_own_plate_and_leaves_the_black_plate_bare() {
    let plates = render_separations(&page(1), 0, 72).expect("separations");
    assert!(plate(&plates, "Spot").iter().any(|&v| v > 0), "the stroke inks the Spot plate");
    assert!(
        plate(&plates, "Black").iter().all(|&v| v == 0),
        "text that is only stroked puts no ink on the Black plate"
    );
}

#[test]
fn test_fill_and_stroke_text_inks_both_plates() {
    let plates = render_separations(&page(2), 0, 72).expect("separations");
    assert!(plate(&plates, "Spot").iter().any(|&v| v > 0), "the stroke inks the Spot plate");
    assert!(plate(&plates, "Black").iter().any(|&v| v > 0), "the fill inks the Black plate");
}
