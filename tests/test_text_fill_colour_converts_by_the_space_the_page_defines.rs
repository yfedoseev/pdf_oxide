//! The fill colour of text is converted through the colour space the page
//! defines for the resource (ISO 32000-1 8.6.5, 8.6.6), whatever the resource is
//! named: Lab, Separation, ICCBased and Indexed spaces under names that are
//! those of another family or of none (`F1`, `Lab`, `Separation`, `CS0`).
//!
//! Red before the fix: a space whose resource name was the name of another
//! family (or an unknown one) skipped its own conversion. Guards: the device
//! spaces and the ICC / Indexed cases whose names already matched.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::PdfDocument;

fn page(resource: &str, space: &str, extra: Vec<(u32, u16, Vec<u8>)>, set: &str) -> Vec<u8> {
    let content = format!("/{resource} cs {set} BT /F1 12 Tf 72 700 Td (Coloured) Tj ET\n");
    let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                 /Resources << /Font << /F1 5 0 R >> /ColorSpace << /{resource} {space} >> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ];
    objects.extend(extra);
    build_pdf_from_objects(&objects)
}

fn colour(pdf: Vec<u8>) -> (f32, f32, f32) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let c = spans
        .iter()
        .find(|s| s.text.contains("Coloured"))
        .expect("span")
        .color;
    (c.r, c.g, c.b)
}

const NAMES: [&str; 6] = ["F1", "Lab", "Separation", "CS0", "ICCBased", "Indexed"];

fn is_red((r, g, b): (f32, f32, f32)) -> bool {
    r > 0.7 && g < 0.3 && b < 0.3
}
fn is_blue((r, g, b): (f32, f32, f32)) -> bool {
    b > 0.7 && r < 0.3 && g < 0.3
}

#[test]
fn test_a_lab_space_converts_as_lab_under_any_resource_name() {
    for name in NAMES {
        let lab = "[/Lab << /WhitePoint [0.9505 1.0 1.089] /Range [-128 127 -128 127] >>]";
        let c = colour(page(name, lab, vec![], "50 80 60 sc"));
        assert!(
            c.0 > c.1 + 0.2 && c.0 > c.2 + 0.2,
            "{name}: red, not the grey of L* alone: {c:?}"
        );
        let c = colour(page(name, lab, vec![], "50 -80 60 sc"));
        assert!(c.1 > c.0 + 0.2, "{name}: green: {c:?}");
    }
}

#[test]
fn test_a_separation_converts_through_its_transform_under_any_resource_name() {
    for name in NAMES {
        let sep = "[/Separation /Spot /DeviceRGB << /FunctionType 2 /Domain [0 1] \
                   /C0 [1 1 1] /C1 [1 0 0] /N 1 >>]";
        let full = colour(page(name, sep, vec![], "1 sc"));
        assert!(is_red(full), "{name}: full tint is red ink: {full:?}");
        let none = colour(page(name, sep, vec![], "0 sc"));
        assert!(
            none.0 > 0.9 && none.1 > 0.9 && none.2 > 0.9,
            "{name}: no tint is white: {none:?}"
        );
    }
}

#[test]
fn test_a_separation_with_an_inverting_transform_is_not_one_minus_tint() {
    // Tint 1 maps to white here; "1 - tint" would give black.
    for name in NAMES {
        let sep = "[/Separation /Spot /DeviceGray << /FunctionType 2 /Domain [0 1] \
                   /C0 [0] /C1 [1] /N 1 >>]";
        let c = colour(page(name, sep, vec![], "1 sc"));
        assert!(c.0 > 0.9 && c.1 > 0.9 && c.2 > 0.9, "{name}: white: {c:?}");
    }
}

#[test]
fn test_an_indexed_space_looks_its_palette_up_under_any_resource_name() {
    for name in NAMES {
        let indexed = "[/Indexed /DeviceRGB 1 <FF0000 0000FF>]";
        assert!(is_red(colour(page(name, indexed, vec![], "0 sc"))), "{name}: entry 0");
        assert!(is_blue(colour(page(name, indexed, vec![], "1 sc"))), "{name}: entry 1");
    }
}

#[test]
fn test_an_indexed_space_over_lab_scales_the_palette_to_lab_ranges() {
    // Palette bytes are scaled into the base's ranges: L* 255 -> 100 white-ish.
    for name in NAMES {
        let indexed =
            "[/Indexed [/Lab << /WhitePoint [0.9505 1.0 1.089] /Range [-100 100 -100 100] >>] \
                       1 <008080 FF8080>]";
        let c = colour(page(name, indexed, vec![], "0 sc"));
        assert!(c.0 < 0.1 && c.1 < 0.1 && c.2 < 0.1, "{name}: entry 0 is black: {c:?}");
        let c = colour(page(name, indexed, vec![], "1 sc"));
        assert!(c.0 > 0.8, "{name}: entry 1 is light: {c:?}");
    }
}

fn icc(n: u32, alternate: &str) -> Vec<(u32, u16, Vec<u8>)> {
    // Not a profile: the colour must come from /Alternate or the device family
    // that /N implies, never fail.
    vec![(6, 0, stream_body(&format!("/N {n} {alternate}"), b"not an ICC profile"))]
}

#[test]
fn test_an_icc_based_space_converts_by_its_component_count_under_any_resource_name() {
    for name in NAMES {
        let rgb = colour(page(name, "[/ICCBased 6 0 R]", icc(3, ""), "0.2 0.4 0.6 sc"));
        assert!(
            (rgb.0 - 0.2).abs() < 0.05 && (rgb.1 - 0.4).abs() < 0.05 && (rgb.2 - 0.6).abs() < 0.05,
            "{name}: N 3 reads as RGB: {rgb:?}"
        );
        let gray = colour(page(name, "[/ICCBased 6 0 R]", icc(1, ""), "0.5 sc"));
        assert!(
            (gray.0 - 0.5).abs() < 0.05
                && (gray.1 - 0.5).abs() < 0.05
                && (gray.2 - 0.5).abs() < 0.05,
            "{name}: N 1 reads as gray: {gray:?}"
        );
        let cmyk = colour(page(name, "[/ICCBased 6 0 R]", icc(4, ""), "0 1 1 0 sc"));
        assert!(
            is_red(cmyk) || (cmyk.0 > 0.6 && cmyk.1 < 0.4),
            "{name}: N 4 reads as CMYK: {cmyk:?}"
        );
    }
}

#[test]
fn test_an_icc_based_space_with_an_alternate_uses_it_when_the_profile_is_unusable() {
    for name in NAMES {
        let c = colour(page(
            name,
            "[/ICCBased 6 0 R]",
            // §8.6.5.5: the components are clamped to the stream's /Range
            // (default 0..1 each) before the alternate reads them.
            icc(
                3,
                "/Range [0 100 -128 127 -128 127] \
                 /Alternate [/Lab << /WhitePoint [0.9505 1.0 1.089] /Range [-128 127 -128 127] >>]",
            ),
            "50 80 60 sc",
        ));
        assert!(c.0 > c.1 + 0.2 && c.0 > c.2 + 0.2, "{name}: the alternate Lab converts: {c:?}");
    }
}

#[test]
fn test_a_device_space_still_uses_its_components_under_any_resource_name() {
    for name in NAMES {
        let c = colour(page(name, "/DeviceRGB", vec![], "0.2 0.4 0.6 sc"));
        assert!(
            (c.0 - 0.2).abs() < 0.01 && (c.1 - 0.4).abs() < 0.01 && (c.2 - 0.6).abs() < 0.01,
            "{name}: {c:?}"
        );
    }
}

#[test]
fn test_a_colour_set_with_scn_converts_like_one_set_with_sc() {
    for name in NAMES {
        let lab = "[/Lab << /WhitePoint [0.9505 1.0 1.089] /Range [-128 127 -128 127] >>]";
        let a = colour(page(name, lab, vec![], "50 80 60 sc"));
        let b = colour(page(name, lab, vec![], "50 80 60 scn"));
        assert!(
            (a.0 - b.0).abs() < 0.01 && (a.1 - b.1).abs() < 0.01 && (a.2 - b.2).abs() < 0.01,
            "{name}: sc {a:?} against scn {b:?}"
        );
    }
}
