//! The colour a character reports is converted from the colour space its
//! `cs`/`CS` operand names in the page's `/ColorSpace` resources.
//!
//! ISO 32000-1:2008 §8.6.3: `/CS0 cs` names a resource, and `sc`/`scn` give
//! components in that space. The text extractor matched only device family
//! names and read a named space's components by count, so a one-component
//! Separation tint was taken as a gray level: Distiller sets all its text with
//! `/CS0 cs 1 scn` under `[/Separation /Black /DeviceCMYK …]`, and every black
//! character reported white.

use pdf_oxide::PdfDocument;

/// The colour of the first character drawn with `ops` before `BT`, with
/// `/CS0` defined as `space` and object 6 available to it.
fn colour(space: &str, ops: &str, object6: &str) -> (f32, f32, f32) {
    let content = format!("{ops} BT /F1 24 Tf 72 700 Td (Text) Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
             /Resources << /Font << /F1 4 0 R >> /ColorSpace << /CS0 {space} >> >> >>"
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        object6.to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let c = doc.extract_chars(0).unwrap()[0].color;
    (c.r, c.g, c.b)
}

fn near(got: (f32, f32, f32), want: (f32, f32, f32)) -> bool {
    (got.0 - want.0).abs() < 0.02 && (got.1 - want.1).abs() < 0.02 && (got.2 - want.2).abs() < 0.02
}

const BLACK_INK: &str =
    "[/Separation /Black /DeviceCMYK << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0 0 1] /N 1 >>]";
/// 100% K through the process-ink model, as `0 0 0 1 k` reports.
const PROCESS_BLACK: (f32, f32, f32) = (0.137, 0.122, 0.125);

#[test]
fn test_a_full_tint_of_black_ink_is_black_not_white() {
    let got = colour(BLACK_INK, "/CS0 cs 1 scn", "null");
    assert!(near(got, PROCESS_BLACK), "{got:?}");
}

#[test]
fn test_no_tint_of_black_ink_is_the_paper() {
    let got = colour(BLACK_INK, "/CS0 cs 0 scn", "null");
    assert!(near(got, (1.0, 1.0, 1.0)), "{got:?}");
}

#[test]
fn test_a_spot_colour_reports_its_alternate_colour() {
    let spot = "[/Separation /Spot /DeviceRGB << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [0 0 1] /N 1 >>]";
    let got = colour(spot, "/CS0 cs 1 scn", "null");
    assert!(near(got, (0.0, 0.0, 1.0)), "{got:?}");
}

#[test]
fn test_setting_a_separation_space_starts_at_full_tint() {
    // §8.6.8: the initial colour of a Separation space is tint 1.0.
    let got = colour(BLACK_INK, "/CS0 cs", "null");
    assert!(near(got, PROCESS_BLACK), "{got:?}");
}

#[test]
fn test_an_indexed_colour_is_looked_up_in_its_palette() {
    let got = colour("[/Indexed /DeviceRGB 1 <FF00000000FF>]", "/CS0 cs 1 sc", "null");
    assert!(near(got, (0.0, 0.0, 1.0)), "{got:?}");
}

#[test]
fn test_a_lab_colour_is_converted_from_lab() {
    // L* 50 is CIE mid-grey, about 46.6% in sRGB, not L/100 nor out of range.
    let got = colour("[/Lab << /WhitePoint [0.9505 1 1.089] >>]", "/CS0 cs 50 0 0 sc", "null");
    assert!(near(got, (0.466, 0.466, 0.466)), "{got:?}");
}

#[test]
fn test_an_icc_based_cmyk_colour_is_read_as_cmyk() {
    let got = colour(
        "[/ICCBased 6 0 R]",
        "/CS0 cs 0 0 0 1 sc",
        "<< /N 4 /Length 0 >>\nstream\n\nendstream",
    );
    assert!(near(got, PROCESS_BLACK), "{got:?}");
}

#[test]
fn test_a_resource_naming_a_device_space_is_that_space() {
    let got = colour("/DeviceRGB", "/CS0 cs 0 1 0 sc", "null");
    assert!(near(got, (0.0, 1.0, 0.0)), "{got:?}");
}
