//! Separation plates take every colour space's paint, converted as ISO
//! 32000-1:2008 sets out:
//!
//! * DeviceRGB to CMYK by §10.3.4: c, m, y the complements, black generation
//!   and undercolour removal on their minimum, so a dark red inks black and
//!   no cyan (the nominal functions, k = min(c, m, y), each of c, m, y less k);
//! * CalGray, Lab and Indexed paint (§8.6.5.2, §8.6.5.4, §8.6.6.3) reaches the
//!   plates instead of vanishing from all of them;
//! * a DeviceGray image is inked on the Black plate (§10.3.3).

#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::rendering::render_separation;
use pdf_oxide::PdfDocument;

fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut out = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\nendstream");
    out
}

/// A 100 x 50 pt page painting `content`, with `/CS0` bound to `space` and
/// `/Im0` to a 2 x 2 black DeviceGray image.
fn page(content: &str, space: &str) -> PdfDocument {
    PdfDocument::from_bytes(build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 50] /Contents 4 0 R \
                 /Resources << /ColorSpace << /CS0 {space} >> /XObject << /Im0 5 0 R >> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream("", content.as_bytes())),
        (
            5,
            0,
            stream(
                "/Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceGray \
                 /BitsPerComponent 8",
                &[0, 0, 0, 0],
            ),
        ),
    ]))
    .unwrap()
}

/// The plate's value (255 full ink) at the middle of the 50 pt square at the
/// page's left, at 72 dpi.
fn ink(doc: &PdfDocument, plate: &str) -> u8 {
    let p = render_separation(doc, 0, plate, 72).unwrap();
    p.data[(25 * p.width + 25) as usize]
}

#[test]
fn test_a_dark_red_inks_black_and_no_cyan() {
    let doc = page("0.52 0 0 rg 0 0 50 50 re f", "/DeviceRGB");
    let (c, m, k) = (ink(&doc, "Cyan"), ink(&doc, "Magenta"), ink(&doc, "Black"));
    assert!(c < 16, "cyan {c}");
    assert!((m as i32 - 133).abs() <= 12, "magenta {m}");
    assert!((k as i32 - 122).abs() <= 12, "black {k}");
}

#[test]
fn test_calgray_paint_reaches_the_black_plate() {
    let doc = page(
        "/CS0 cs 0.25 sc 0 0 50 50 re f",
        "[/CalGray << /WhitePoint [0.9505 1 1.089] >>]",
    );
    let k = ink(&doc, "Black");
    assert!(k > 150, "black {k}");
}

#[test]
fn test_lab_paint_reaches_the_plates() {
    let doc = page(
        "/CS0 cs 0 0 0 sc 0 0 50 50 re f",
        "[/Lab << /WhitePoint [0.9505 1 1.089] /Range [-100 100 -100 100] >>]",
    );
    let total: u32 = ["Cyan", "Magenta", "Yellow", "Black"]
        .iter()
        .map(|p| ink(&doc, p) as u32)
        .sum();
    assert!(total > 200, "the Lab black inks {total} over all plates");
}

#[test]
fn test_indexed_paint_reaches_the_plates_of_its_base() {
    let doc = page("/CS0 cs 0 sc 0 0 50 50 re f", "[/Indexed /DeviceCMYK 0 <00FF0000>]");
    let (m, c) = (ink(&doc, "Magenta"), ink(&doc, "Cyan"));
    assert!(m > 240 && c < 16, "magenta {m}, cyan {c}");
}

#[test]
fn test_a_gray_image_is_inked_on_the_black_plate() {
    let doc = page("q 50 0 0 50 0 0 cm /Im0 Do Q", "/DeviceRGB");
    let k = ink(&doc, "Black");
    assert!(k > 200, "black {k}");
}

/// An Indexed space whose base names the space itself is a ring, not a
/// colour: the plates are rendered (nothing is inked by it) rather than the
/// lookup following the ring until the stack runs out.
#[test]
fn test_an_indexed_space_based_on_itself_is_cut_off() {
    let doc = page("/CS0 cs 0 sc 0 0 50 50 re f", "[/Indexed /CS0 0 <00>]");
    let total: u32 = ["Cyan", "Magenta", "Yellow", "Black"]
        .iter()
        .map(|p| ink(&doc, p) as u32)
        .sum();
    assert_eq!(total, 0);
}

/// A Lab colour is relative to its own white point (§8.6.5.4): L* 100 under a
/// D50 white is the paper, which inks nothing.
#[test]
fn test_a_lab_white_under_its_own_white_point_inks_nothing() {
    let doc = page(
        "/CS0 cs 100 0 0 sc 0 0 50 50 re f",
        "[/Lab << /WhitePoint [0.9642 1 0.8249] /Range [-100 100 -100 100] >>]",
    );
    let total: u32 = ["Cyan", "Magenta", "Yellow", "Black"]
        .iter()
        .map(|p| ink(&doc, p) as u32)
        .sum();
    assert!(total < 24, "the paper white inks {total} over all plates");
}

/// A page with transparency separates through the composite path, which also
/// separates RGB by black generation (§10.3.4): a dark red inks black and no
/// cyan there too.
#[test]
fn test_a_dark_red_on_a_page_with_transparency_inks_black_and_no_cyan() {
    let doc = page_with_gs("/GS0 gs 0.52 0 0 rg 0 0 50 50 re f", "<< /ca 0.99 >>");
    let (c, k) = (ink(&doc, "Cyan"), ink(&doc, "Black"));
    assert!(c < 16, "cyan {c}");
    assert!(k > 90, "black {k}");
}

/// The page of [`page`], with `/GS0` bound to `gs`.
fn page_with_gs(content: &str, gs: &str) -> PdfDocument {
    PdfDocument::from_bytes(build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 50] /Contents 4 0 R \
                 /Resources << /ExtGState << /GS0 {gs} >> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream("", content.as_bytes())),
    ]))
    .unwrap()
}

/// §8.6.5.4: a* and b* outside the space's `/Range` are clipped to it, so a
/// Lab space ranged to ±10 paints a near-neutral grey for a* 100: the cyan
/// and magenta plates stay close.
#[test]
fn test_a_lab_component_outside_its_range_is_clipped() {
    let doc = page(
        "/CS0 cs 50 100 0 sc 0 0 50 50 re f",
        "[/Lab << /WhitePoint [0.9642 1 0.8249] /Range [-10 10 -10 10] >>]",
    );
    let (c, m) = (ink(&doc, "Cyan") as i32, ink(&doc, "Magenta") as i32);
    assert!((m - c).abs() < 40, "cyan {c}, magenta {m}");
}

/// A Separation space `/S{name}` per ink in `resources`, tinting to `cmyk`.
fn spot(name: &str, cmyk: &str) -> String {
    format!(
        "/{name} [/Separation /{name} /DeviceCMYK << /FunctionType 2 /Domain [0 1] \
         /C0 [0 0 0 0] /C1 [{cmyk}] /N 1 >>]"
    )
}

/// A page drawing the isolated DeviceCMYK group `/G` holding `content`, with
/// two spot inks and a blend mode in its resources, under the page's `/ExtGState`
/// `/A` = `page_gs`.
fn page_with_cmyk_group(content: &str, page_gs: &str, page_content: &str) -> PdfDocument {
    let spaces =
        format!("/ColorSpace << {} {} >>", spot("InkA", "0 1 0 0"), spot("InkB", "0 0 1 0"));
    PdfDocument::from_bytes(build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 50] /Contents 4 0 R \
                 /Resources << {spaces} /XObject << /G 5 0 R >> /ExtGState << /A {page_gs} >> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream("", page_content.as_bytes())),
        (
            5,
            0,
            stream(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 100 50] \
                     /Group << /S /Transparency /I true /CS /DeviceCMYK >> \
                     /Resources << {spaces} /ExtGState << /M << /BM /Multiply >> >> >>"
                ),
                content.as_bytes(),
            ),
        ),
    ]))
    .unwrap()
}

fn plate_at(doc: &PdfDocument, plate: &str, x: u32) -> u8 {
    let p = render_separation(doc, 0, plate, 72).unwrap();
    p.data[(25 * p.width + x) as usize]
}

/// A spot ink painted on the left half of a CMYK group (whose resources name
/// two) reaches its own plate there and nowhere else, and the other ink's
/// plate stays clear: the spot lanes are folded plane by plane.
#[test]
fn test_two_spot_inks_in_a_cmyk_group_reach_their_own_plates() {
    let doc = page_with_cmyk_group("/InkA cs 1 sc 0 0 50 50 re f", "<< >>", "/G Do");
    let (a_left, a_right) = (plate_at(&doc, "InkA", 25), plate_at(&doc, "InkA", 75));
    let (b_left, b_right) = (plate_at(&doc, "InkB", 25), plate_at(&doc, "InkB", 75));
    assert!(a_left > 240 && a_right < 16, "InkA {a_left} | {a_right}");
    assert!(b_left < 16 && b_right < 16, "InkB {b_left} | {b_right}");
}

/// A CMYK group drawn at half alpha puts half its ink on the plates.
#[test]
fn test_a_cmyk_group_drawn_at_half_alpha_puts_half_its_ink_on_the_plates() {
    let doc = page_with_cmyk_group("0 0 0 1 k 0 0 100 50 re f", "<< /ca 0.5 >>", "/A gs /G Do");
    let k = plate_at(&doc, "Black", 25);
    assert!((100..=155).contains(&k), "black {k}");
}
