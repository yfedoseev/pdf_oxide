//! A transparency group's `/CS` is the space its objects are blended in (ISO
//! 32000-1:2008 §11.6.6, Table 147: "all painting operators shall convert
//! source colours to that colour space before compositing"), and in a
//! subtractive space the blend function runs on the complements of the
//! components (§11.3.4, "the blend function shall be applied to the
//! complemented values").
//!
//! The fixture: an isolated DeviceCMYK group in which a 50 % black square is
//! painted, then a cyan square with `/BM /Screen` over half of it. On the
//! complements, Screen of (1, 1, 1, 0.5) and (0, 1, 1, 1) is (1, 1, 1, 1),
//! which is no ink at all: the overlap is white. Blended in RGB after
//! conversion it is not, because 50 % black and cyan are not complements of
//! each other channel by channel once converted (Screen of grey 0.5 and a cyan
//! with red near 0 leaves red near 0.5).
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

fn stream(extra: &str, content: &str) -> Vec<u8> {
    format!("<< {extra} /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes()
}

/// A 100 x 100 page with the group drawn once. `group_cs` is the group's `/CS`.
fn page(group_cs: &str) -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
              /Resources << /XObject << /G 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream("", "/G Do")),
        (
            5,
            0,
            stream(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                     /Group << /S /Transparency /I true {group_cs} >> \
                     /Resources << /ExtGState << /S << /BM /Screen >> >> >>"
                ),
                // Black square x 10..60; cyan square x 40..90 screened over it.
                "0 0 0 0.5 k 10 10 50 80 re f /S gs 1 0 0 0 k 40 10 50 80 re f",
            ),
        ),
    ])
}

fn rgb_at(pdf: Vec<u8>, x: u32, y: u32) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).unwrap();
    let i = ((y * img.width + x) * 4) as usize;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

/// In a DeviceCMYK group the overlap is blended on the complements: white.
#[test]
fn test_a_cmyk_group_screens_on_the_complements_of_its_components() {
    let [r, g, b] = rgb_at(page("/CS /DeviceCMYK"), 50, 50);
    assert!(r > 245 && g > 245 && b > 245, "the CMYK overlap is {r},{g},{b}, want white");
}

/// Guard: the squares outside the overlap are their own colours, and a group
/// without `/CS` (blended in the page's RGB) does not turn the overlap white.
#[test]
fn test_outside_the_overlap_and_without_a_group_space_nothing_changes() {
    let [r, ..] = rgb_at(page("/CS /DeviceCMYK"), 20, 50);
    assert!((90..=170).contains(&r), "50 % black outside the overlap: red {r}");
    let [r, g, b] = rgb_at(page("/CS /DeviceCMYK"), 80, 50);
    assert!(r < 60 && g > 140 && b > 190, "cyan outside the overlap: {r},{g},{b}");
    let [r, ..] = rgb_at(page(""), 50, 50);
    assert!(r < 200, "an RGB-blended overlap keeps red well below white: {r}");
}

/// A page whose isolated DeviceCMYK group holds `content`, with a font, an
/// RGB image and an axial shading in its resources.
fn group_with(content: &str) -> Vec<u8> {
    group_with_gs(content, "<< /S << /BM /Screen >> >>")
}

/// [`group_with`], with the group's `/ExtGState` dictionary `gs`.
fn group_with_gs(content: &str, gs: &str) -> Vec<u8> {
    let image = [0u8, 0, 0].repeat(16 * 16);
    let mut image_obj = format!(
        "<< /Type /XObject /Subtype /Image /Width 16 /Height 16 /ColorSpace /DeviceRGB \
         /BitsPerComponent 8 /Length {} >>\nstream\n",
        image.len()
    )
    .into_bytes();
    image_obj.extend_from_slice(&image);
    image_obj.extend_from_slice(b"\nendstream");
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
              /Resources << /XObject << /G 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream("", "/G Do")),
        (
            5,
            0,
            stream(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                     /Group << /S /Transparency /I true /CS /DeviceCMYK >> \
                     /Resources << /Font << /F1 6 0 R >> /XObject << /Im 7 0 R >> \
                     /Shading << /Sh 8 0 R >> /ExtGState {gs} >>"
                ),
                content,
            ),
        ),
        (6, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
        (7, 0, image_obj),
        (
            8,
            0,
            b"<< /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 100 0] \
              /Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [0] /N 1 >> >>"
                .to_vec(),
        ),
    ])
}

/// Text, an image and a shading inside a CMYK group are painted as they are:
/// the group's CMYK compositing does not blank what it has no CMYK of.
#[test]
fn test_text_images_and_shadings_in_a_cmyk_group_are_painted() {
    let [r, ..] = rgb_at(group_with("BT /F1 60 Tf 0 0 0 1 k 10 20 Td (H) Tj ET"), 17, 50);
    assert!(r < 120, "the black text's stem: red {r}");
    let [r, ..] = rgb_at(group_with("q 80 0 0 80 10 10 cm /Im Do Q"), 50, 50);
    assert!(r < 60, "the black image: red {r}");
    let [r, ..] = rgb_at(group_with("q 10 10 80 80 re W n /Sh sh Q"), 50, 50);
    assert!(r < 60, "the black shading: red {r}");
}

/// Half-transparent black in a CMYK group is half black, not lighter (the
/// alpha is applied once).
#[test]
fn test_a_half_transparent_paint_in_a_cmyk_group_is_half_strength() {
    let pdf = group_with_gs("/H gs 0 0 0 1 k 10 10 80 80 re f", "<< /H << /ca 0.5 >> >>");
    let [r, ..] = rgb_at(pdf, 50, 50);
    assert!((100..=160).contains(&r), "half of black over white: red {r}");
}

/// A page that draws the form `/G` with `page_content` (and the page's
/// `/ExtGState` `page_gs`); the form is an isolated DeviceCMYK group holding
/// `content` with resources `resources`, and an isolated group `/N` with no
/// `/CS` of its own holding `nested`.
fn cmyk_group_page(content: &str, resources: &str, page_content: &str, page_gs: &str) -> Vec<u8> {
    cmyk_group_page_with_nested(content, resources, page_content, page_gs, "")
}

fn cmyk_group_page_with_nested(
    content: &str,
    resources: &str,
    page_content: &str,
    page_gs: &str,
    nested: &str,
) -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                 /Resources << /XObject << /G 5 0 R >> /ExtGState << {page_gs} >> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream("", page_content)),
        (
            5,
            0,
            stream(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                     /Group << /S /Transparency /I true /CS /DeviceCMYK >> \
                     /Resources << {resources} /XObject << /N 6 0 R >> >>"
                ),
                content,
            ),
        ),
        (
            6,
            0,
            stream(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                     /Group << /S /Transparency /I true >> /Resources << {resources} >>"
                ),
                nested,
            ),
        ),
    ])
}

/// The RGB a page shows for one opaque DeviceCMYK fill of `cmyk`.
fn opaque_cmyk(cmyk: &str) -> [u8; 3] {
    let pdf = cmyk_group_page("", "", &format!("{cmyk} k 0 0 100 100 re f"), "");
    rgb_at(pdf, 50, 50)
}

fn close(a: [u8; 3], b: [u8; 3], tol: i32) -> bool {
    (0..3).all(|i| (a[i] as i32 - b[i] as i32).abs() <= tol)
}

/// A half-transparent image and a half-transparent shading in a CMYK group
/// show their own colours; the current (magenta) fill colour does not
/// replace them.
#[test]
fn test_a_half_transparent_image_or_shading_in_a_cmyk_group_keeps_its_colours() {
    let gs = "<< /H << /ca 0.5 >> >>";
    let [r, g, b] =
        rgb_at(group_with_gs("0 1 0 0 k /H gs q 80 0 0 80 10 10 cm /Im Do Q", gs), 50, 50);
    assert!(
        (100..=160).contains(&r) && (r as i32 - g as i32).abs() < 16,
        "image: {r},{g},{b}"
    );
    let [r, g, b] =
        rgb_at(group_with_gs("0 1 0 0 k /H gs q 10 10 80 80 re W n /Sh sh Q", gs), 50, 50);
    assert!(
        (100..=160).contains(&r) && (r as i32 - g as i32).abs() < 16,
        "shading: {r},{g},{b}"
    );
}

/// Multiply of opaque cyan over black at half alpha: §11.3.4 blends with the
/// backdrop's colour (K 1), weighted by its alpha, giving C 1, K 0.5;
/// blending the alpha-weighted ink (K 0.5) gave K 0.25.
#[test]
fn test_a_blend_over_a_half_transparent_backdrop_takes_its_colour() {
    let pdf = cmyk_group_page(
        "/H gs 0 0 0 1 k 10 10 80 80 re f /M gs 1 0 0 0 k 10 10 80 80 re f",
        "/ExtGState << /H << /ca 0.5 >> /M << /BM /Multiply /ca 1 >> >>",
        "/G Do",
        "",
    );
    let got = rgb_at(pdf, 50, 50);
    let want = opaque_cmyk("1 0 0 0.5");
    assert!(close(got, want, 6), "got {got:?}, want {want:?}");
}

/// An isolated group with no `/CS` inside a CMYK group is blended in CMYK on
/// a plane of its own and composited onto its parent in CMYK: half-transparent
/// black in it, over the outer group's magenta, is half black and half
/// magenta (not black and magenta both, nor the RGB mean of the two).
#[test]
fn test_a_nested_group_without_a_space_takes_its_parents_on_its_own_plane() {
    let pdf = cmyk_group_page_with_nested(
        "0 1 0 0 k 0 0 100 100 re f /N Do",
        "/ExtGState << /H << /ca 0.5 >> >>",
        "/G Do",
        "",
        "/H gs 0 0 0 1 k 10 10 80 80 re f",
    );
    let got = rgb_at(pdf, 50, 50);
    let want = opaque_cmyk("0 0.5 0 0.5");
    assert!(close(got, want, 8), "got {got:?}, want {want:?}");
}
