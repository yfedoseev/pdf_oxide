//! Each element of a knockout group replaces the elements before it in
//! proportion to its shape, and `/AIS true` makes the alpha constant part of
//! that shape.
//!
//! ISO 32000-1:2008 §11.4.6: an element composites with the group's initial
//! backdrop, and replaces the earlier result by its shape; §11.3.7.2: under
//! `/AIS true` the alpha constants are shape, not opacity. An anti-aliased
//! edge of the later element is a partly shaped pixel, so it keeps the
//! complementary share of the earlier element rather than taking the pixel
//! outright.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page showing a knockout group whose content is `form`, with the
/// ExtGState `/A` of `gs`, and an optional-content group `/Hidden` that is
/// off by default.
fn page(form: &str, gs: &str) -> Vec<u8> {
    let content = "/Fm0 Do";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R] \
         /D << /OFF [6 0 R] >> >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /XObject << /Fm0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] \
             /Group << /S /Transparency /K true >> \
             /Resources << /ExtGState << /A << {gs} >> >> \
             /Properties << /Hidden 6 0 R >> >> /Length {} >>\n\
             stream\n{form}\nendstream",
            form.len()
        ),
        "<< /Type /OCG /Name (Hidden) >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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
    pdf
}

/// RGB at PDF points, y up, 72 dpi.
fn pixels(pdf: Vec<u8>, points: &[(usize, usize)]) -> Vec<(i32, i32, i32)> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    points
        .iter()
        .map(|&(x, y)| {
            let i = ((h - 1 - y) * w + x) * 4;
            (i32::from(img.data[i]), i32::from(img.data[i + 1]), i32::from(img.data[i + 2]))
        })
        .collect()
}

fn near(got: (i32, i32, i32), want: (i32, i32, i32)) -> bool {
    (got.0 - want.0).abs() <= 6 && (got.1 - want.1).abs() <= 6 && (got.2 - want.2).abs() <= 6
}

/// The blue square starts half way through pixel 20, so that pixel is half
/// covered: it is half blue and half what the red square left there.
#[test]
fn test_an_anti_aliased_edge_of_the_later_element_keeps_a_share_of_the_earlier() {
    let form = "1 0 0 rg 0 0 40 40 re f 0 0 1 rg 20.5 0 40 40 re f";
    let p = pixels(page(form, ""), &[(10, 20), (30, 20), (20, 20), (70, 20)]);
    assert!(near(p[0], (255, 0, 0)), "red alone: {p:?}");
    assert!(near(p[1], (0, 0, 255)), "blue replaces red: {p:?}");
    assert!(near(p[2], (127, 0, 127)), "half blue, half red: {p:?}");
    assert!(near(p[3], (255, 255, 255)), "untouched page: {p:?}");
}

/// Under `/AIS false` the half-alpha elements overlap in one layer of the
/// later; under `/AIS true` the alpha is shape, so the overlap mixes both.
#[test]
fn test_the_alpha_constant_is_shape_under_ais_and_opacity_without_it() {
    let form = "/A gs 1 0 0 rg 0 0 40 40 re f 0 0 1 rg 20 0 40 40 re f";
    let opacity = pixels(page(form, "/ca 0.5 /AIS false"), &[(10, 20), (30, 20)]);
    assert!(near(opacity[0], (255, 127, 127)), "{opacity:?}");
    assert!(near(opacity[1], (127, 127, 255)), "one layer of the later: {opacity:?}");
    let shape = pixels(page(form, "/ca 0.5 /AIS true"), &[(10, 20), (30, 20)]);
    assert!(near(shape[0], (255, 127, 127)), "{shape:?}");
    assert!(near(shape[1], (127, 63, 191)), "a mix of both layers: {shape:?}");
}

/// A fully transparent element still has a shape: where it covers, the group
/// shows its backdrop, not the element before it; an opaque element in the
/// backdrop's colour knocks the earlier one out the same way.
#[test]
fn test_a_transparent_element_knocks_out_the_earlier_one_by_its_shape() {
    let form = "1 0 0 rg 0 0 40 40 re f /A gs 0 0 1 rg 20 0 40 40 re f";
    let p = pixels(page(form, "/ca 0"), &[(10, 20), (30, 20), (50, 20)]);
    assert!(near(p[0], (255, 0, 0)), "red alone: {p:?}");
    assert!(
        near(p[1], (255, 255, 255)),
        "the backdrop shows where the clear element covers: {p:?}"
    );
    assert!(near(p[2], (255, 255, 255)), "{p:?}");
    let form = "1 0 0 rg 0 0 40 40 re f 1 1 1 rg 20 0 40 40 re f";
    let p = pixels(page(form, ""), &[(30, 20)]);
    assert!(near(p[0], (255, 255, 255)), "an opaque white element erases the red: {p:?}");
}

/// A guard: a path in an optional-content group that is off paints nothing,
/// so it knocks nothing out of the element before it.
#[test]
fn test_a_hidden_element_leaves_the_element_before_it_intact() {
    let form = "1 0 0 rg 0 0 40 40 re f /OC /Hidden BDC 0 0 1 rg 10 0 40 40 re f EMC";
    let p = pixels(page(form, ""), &[(30, 20)]);
    assert!(near(p[0], (255, 0, 0)), "the hidden blue square must not erase the red: {p:?}");
}

/// Peak resident memory of this process in kB, where `/proc` has it.
fn peak_kb() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

/// A page the size of A3 at 150 dpi (about 4 million pixels) with a
/// knockout group of 60 strokes that each cross the whole page: the shape of
/// an element is bounded, so the group costs memory in proportion to its
/// raster, not to its raster times its elements.
#[test]
fn test_a_big_page_of_full_page_strokes_in_a_knockout_group_is_bounded() {
    let mut form = String::from("0 0 1 RG 3 w ");
    for i in 0..60 {
        form.push_str(&format!("0 {} m 842 {} l S ", i * 19, 1190 - i * 19));
    }
    let pdf = String::from_utf8(page(&form, ""))
        .unwrap()
        .replace("/MediaBox [0 0 100 100]", "/MediaBox [0 0 842 1191]")
        .replace("/BBox [0 0 100 100]", "/BBox [0 0 842 1191]");
    let before = peak_kb();
    let doc = PdfDocument::from_bytes(pdf.into_bytes()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(150).as_raw()).unwrap();
    assert!(img.width > 1700 && img.height > 2400);
    if let (Some(before), Some(after)) = (before, peak_kb()) {
        // The page, the group's backdrop and result, and the output: a few
        // times the raster. The shapes add a bounded amount.
        let raster_kb = u64::from(img.width) * u64::from(img.height) * 4 / 1024;
        assert!(
            after.saturating_sub(before) < raster_kb * 8,
            "peak grew by {} kB for a {raster_kb} kB raster",
            after.saturating_sub(before)
        );
    }
}
