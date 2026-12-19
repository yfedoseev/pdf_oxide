//! A text-field widget that carries no `/AP` is drawn from the field's value.
//!
//! ISO 32000-1:2008 §12.7.3.3: when a field's value is not known to the file,
//! "the conforming reader shall construct an appearance stream dynamically"
//! from the field's `/V`, `/DA` and `/Q`. Table 220 makes `/FT`, `/V` and
//! `/Ff` inheritable, so a kid whose type and value sit on its parent is the
//! same field. A widget with a value and no appearance rendered blank.
//!
//! The page is 200 x 100 with white paper and one widget over the lower
//! band; every dark pixel is the field's text.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A one-page PDF with `extra` objects numbered from 5 on, and the widget as
/// object 4.
fn file(widget: &str, extra: &[&str]) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Annots [4 0 R] >>".to_string(),
        format!("<< /Type /Annot /Subtype /Widget /Rect [10 10 190 40] {widget} >>"),
    ];
    objects.extend(extra.iter().map(|s| s.to_string()));
    let mut pdf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

fn render(pdf: Vec<u8>) -> image::RgbImage {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let png = render_page(&doc, 0, &opts).expect("render").data;
    image::load_from_memory(&png)
        .expect("PNG decodes")
        .to_rgb8()
}

/// The horizontal extent (min x, max x) of dark pixels inside the widget's
/// rectangle, or `None` when it holds none. Rows are PDF y 10..40 on a
/// 100-high page.
fn ink_extent(img: &image::RgbImage) -> Option<(u32, u32)> {
    let mut extent: Option<(u32, u32)> = None;
    for y in 60..90 {
        for x in 10..190 {
            let p = img.get_pixel(x, y);
            if p[0] < 128 && p[1] < 128 && p[2] < 128 {
                extent = Some(match extent {
                    Some((lo, hi)) => (lo.min(x), hi.max(x)),
                    None => (x, x),
                });
            }
        }
    }
    extent
}

#[test]
fn test_text_field_value_is_drawn_when_the_widget_has_no_appearance() {
    let img = render(file("/FT /Tx /T (name) /V (Hello world) /DA (/Helv 14 Tf 0 g)", &[]));
    assert!(ink_extent(&img).is_some(), "the field's value was not drawn");
}

#[test]
fn test_text_field_without_a_value_stays_blank() {
    let img = render(file("/FT /Tx /T (name) /DA (/Helv 14 Tf 0 g)", &[]));
    assert!(ink_extent(&img).is_none());
}

#[test]
fn test_text_field_type_and_value_are_inherited_from_the_parent() {
    let img = render(file(
        "/Parent 5 0 R /T (entry)",
        &["<< /FT /Tx /T (group) /V (Inherited) /DA (/Helv 14 Tf 0 g) /Kids [4 0 R] >>"],
    ));
    assert!(ink_extent(&img).is_some(), "an inherited /V was not drawn");
}

#[test]
fn test_text_field_is_aligned_by_its_quadding() {
    let left = ink_extent(&render(file("/FT /Tx /T (n) /V (ab) /DA (/Helv 14 Tf 0 g) /Q 0", &[])))
        .expect("left ink");
    let right = ink_extent(&render(file("/FT /Tx /T (n) /V (ab) /DA (/Helv 14 Tf 0 g) /Q 2", &[])))
        .expect("right ink");
    assert!(left.0 < 20, "left-aligned text starts at the left edge: {left:?}");
    assert!(right.1 > 180, "right-aligned text ends at the right edge: {right:?}");
}

#[test]
fn test_comb_field_spreads_its_characters_over_the_cells() {
    // Ff bit 25 (comb) = 1 << 24; four cells over the 180-wide box.
    let img = render(file(
        "/FT /Tx /T (n) /V (1111) /Ff 16777216 /MaxLen 4 /DA (/Helv 14 Tf 0 g)",
        &[],
    ));
    let (lo, hi) = ink_extent(&img).expect("comb ink");
    assert!(hi - lo > 100, "comb characters span the box, not one run: {lo}..{hi}");
}

#[test]
fn test_password_field_does_not_draw_its_value() {
    // Ff bit 14 (password) = 1 << 13. Four masked characters are narrower
    // than the value would be only by their glyphs, so compare ink to a
    // plain field: the masks are asterisks, which sit high in the line.
    let plain = render(file("/FT /Tx /T (n) /V (WWWWWWWW) /DA (/Helv 14 Tf 0 g)", &[]));
    let masked = render(file("/FT /Tx /T (n) /V (WWWWWWWW) /Ff 8192 /DA (/Helv 14 Tf 0 g)", &[]));
    let (plain, masked) = (ink_extent(&plain).unwrap(), ink_extent(&masked).unwrap());
    assert!(
        masked.1 - masked.0 < plain.1 - plain.0,
        "asterisks are narrower than W: {masked:?} vs {plain:?}"
    );
}

#[test]
fn test_a_carriage_return_and_line_feed_is_one_line_break() {
    let multiline = |value: &str| {
        render(file(&format!("/FT /Tx /T (n) /V ({value}) /Ff 4096 /DA (/Helv 8 Tf 0 g)"), &[]))
    };
    let (crlf, lf) = (multiline("a\\r\\nb"), multiline("a\\nb"));
    assert_eq!(crlf.as_raw(), lf.as_raw(), "CR LF drew a blank line");
}
