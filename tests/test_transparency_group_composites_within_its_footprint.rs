//! A transparency group is rendered into a pixmap the size of its own device
//! footprint and composited back in place; what the page shows is the same
//! as when the group pixmap covered the whole page.
//!
//! §11.6.6: a group's result is composited into its parent under the alpha
//! and blend mode in force at the `Do`. The group pixmap used to be
//! page-sized whatever the group's `/BBox`, and the composite — a per-pixel
//! blend over every pixel of that pixmap — was 14 ms per group at 144 dpi,
//! eight groups making 112 ms of a 200 ms render. The pixmap now
//! covers the `/BBox` under the form's matrix, so these pin what must not
//! change: the group's colour under its alpha inside the box, the page
//! untouched outside it, the parent's content preserved when a non-isolated
//! group under full alpha is seeded from it, and a box that reaches past the
//! page edge still composited where it lands. All four pass on the
//! page-sized implementation too.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 200 × 200 page: `before` drawn first, then form `/Fx` under the given
/// ExtGState, then `after`.
fn page(
    gs: &str,
    form_matrix: &str,
    bbox: &str,
    group: &str,
    before: &str,
    after: &str,
) -> Vec<u8> {
    let form = "1 0 0 rg 0 0 100 100 re f\n";
    let content = format!("{before}q /GS gs 1 0 0 1 50 50 cm /Fx Do Q\n{after}");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /XObject << /Fx 5 0 R >> /ExtGState << /GS 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox {bbox} /Matrix {form_matrix} \
             /Group << /S /Transparency /CS /DeviceRGB {group} >> /Length {} >>\nstream\n{form}\nendstream",
            form.len()
        ),
        format!("<< /Type /ExtGState {gs} >>"),
    ];
    let mut pdf: Vec<u8> = b"%PDF-1.4\n".to_vec();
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

fn at(img: &image::RgbImage, x: u32, y: u32) -> [u8; 3] {
    let p = img.get_pixel(x, 200 - y);
    [p[0], p[1], p[2]]
}

#[test]
fn test_group_under_half_alpha_is_half_red_inside_its_box_and_nothing_outside() {
    let img = render(page("/ca 0.5", "[1 0 0 1 0 0]", "[0 0 100 100]", "/I true", "", ""));
    let inside = at(&img, 100, 100);
    assert!(
        inside[0] > 250 && (120..=136).contains(&inside[1]),
        "half red over white: {inside:?}"
    );
    assert_eq!(at(&img, 30, 30), [255, 255, 255], "outside the box the page is untouched");
    assert_eq!(at(&img, 170, 170), [255, 255, 255]);
}

#[test]
fn test_non_isolated_group_under_full_alpha_keeps_the_parent_everywhere() {
    // A blue page-wide bar under the group; the group is not isolated and is
    // composited trivially, so it is seeded from the parent and written back.
    let img = render(page(
        "/ca 1",
        "[1 0 0 1 0 0]",
        "[0 0 100 100]",
        "/I false",
        "0 0 1 rg 0 90 200 20 re f\n",
        "",
    ));
    assert_eq!(at(&img, 100, 100), [255, 0, 0], "the group's red covers the bar inside the box");
    assert_eq!(at(&img, 20, 100), [0, 0, 255], "the bar survives left of the box");
    assert_eq!(at(&img, 180, 100), [0, 0, 255], "and right of it");
    assert_eq!(at(&img, 20, 20), [255, 255, 255]);
}

#[test]
fn test_group_whose_box_leaves_the_page_is_composited_where_it_lands() {
    // The form's own matrix pushes the box 80 units right and up, so half
    // of it lies off the 200 × 200 page.
    let img = render(page("/ca 0.5", "[1 0 0 1 80 80]", "[0 0 100 100]", "/I true", "", ""));
    let inside = at(&img, 190, 190);
    assert!(inside[0] > 250 && (120..=136).contains(&inside[1]), "{inside:?}");
    assert_eq!(at(&img, 100, 100), [255, 255, 255], "below the shifted box");
}

#[test]
fn test_content_after_the_group_is_drawn_over_it() {
    let img = render(page(
        "/ca 0.5",
        "[1 0 0 1 0 0]",
        "[0 0 100 100]",
        "/I true",
        "",
        "0 1 0 rg 90 90 20 20 re f\n",
    ));
    assert_eq!(at(&img, 100, 100), [0, 255, 0], "the later green fill is on top");
    let red = at(&img, 60, 60);
    assert!(red[0] > 250 && (120..=136).contains(&red[1]), "{red:?}");
}
