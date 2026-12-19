//! A gradient built with the writer's gradient builders reaches the page.
//!
//! `LinearGradientBuilder` and `RadialGradientBuilder` produced correct
//! shading dictionaries (ISO 32000-1:2008 §8.7.4.5.3 axial, §8.7.4.5.4 radial)
//! and were exported, but no public call put one on a page: a user reading
//! the API concluded the library could paint gradients, and no document it
//! wrote ever held a shading. The page builder now paints one into a
//! rectangle — clipped to it with `W n`, drawn with `sh` from a `/Shading`
//! resource.

use pdf_oxide::layout::Color;
use pdf_oxide::writer::{DocumentBuilder, LinearGradientBuilder, PageSize, RadialGradientBuilder};
use pdf_oxide::PdfDocument;

fn with_linear() -> Vec<u8> {
    let mut builder = DocumentBuilder::new();
    let gradient =
        LinearGradientBuilder::two_color(Color::new(1.0, 0.0, 0.0), Color::new(0.0, 0.0, 1.0))
            .from(100.0, 0.0)
            .to(400.0, 0.0);
    builder
        .page(PageSize::Letter)
        .linear_gradient(100.0, 300.0, 300.0, 200.0, &gradient)
        .at(72.0, 720.0)
        .text("Gradient page")
        .done();
    builder.build().expect("build")
}

#[test]
fn test_a_linear_gradient_is_written_as_a_shading() {
    let bytes = with_linear();
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("/ShadingType 2"), "no axial shading in the file");
    let doc = PdfDocument::from_bytes(bytes.clone()).expect("open");
    assert!(doc.extract_text(0).expect("text").contains("Gradient page"));
    let page = doc.get_page(0).expect("page");
    let resources = format!("{page:?}");
    assert!(resources.contains("Shading"), "the page has no /Shading resource");
}

#[test]
fn test_a_radial_gradient_is_written_as_a_shading() {
    let mut builder = DocumentBuilder::new();
    let gradient = RadialGradientBuilder::centered(300.0, 400.0, 100.0)
        .add_stop(0.0, Color::new(1.0, 1.0, 0.0))
        .add_stop(1.0, Color::new(0.0, 0.5, 0.0));
    builder
        .page(PageSize::Letter)
        .radial_gradient(200.0, 300.0, 200.0, 200.0, &gradient)
        .done();
    let bytes = builder.build().expect("build");
    assert!(
        String::from_utf8_lossy(&bytes).contains("/ShadingType 3"),
        "no radial shading in the file"
    );
}

#[cfg(feature = "rendering")]
#[test]
fn test_a_linear_gradient_renders_from_its_start_colour_to_its_end_colour() {
    use pdf_oxide::rendering::{PageRenderer, RenderOptions};
    let doc = PdfDocument::from_bytes(with_linear()).expect("open");
    let img = PageRenderer::new(RenderOptions::default())
        .render_page(&doc, 0)
        .expect("render");
    let png = image::load_from_memory(&img.data).expect("png").to_rgb8();
    // 72 dpi default: page units are pixels; y flips.
    let (w, h) = png.dimensions();
    let sx = w as f32 / 612.0;
    let sy = h as f32 / 792.0;
    let at = |x: f32, y: f32| *png.get_pixel((x * sx) as u32, ((792.0 - y) * sy) as u32);
    let left = at(110.0, 400.0);
    let right = at(390.0, 400.0);
    let outside = at(50.0, 400.0);
    assert!(left[0] > 200 && left[2] < 60, "the start is red: {left:?}");
    assert!(right[2] > 200 && right[0] < 60, "the end is blue: {right:?}");
    assert!(
        outside[0] > 240 && outside[1] > 240,
        "the gradient stays inside its rectangle: {outside:?}"
    );
}
