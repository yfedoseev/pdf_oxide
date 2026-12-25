//! What one page or form declares does not reach the next: a colour space, or
//! a default colour space (§8.6.5.6).
#![cfg(feature = "rendering")]

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::rendering::{render_page, PageRenderer, RenderOptions};
use pdf_oxide::PdfDocument;

fn options() -> RenderOptions {
    RenderOptions::with_dpi(72).as_raw()
}

/// A page of 100 x 100 points for each of `pages` (resources and content);
/// `extra` are the objects from 3 on.
fn document(pages: &[(&str, &str)], extra: &[Vec<u8>]) -> PdfDocument {
    let first = 3 + extra.len() as u32;
    let ids: Vec<u32> = (0..pages.len() as u32).map(|i| first + 2 * i).collect();
    let kids: String = ids.iter().map(|id| format!("{id} 0 R ")).collect();
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (
            2,
            0,
            format!("<< /Type /Pages /Kids [{kids}] /Count {} >>", pages.len()).into_bytes(),
        ),
    ];
    for (id, body) in (3..).zip(extra) {
        objects.push((id, 0, body.clone()));
    }
    for (id, (resources, content)) in ids.into_iter().zip(pages) {
        let page = format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents {} 0 R \
             /Resources << {resources} >> >>",
            id + 1
        );
        objects.push((id, 0, page.into_bytes()));
        objects.push((id + 1, 0, stream_body("", content.as_bytes())));
    }
    PdfDocument::from_bytes(build_pdf_from_objects(&objects)).unwrap()
}

fn pixel(data: &[u8], x: usize, y: usize) -> [u8; 4] {
    data[4 * ((99 - y) * 100 + x)..][..4].try_into().unwrap()
}

/// A calibrated space that shows red as black: its matrix has no red.
const NO_RED: &str = "[/CalRGB << /WhitePoint [0.9505 1 1.089] /Matrix [0 0 0 0 1 0 0 0 1] >>]";

/// The page's `/DefaultRGB` is not the form's, which has resources of its own.
#[test]
fn test_a_form_does_not_take_the_pages_default_colour_space() {
    let form = stream_body(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << >>",
        b"1 0 0 rg 50 0 50 100 re f",
    );
    let resources = format!("/ColorSpace << /DefaultRGB {NO_RED} >> /XObject << /X 3 0 R >>");
    let doc = document(&[(&resources, "1 0 0 rg 0 0 50 100 re f /X Do")], &[form]);
    let image = render_page(&doc, 0, &options()).unwrap();
    assert_eq!(pixel(&image.data, 75, 50), [255, 0, 0, 255], "the form's own red");
    assert_eq!(pixel(&image.data, 25, 50), [0, 0, 0, 255], "the page's red is replaced");
}

/// An image drawn twice is decoded once, unless its colours are others the
/// second time.
#[test]
fn test_an_image_is_read_in_the_colour_spaces_of_where_it_is_drawn() {
    let image = stream_body(
        "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
         /ColorSpace /DeviceRGB",
        &[255, 0, 0],
    );
    let draw = |x: u32| format!("q 50 0 0 100 {x} 0 cm /I Do Q");
    let form = stream_body(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << /XObject << /I 3 0 R >> >>",
        draw(50).as_bytes(),
    );
    let resources =
        format!("/ColorSpace << /DefaultRGB {NO_RED} >> /XObject << /I 3 0 R /X 4 0 R >>");
    let extra = [image, form];
    for content in [format!("{} /X Do", draw(0)), format!("/X Do {}", draw(0))] {
        let doc = document(&[(&resources, &content)], &extra);
        let page = render_page(&doc, 0, &options()).unwrap();
        assert_eq!(pixel(&page.data, 25, 50), [0, 0, 0, 255], "the page's: {content}");
        assert_eq!(pixel(&page.data, 75, 50), [255, 0, 0, 255], "the form's: {content}");
    }
}

#[test]
fn test_a_page_rendered_after_another_is_as_it_is_alone() {
    let fill = "/Named cs 1 scn 0 0 100 100 re f";
    let space = "/ColorSpace << /Named [/Separation /Ink /DeviceRGB << /FunctionType 2 \
         /Domain [0 1] /C0 [1 1 1] /C1 [0 0 1] /N 1 >>] >>";
    let doc = document(&[(space, fill), ("", fill)], &[]);
    let alone = render_page(&doc, 1, &options()).unwrap();
    let mut renderer = PageRenderer::new(options());
    let first = renderer.render_page(&doc, 0).unwrap();
    assert_eq!(pixel(&first.data, 50, 50), [0, 0, 255, 255]);
    let after = renderer.render_page(&doc, 1).unwrap();
    assert!(after.data == alone.data, "the space `/Named` is the first page's alone");
}

/// §11.3.5.3: `Color` keeps the backdrop's luminosity, for a tile as for any
/// other paint.
#[test]
fn test_a_pattern_is_painted_in_a_non_separable_blend_mode() {
    let red = "1 0 0 rg 0 0 10 10 re f";
    let cell = stream_body(
        "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] /XStep 10 /YStep 10 \
         /Resources << >>",
        red.as_bytes(),
    );
    let blend = "/ExtGState << /G << /BM /Color >> >>";
    let resources = format!("{blend} /Pattern << /P 3 0 R >>");
    let backdrop = "0.5 g 0 0 100 100 re f /G gs";
    let tiled = format!("{backdrop} /Pattern cs /P scn 0 0 100 100 re f");
    let plain = format!("{backdrop} 1 0 0 rg 0 0 100 100 re f");
    let doc = document(&[(&resources, &tiled), (&resources, &plain)], &[cell]);
    let [tiled, plain] = [0, 1].map(|page| {
        let image = render_page(&doc, page, &options()).unwrap();
        pixel(&image.data, 55, 55)
    });
    // Red has the luminosity 0.3, the backdrop 0.5: 0.2 is added to each part,
    // and what is over 1 is taken in towards 0.5: 1, 0.2857, 0.2857.
    for found in [tiled, plain] {
        let expected = [255, 73, 73, 255];
        let differs = found.iter().zip(expected).any(|(a, b)| a.abs_diff(b) > 2);
        assert!(!differs, "{found:?}, not {expected:?}");
    }
}
