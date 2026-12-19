//! Rendering a region of a page must produce exactly the pixels that region
//! occupies in the full-page render.
//!
//! ISO 32000-1:2008 §8.3.2.3 fixes the mapping from user space to device
//! space for a page, and nothing in it depends on how much of the resulting
//! raster a consumer intends to keep. So a region render is not an
//! approximation of a crop — it is the same rasterisation with a smaller
//! buffer and a translated origin, and any difference is a defect.
//!
//! That equality is the whole safety argument for an earlier report. `render_page_region`
//! rendered the entire page and cropped the finished raster, which its own
//! comment called "wasteful if the crop is tiny": on a 2384x4533 pt AutoCAD
//! sheet with 3.9M operators, a 256x256 crop cost 1,914-1,936 ms, nearly all
//! of it spent rasterising pixels that were then thrown away. Sizing the
//! pixmap to the crop and translating the base transform makes the cost
//! proportional to what was asked for.
//!
//! This file is the guard that the shortcut is a shortcut and not a change of
//! output. It compares against the full render rather than against a stored
//! golden, so it cannot drift: if the page rendering changes for an unrelated
//! reason, both sides move together and the test still means what it says.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, render_page_region, RenderOptions};

/// A 200x200 page carrying content in all four quadrants, so a crop of any
/// one of them is distinguishable from a crop of another — without which a
/// region render of the wrong part of the page would still match a blank
/// expectation.
fn quadrants_pdf() -> Vec<u8> {
    let content: &[u8] = b"1 0 0 rg 10 110 80 80 re f\n\
                           0 1 0 rg 110 110 80 80 re f\n\
                           0 0 1 rg 10 10 80 80 re f\n\
                           0 0 0 rg 110 10 80 80 re f\n\
                           0.5 g 0 0 m 200 200 l 2 w S\n";

    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
          /Resources << >> >>"
            .to_vec(),
    ];
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(content);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);

    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

fn rgba(bytes: &[u8]) -> image::RgbaImage {
    image::load_from_memory(bytes)
        .expect("decode png")
        .to_rgba8()
}

/// Compare a region render with the same rectangle taken out of the full
/// render, reporting the worst channel difference and where it is.
fn compare(crop_pt: (f32, f32, f32, f32)) -> (u8, usize) {
    let doc = PdfDocument::from_bytes(quadrants_pdf()).expect("open synthetic pdf");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;

    let full = rgba(&render_page(&doc, 0, &opts).expect("full render").data);
    let region = rgba(
        &render_page_region(&doc, 0, crop_pt, &opts)
            .expect("region render")
            .data,
    );

    // PDF y is bottom-left origin, image y is top-left; the region's top edge
    // in image space is therefore measured down from the page height.
    let (x_pt, y_pt, w_pt, h_pt) = crop_pt;
    let x0 = x_pt.round() as u32;
    let y0 = (200.0 - (y_pt + h_pt)).round() as u32;

    assert_eq!(
        (region.width(), region.height()),
        (w_pt.round() as u32, h_pt.round() as u32),
        "the region render must be exactly the requested size at 72 dpi"
    );

    let (mut worst, mut differing) = (0u8, 0usize);
    for y in 0..region.height() {
        for x in 0..region.width() {
            let a = region.get_pixel(x, y).0;
            let b = full.get_pixel(x0 + x, y0 + y).0;
            let d = (0..4).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
            if d > 0 {
                differing += 1;
                worst = worst.max(d);
            }
        }
    }
    (worst, differing)
}

#[test]
fn test_quadrant_region_equals_that_quadrant_of_the_full_render() {
    // The bottom-left quadrant: blue, crossed by the diagonal stroke, so the
    // comparison covers a fill, a stroke and paper.
    let (worst, differing) = compare((10.0, 10.0, 80.0, 80.0));
    assert_eq!(
        differing, 0,
        "a region render must be the identical rasterisation with a translated origin, \
         not a re-rasterisation: {differing} pixels differ, worst channel delta {worst}"
    );
}

#[test]
fn test_off_origin_region_equals_its_crop_too() {
    // An offset that is not on a quadrant boundary, so a translation applied
    // with the wrong sign or in the wrong space cannot coincidentally match.
    let (worst, differing) = compare((37.0, 61.0, 90.0, 54.0));
    assert_eq!(
        differing, 0,
        "an off-origin region must equal its crop as well: {differing} pixels differ, \
         worst channel delta {worst}"
    );
}

#[test]
fn test_comparison_can_fail() {
    // The control. Comparing one region against the WRONG part of the full
    // render must differ — without this, a bug that made both sides blank,
    // or a comparison that always read the same pixel twice, would pass the
    // two assertions above.
    let doc = PdfDocument::from_bytes(quadrants_pdf()).expect("open synthetic pdf");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let full = rgba(&render_page(&doc, 0, &opts).expect("full render").data);
    let region = rgba(
        &render_page_region(&doc, 0, (10.0, 10.0, 80.0, 80.0), &opts)
            .expect("region")
            .data,
    );

    // The blue quadrant against the green one.
    let mut differing = 0usize;
    for y in 0..region.height() {
        for x in 0..region.width() {
            if region.get_pixel(x, y).0 != full.get_pixel(110 + x, 10 + y).0 {
                differing += 1;
            }
        }
    }
    assert!(
        differing > 1000,
        "comparing the bottom-left region against the top-right of the page must differ \
         in most pixels (got {differing}); if it does not, the comparison above proves \
         nothing"
    );
}

/// A one-page document with the given page-dictionary entries and content.
fn page_pdf(page_entries: &str, content: &[u8]) -> Vec<u8> {
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!("<< /Type /Page /Parent 2 0 R {page_entries} /Contents 4 0 R /Resources << >> >>")
            .into_bytes(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

fn raw_72() -> RenderOptions {
    RenderOptions::with_dpi(72).as_raw()
}

#[test]
fn test_a_raw_region_render_equals_that_crop_of_the_raw_full_page() {
    let doc = PdfDocument::from_bytes(quadrants_pdf()).expect("open");
    let full = render_page(&doc, 0, &raw_72()).expect("full render");
    let (x_pt, y_pt, w_pt, h_pt) = (110.0, 110.0, 80.0, 80.0);
    let region = render_page_region(&doc, 0, (x_pt, y_pt, w_pt, h_pt), &raw_72())
        .expect("a raw region render");
    let (w, h) = (region.width as usize, region.height as usize);
    assert_eq!((w, h), (80, 80), "the region is the size asked for");
    assert_eq!(region.data.len(), w * h * 4, "raw RGBA, four bytes a pixel");
    let full_w = full.width as usize;
    let (x0, y0) = (x_pt as usize, (200.0 - (y_pt + h_pt)) as usize);
    for row in 0..h {
        let from = ((y0 + row) * full_w + x0) * 4;
        assert_eq!(
            &region.data[row * w * 4..(row + 1) * w * 4],
            &full.data[from..from + w * 4],
            "row {row} of the region differs from that row of the full page"
        );
    }
}

/// Whether every pixel of `img` inside a two-pixel margin is opaque red.
fn interior_is_red(img: &pdf_oxide::rendering::RenderedImage) -> bool {
    let (w, h) = (img.width as usize, img.height as usize);
    (2..h.saturating_sub(2)).all(|y| {
        (2..w.saturating_sub(2)).all(|x| {
            let p = &img.data[(y * w + x) * 4..(y * w + x) * 4 + 4];
            p == [255, 0, 0, 255]
        })
    })
}

#[test]
fn test_a_region_of_a_cropped_page_is_the_region_asked_for() {
    // The region is given in user space; the page shows only its crop box.
    let content = b"0 1 0 rg 0 0 400 400 re f 1 0 0 rg 200 200 50 50 re f";
    let doc = PdfDocument::from_bytes(page_pdf(
        "/MediaBox [0 0 400 400] /CropBox [100 100 300 300]",
        content,
    ))
    .expect("open");
    let region =
        render_page_region(&doc, 0, (200.0, 200.0, 50.0, 50.0), &raw_72()).expect("region");
    assert_eq!((region.width, region.height), (50, 50));
    assert!(
        interior_is_red(&region),
        "the region of a cropped page shows another part of it"
    );
}

#[test]
fn test_a_region_of_a_turned_or_offset_page_shows_the_user_space_it_names() {
    // A red square at user space (100, 100)-(160, 160) on a page whose media
    // box does not start at the origin; the region over the square shows red
    // however the page is turned.
    let content = b"0 1 0 rg 50 50 200 300 re f 1 0 0 rg 100 100 60 60 re f";
    for rotate in [0, 90, 180, 270, -90] {
        let doc = PdfDocument::from_bytes(page_pdf(
            &format!("/MediaBox [50 50 250 350] /Rotate {rotate}"),
            content,
        ))
        .expect("open");
        let region =
            render_page_region(&doc, 0, (100.0, 100.0, 60.0, 60.0), &raw_72()).expect("region");
        assert_eq!((region.width, region.height), (60, 60), "rotate {rotate}");
        assert!(
            interior_is_red(&region),
            "rotate {rotate}: the region shows another part of the page"
        );
    }
}

/// Where user point `(x, y)` of a page with media box `(x0, y0, w, h)` lands
/// on the page's 72-dpi raster after its `/Rotate` (Table 30: a clockwise
/// turn of the page as shown), y measured down from the top.
fn device_point(rotate: i32, media: (f32, f32, f32, f32), x: f32, y: f32) -> (f32, f32) {
    let (x0, y0, w, h) = media;
    let (u, v) = (x - x0, y - y0);
    match rotate.rem_euclid(360) {
        90 => (v, u),
        180 => (w - u, v),
        270 => (h - v, w - u),
        _ => (u, h - v),
    }
}

#[test]
fn test_a_region_of_a_turned_or_offset_page_equals_that_crop_of_the_full_render() {
    let content = b"0 1 0 rg 50 50 200 300 re f 1 0 0 rg 100 100 60 60 re f \
                    0 0 1 rg 70 260 30 40 re f 0 g 160 70 20 50 re f";
    let media = (50.0, 50.0, 200.0, 300.0);
    let (rx, ry, rw, rh) = (90.0f32, 90.0, 100.0, 120.0);
    for rotate in [0, 90, 180, 270, -90] {
        let doc = PdfDocument::from_bytes(page_pdf(
            &format!("/MediaBox [50 50 250 350] /Rotate {rotate}"),
            content,
        ))
        .expect("open");
        let full = render_page(&doc, 0, &raw_72()).expect("full");
        let region = render_page_region(&doc, 0, (rx, ry, rw, rh), &raw_72()).expect("region");
        let corners = [(rx, ry), (rx + rw, ry), (rx, ry + rh), (rx + rw, ry + rh)]
            .map(|(x, y)| device_point(rotate, media, x, y));
        let dx = corners.iter().map(|c| c.0).fold(f32::MAX, f32::min).round() as usize;
        let dy = corners.iter().map(|c| c.1).fold(f32::MAX, f32::min).round() as usize;
        let (w, h) = (region.width as usize, region.height as usize);
        let full_w = full.width as usize;
        for row in 0..h {
            let from = ((dy + row) * full_w + dx) * 4;
            assert_eq!(
                &region.data[row * w * 4..(row + 1) * w * 4],
                &full.data[from..from + w * 4],
                "rotate {rotate}: row {row} of the region differs from that crop of the full render"
            );
        }
    }
}
