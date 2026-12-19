//! A clipping operator (`W` / `W*`) does not alter the clip where it
//! appears. The intersected clip takes effect only after the terminating
//! painting operator has run, so a stroke or fill that carries `W` must not
//! be clipped by its own path.
#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, render_separation, RenderOptions, RenderedImage};

fn obj(buf: &mut Vec<u8>, off: &mut [usize], id: usize, body: &str) {
    off[id] = buf.len();
    buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
}

/// One 100x100 page with the given content stream.
fn pdf(content: &str) -> Vec<u8> {
    let count = 5;
    let mut buf = Vec::new();
    let mut off = vec![0usize; count];
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        4,
        &format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    );
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {count}\n0000000000 65535 f \n").as_bytes());
    for o in off.iter().take(count).skip(1) {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

fn render(content: &str) -> RenderedImage {
    let doc = PdfDocument::from_bytes(pdf(content)).expect("fixture parses");
    render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("renders")
}

fn pixel(img: &RenderedImage, x: u32, y_up: u32) -> [u8; 3] {
    let y = img.height - 1 - y_up;
    let i = ((y * img.width + x) * 4) as usize;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

#[test]
fn test_stroke_with_clip_operator_is_not_clipped_by_its_own_path() {
    // A 20 wide stroke centred on the rectangle edge at x = 20 covers
    // x = 10..30; the half outside the rectangle (x < 20) must be painted.
    let img = render("1 0 0 RG 20 w 20 20 60 60 re W S");
    assert_eq!(pixel(&img, 15, 50), [255, 0, 0], "outer half of the stroke is lost");
    assert_eq!(pixel(&img, 25, 50), [255, 0, 0], "inner half of the stroke");
}

#[test]
fn test_clip_from_painting_operator_still_clips_later_content() {
    // After the stroke the clip is the rectangle: a later fill covering the
    // whole page is limited to it, so the area outside the stroke stays white.
    let img = render("1 0 0 RG 2 w 20 20 60 60 re W S 0 0 1 rg 0 0 100 100 re f");
    assert_eq!(pixel(&img, 50, 50), [0, 0, 255], "inside the clip is filled");
    assert_eq!(pixel(&img, 5, 50), [255, 255, 255], "outside the clip stays blank");
}

#[test]
fn test_fill_with_clip_operator_covers_edges_once() {
    // A rectangle on a half-pixel boundary has 50% edge coverage; painting
    // it through its own anti-aliased clip would square that coverage.
    let plain = render("0.5 g 20.5 20.5 60 60 re f");
    let clipped = render("0.5 g 20.5 20.5 60 60 re W f");
    assert_eq!(pixel(&clipped, 20, 50), pixel(&plain, 20, 50), "left edge pixel");
    assert_eq!(pixel(&clipped, 50, 20), pixel(&plain, 50, 20), "bottom edge pixel");
}

#[test]
fn test_clip_ending_in_no_paint_operator_is_unchanged() {
    // `W n`, the common form, paints nothing itself and clips what follows.
    let img = render("20 20 60 60 re W n 0 1 0 rg 0 0 100 100 re f");
    assert_eq!(pixel(&img, 50, 50), [0, 255, 0]);
    assert_eq!(pixel(&img, 10, 50), [255, 255, 255]);
}

#[test]
fn test_separation_stroke_with_clip_operator_is_not_clipped_by_its_own_path() {
    let doc =
        PdfDocument::from_bytes(pdf("1 0 0 0 K 20 w 20 20 60 60 re W S")).expect("fixture parses");
    let plate = render_separation(&doc, 0, "Cyan", 72).expect("plate renders");
    let y = plate.height - 1 - 50;
    let at = |x: u32| plate.data[(y * plate.width + x) as usize];
    assert_eq!(at(15), 255, "outer half of the stroke is lost on the plate");
    assert_eq!(at(25), 255);
}
