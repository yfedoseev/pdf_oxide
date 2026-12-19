//! Deeply nested `q` / clip scopes in a valid file must still paint what they
//! enclose, and a hostile stream of unbalanced `q` operators must neither
//! exhaust memory nor lose the content that follows.
#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions, RenderedImage};

fn obj(buf: &mut Vec<u8>, off: &mut [usize], id: usize, body: &str) {
    off[id] = buf.len();
    buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
}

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

fn centre(img: &RenderedImage) -> [u8; 3] {
    let i = (((img.height / 2) * img.width + img.width / 2) * 4) as usize;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

#[test]
fn test_fill_under_forty_nested_page_sized_clips_paints() {
    let content = format!("{}1 0 0 rg 40 40 20 20 re f", "q 0 0 100 100 re W n ".repeat(40));
    assert_eq!(centre(&render(&content)), [255, 0, 0]);
}

#[test]
fn test_fill_after_one_hundred_thousand_unbalanced_saves_paints() {
    let content = format!("{}1 0 0 rg 40 40 20 20 re f", "q ".repeat(100_000));
    assert_eq!(centre(&render(&content)), [255, 0, 0]);
}

#[test]
fn test_fill_after_many_nested_narrowing_clips_is_confined_to_the_innermost() {
    // Guard: nesting that does narrow the region still confines the paint.
    let mut content = String::new();
    for i in 0..40 {
        // Each clip shrinks by 1 unit per side; all contain the next.
        content.push_str(&format!("q {i} {i} {} {} re W n ", 100 - 2 * i, 100 - 2 * i));
    }
    content.push_str("0 0 1 rg 0 0 100 100 re f");
    let img = render(&content);
    assert_eq!(centre(&img), [0, 0, 255], "inside every clip");
    let corner = (((img.height - 1 - 50) * img.width + 5) * 4) as usize;
    assert_eq!(&img.data[corner..corner + 3], &[255, 255, 255], "outside the innermost clip");
}
