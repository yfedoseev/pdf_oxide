//! A slide page turned a quarter (`/Rotate 90`) whose text runs up the sheet:
//! each item's bullet, drawn in the same text run as the item and set apart
//! by a kern, is read with its item in Markdown and HTML, and a dash
//! sub-item set in the body size is an item, not a heading.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// One line running up the sheet: the text matrix turns a quarter
/// counter-clockwise, so the line's own axis points up the page and the next
/// line lies to its right (on the sheet, which is turned, below it).
fn line(c: &mut String, size: f32, x: f32, y: f32, marker: &str, text: &str) {
    c.push_str(&format!(
        "BT /F1 1 Tf 0 {size} -{size} 0 {x} {y} Tm [({marker})-456 ({text})] TJ ET\n"
    ));
}

fn page() -> Vec<u8> {
    let mut c = String::new();
    line(&mut c, 40.0, 60.0, 120.0, "", "Detector Paradigms");
    // The page's own footer, small: the items are then set larger than the
    // body, as a slide's are.
    line(&mut c, 12.0, 580.0, 120.0, "", "Talk of March, slide 1");
    let mut x = 130.0;
    for (item, sub) in [
        (
            "first point of the talk about the tank",
            "one large volume with a single drift region",
        ),
        (
            "second point of the talk about the beam",
            "many small modules with horizontal drift",
        ),
    ] {
        line(&mut c, 24.0, x, 120.0, "\\225", item);
        x += 32.0;
        line(&mut c, 24.0, x, 140.0, "\\226", sub);
        x += 32.0;
    }
    let mut buf = Vec::new();
    let mut off = vec![0usize; 6];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate 90 \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, c.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_bullet_in_a_turned_pages_text_run_is_read_with_its_item() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();

    for item in ["first point", "second point"] {
        let line = md
            .lines()
            .find(|l| l.contains(item))
            .unwrap_or_else(|| panic!("{item} lost: {md}"));
        assert!(line.starts_with("- "), "markdown: {item:?} is no list item: {md}");
    }
    for sub in ["one large volume", "many small modules"] {
        let line = md
            .lines()
            .find(|l| l.contains(sub))
            .unwrap_or_else(|| panic!("{sub} lost: {md}"));
        assert!(!line.starts_with('#'), "markdown: the sub-item is a heading: {md}");
    }

    assert!(!html.contains("<p>\u{2022}</p>"), "html: a bullet stands alone: {html}");
    assert!(!html.contains("<p>\u{2013}</p>"), "html: a dash stands alone: {html}");
    for text in [
        "first point",
        "second point",
        "one large volume",
        "many small modules",
    ] {
        let at = html
            .find(text)
            .unwrap_or_else(|| panic!("{text} lost: {html}"));
        let open = html[..at].rfind('<').map(|i| &html[i..at]).unwrap_or("");
        assert!(open.starts_with("<li"), "html: {text:?} is no list item ({open:?}): {html}");
    }
}
