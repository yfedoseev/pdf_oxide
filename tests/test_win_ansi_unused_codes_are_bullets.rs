//! WinAnsiEncoding maps each code over octal 40 that it leaves unused to its bullet
//! (ISO 32000-1:2008 Annex D.2, note 3). Octal 177 is the first of them.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::PdfDocument;

/// A page that shows `text` in a font with these entries.
fn page(font: &str, text: &str) -> PdfDocument {
    let content = format!("BT /F1 24 Tf 20 50 Td ({text}) Tj ET");
    let object = |id, body: &str| (id, 0, body.as_bytes().to_vec());
    let file = build_pdf_from_objects(&[
        object(1, "<< /Type /Catalog /Pages 2 0 R >>"),
        object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        object(
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] /Contents 4 0 R /Resources << \
             /Font << /F1 5 0 R >> >> >>",
        ),
        (4, 0, stream_body("", content.as_bytes())),
        object(5, &format!("<< /Type /Font {font} >>")),
    ]);
    PdfDocument::from_bytes(file).expect("open")
}

fn text_of(font: &str, text: &str) -> String {
    page(font, text)
        .extract_text(0)
        .expect("text")
        .trim_end()
        .to_string()
}

const HELVETICA: &str = "/Subtype /Type1 /BaseFont /Helvetica";

#[test]
fn test_each_unused_code_reads_as_a_bullet() {
    for font in [
        format!("{HELVETICA} /Encoding /WinAnsiEncoding"),
        format!("{HELVETICA} /Encoding << /BaseEncoding /WinAnsiEncoding /Differences [65 /B] >>"),
        "/Subtype /TrueType /BaseFont /Arial /Encoding /WinAnsiEncoding".to_string(),
    ] {
        for code in ["177", "201", "215", "217", "220", "235"] {
            assert_eq!(
                text_of(&font, &format!("\\{code} First item")),
                "\u{2022} First item",
                "{font} {code}"
            );
        }
    }
}

/// The characters, not only the text, are there, and each has the width of the bullet.
#[test]
fn test_an_unused_code_is_as_wide_as_the_bullet() {
    let font = format!("{HELVETICA} /Encoding /WinAnsiEncoding");
    let boxes = |font: &str, code: &str| -> Vec<_> {
        let chars = page(font, &format!("\\{code}i"))
            .extract_chars(0)
            .expect("characters");
        chars
            .iter()
            .map(|c| (c.char, c.bbox.x, c.bbox.width))
            .collect()
    };
    let bullet = boxes(&font, "225");
    assert_eq!(bullet.len(), 2);
    let based =
        format!("{HELVETICA} /Encoding << /BaseEncoding /WinAnsiEncoding /Differences [65 /B] >>");
    for code in ["177", "201", "215", "217", "220", "235"] {
        assert_eq!(boxes(&font, code), bullet, "{code}");
        assert_eq!(boxes(&based, code), bullet, "{code}");
    }
}

/// Other encodings have no such rule, a name in `/Differences` stands, and controls show nothing.
#[test]
fn test_only_the_unused_codes_of_the_encoding_are_bullets() {
    let win_ansi = format!("{HELVETICA} /Encoding /WinAnsiEncoding");
    assert_eq!(text_of(&win_ansi, "a\\001\\012b"), "ab");
    let standard = format!("{HELVETICA} /Encoding /StandardEncoding");
    assert_eq!(text_of(&standard, "a\\177b"), "ab");
    let named = format!(
        "{HELVETICA} /Encoding << /BaseEncoding /WinAnsiEncoding /Differences [127 /section] >>"
    );
    assert_eq!(text_of(&named, "a\\177b"), "a\u{A7}b");
}

#[cfg(feature = "rendering")]
#[test]
fn test_an_unused_code_is_drawn_as_the_bullet() {
    use pdf_oxide::rendering::{PageRenderer, RenderOptions};
    let drawn = |code: &str| {
        let doc = page(&format!("{HELVETICA} /Encoding /WinAnsiEncoding"), &format!("\\{code}"));
        let options = RenderOptions::with_dpi(72).as_raw();
        PageRenderer::new(options)
            .render_page(&doc, 0)
            .expect("render")
            .data
    };
    let bullet = drawn("225");
    assert!(bullet.as_chunks::<4>().0.iter().any(|pixel| pixel[0] < 128));
    for code in ["177", "201", "215"] {
        assert!(drawn(code) == bullet, "{code}");
    }
}
