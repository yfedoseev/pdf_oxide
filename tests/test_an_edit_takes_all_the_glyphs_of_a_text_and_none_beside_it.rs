//! Who takes a text away takes every glyph it was read from: also one whose ink is all below
//! the line, and one that has no advance and stands at its end. The text that only touches it
//! keeps all of its own (ISO 32000-1:2008 §9.4.4).

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::PdfDocument;

/// A page of this content, with Helvetica as /F1, an embedded font as /F2, and as /F3
/// Helvetica with a code (1) for a combining accent, which has no advance.
fn page(content: &str) -> Vec<u8> {
    const PROGRAM: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");
    let embedded_widths = "600 ".repeat(95);
    let widths = format!("0 {}{}", "0 ".repeat(30), "556 ".repeat(95));
    let bodies = [
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 9 0 R >> >> >>"
            .to_vec(),
        stream_body("", content.as_bytes()),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /Plain /Encoding /WinAnsiEncoding \
             /FirstChar 32 /LastChar 126 /Widths [{embedded_widths}] /FontDescriptor 7 0 R >>"
        )
        .into_bytes(),
        b"<< /Type /FontDescriptor /FontName /Plain /Flags 32 /FontBBox [-200 -250 1200 950] \
          /ItalicAngle 0 /Ascent 900 /Descent -250 /CapHeight 700 /StemV 80 /FontFile2 8 0 R >>"
            .to_vec(),
        stream_body(&format!("/Length1 {}", PROGRAM.len()), PROGRAM),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 1 /LastChar 126 \
             /Widths [{widths}] /Encoding << /BaseEncoding /WinAnsiEncoding \
             /Differences [1 /acutecomb] >> >>"
        )
        .into_bytes(),
    ];
    let objects: Vec<(u32, u16, Vec<u8>)> = (1..).zip(bodies).map(|(id, b)| (id, 0, b)).collect();
    build_pdf_from_objects(&objects)
}

/// The strings that are drawn on the page, one after the other.
fn drawn_on(bytes: Vec<u8>) -> String {
    let document = PdfDocument::from_bytes(bytes).expect("document");
    let content = document.get_page_content_data(0).expect("content");
    let content: String = content.iter().map(|&b| char::from(b)).collect();
    content
        .split('(')
        .skip(1)
        .map(|after| after.split(')').next().unwrap_or_default())
        .collect()
}

/// Takes away the one element that reads `word`; what is drawn then.
fn drawn_without(bytes: &[u8], word: &str, how: &str) -> String {
    let mut editor = DocumentEditor::from_bytes(bytes.to_vec()).expect("editor");
    let mut page = editor.get_page(0).expect("page");
    let texts: Vec<String> = page
        .find_text(|_| true)
        .iter()
        .map(|text| text.text().to_string())
        .collect();
    let found: Vec<_> = page
        .find_text(|text| text.text() == word)
        .iter()
        .map(|text| text.id())
        .collect();
    assert_eq!(found.len(), 1, "{how}: {texts:?}");
    assert!(page.remove_element(found[0]), "{how}");
    editor.save_page(page).expect("save page");
    let saved = editor.save_to_bytes_with_options(SaveOptions::full_rewrite());
    drawn_on(saved.expect("save"))
}

/// The matrices a line of text is set in: upright, a quarter and a half turn, and mirrored.
const LINES: [(&str, &str); 4] = [
    ("upright", "1 0 0 1 300 400"),
    ("a quarter turn", "0 1 -1 0 300 400"),
    ("a half turn", "-1 0 0 -1 300 400"),
    ("mirrored", "1 0 0 -1 300 400"),
];

#[test]
fn test_a_removed_text_leaves_no_underscore() {
    for font in ["F1", "F2"] {
        for size in [4, 12, 40] {
            for (how, line) in LINES {
                let bytes = page(&format!(
                    "BT /F1 12 Tf 20 760 Td (above) Tj ET \
                     BT /{font} {size} Tf {line} Tm (_file_name_) Tj ET \
                     BT /F1 12 Tf 20 20 Td (below) Tj ET"
                ));
                let how = format!("{font}, {size}, {how}");
                assert_eq!(drawn_without(&bytes, "_file_name_", &how), "abovebelow", "{how}");
            }
        }
    }
}

#[test]
fn test_a_removed_text_leaves_no_mark_at_its_end() {
    for (how, line) in LINES {
        let bytes = page(&format!("BT /F3 12 Tf {line} Tm (caf\u{1}e\u{1}) Tj ET"));
        assert_eq!(drawn_without(&bytes, "caf\u{301}e\u{301}", how), "", "{how}");
    }
}

/// Two runs of one line, in sequences of their own, that touch.
#[test]
fn test_a_removed_text_leaves_the_letters_that_touch_it() {
    for size in [4, 12, 40] {
        for (how, line) in LINES {
            let bytes = page(&format!(
                "BT /F1 {size} Tf {line} Tm /P <</MCID 0>> BDC (Hen_) Tj EMC \
                 /P <</MCID 1>> BDC (_Box) Tj EMC ET"
            ));
            let how = format!("{size}, {how}");
            assert_eq!(drawn_without(&bytes, "Hen_", &how), "_Box", "{how}");
            assert_eq!(drawn_without(&bytes, "_Box", &how), "Hen_", "{how}");
        }
    }
}

/// Lines set solid, or closer, have the baseline of one where the next one's letters end:
/// who takes one away leaves the lines above and below it whole.
#[test]
fn test_lines_set_solid_stay_when_the_one_between_them_goes() {
    for font in ["F1", "F2"] {
        for leading in [12.0, 11.0, 13.0] {
            let content = format!(
                "BT /{font} 12 Tf 20 700 Td (-Keep' this_) Tj 0 -{leading} Td (Remove_gone) Tj \
                 0 -{leading} Td (-Keep' too_) Tj ET"
            );
            let left = drawn_without(&page(&content), "Remove_gone", font);
            assert_eq!(left, "-Keep' this_-Keep' too_", "{font}, {leading}");
        }
    }
}
