//! Editing a page's text in a subset simple font changes only codes the page
//! already shows, and refuses, changing nothing, rather than drop a glyph or
//! invent one:
//!
//! * a character the page never shows in that font has no glyph in the subset
//!   (the producer kept only the glyphs it used), so it is refused;
//! * a matched range that contains a code the font maps to no text is refused
//!   (writing the replacement would silently drop that glyph);
//! * a code mapped to no text that sits outside the changed part is kept.

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

fn dict(body: &str) -> Vec<u8> {
    body.as_bytes().to_vec()
}

/// One page showing the codes A, 0x01 and B with a subset font `/ABCDEF+Subset`
/// whose code 0x01 is the glyph `/g1` (it maps to no text), and a second line
/// showing D so that D is a code the page shows. Codes E and F are in the
/// font's `/Widths` but never shown.
fn page() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (A\x01B) Tj ET\nBT /F1 12 Tf 72 680 Td (D) Tj ET\n";
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(content.as_bytes());
    stream.extend_from_slice(b"\nendstream");
    build_pdf_from_objects(&[
        (1, 0, dict("<< /Type /Catalog /Pages 2 0 R >>")),
        (2, 0, dict("<< /Type /Pages /Kids [3 0 R] /Count 1 >>")),
        (
            3,
            0,
            dict(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                 /Resources << /Font << /F1 5 0 R >> >> >>",
            ),
        ),
        (4, 0, stream),
        (
            5,
            0,
            dict(
                "<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+Subset /FirstChar 65 \
                 /LastChar 70 /Widths [600 600 600 600 600 600] \
                 /Encoding << /Type /Encoding /Differences [1 /g1 65 /A /B /C /D /E /F] >> >>",
            ),
        ),
    ])
}

/// The same page with an embedded but untagged font: the font program is the
/// only thing that says which glyphs exist, and it is not read, so a code the
/// page never shows cannot be relied on any more than in a tagged subset.
fn page_with_untagged_embedded_font() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (D) Tj ET\n";
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(content.as_bytes());
    stream.extend_from_slice(b"\nendstream");
    let program = b"not-a-real-font-program";
    let mut font_file = format!("<< /Length {} >>\nstream\n", program.len()).into_bytes();
    font_file.extend_from_slice(program);
    font_file.extend_from_slice(b"\nendstream");
    build_pdf_from_objects(&[
        (1, 0, dict("<< /Type /Catalog /Pages 2 0 R >>")),
        (2, 0, dict("<< /Type /Pages /Kids [3 0 R] /Count 1 >>")),
        (
            3,
            0,
            dict(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                 /Resources << /Font << /F1 5 0 R >> >> >>",
            ),
        ),
        (4, 0, stream),
        (
            5,
            0,
            dict(
                "<< /Type /Font /Subtype /Type1 /BaseFont /Plain /FirstChar 65 /LastChar 70 \
                 /Widths [600 600 600 600 600 600] /FontDescriptor 6 0 R \
                 /Encoding << /Type /Encoding /Differences [65 /A /B /C /D /E /F] >> >>",
            ),
        ),
        (
            6,
            0,
            dict("<< /Type /FontDescriptor /FontName /Plain /Flags 32 /FontFile 7 0 R >>"),
        ),
        (7, 0, font_file),
    ])
}

fn text_after(editor: DocumentEditor) -> Vec<u8> {
    let mut editor = editor;
    editor.save_to_bytes().unwrap()
}

#[test]
fn test_a_range_that_covers_a_code_with_no_text_is_refused_and_changes_nothing() {
    // Codes A, 0x01 (no text), B: the text "AB" runs across the unmapped code.
    // Both characters of the replacement are shown on the page, so only the
    // unmapped code can be the reason for the refusal.
    let mut editor = DocumentEditor::from_bytes(page()).unwrap();
    let before = text_after(DocumentEditor::from_bytes(page()).unwrap());
    let err = editor.replace_page_text(0, "AB", "BA").unwrap_err();
    assert!(err.to_string().contains("maps to no text"), "{err}");
    let after = text_after(editor);
    let doc_before = PdfDocument::from_bytes(before).unwrap();
    let doc_after = PdfDocument::from_bytes(after).unwrap();
    assert_eq!(
        doc_before.get_page_content_data(0).unwrap(),
        doc_after.get_page_content_data(0).unwrap(),
        "a refused edit leaves the content stream as it was"
    );
}

#[test]
fn test_a_character_the_page_never_shows_in_a_subset_font_is_refused() {
    // E is in the font's /Widths but the page never shows it, and a subset
    // keeps the widths of the glyphs it dropped: no glyph can be relied on.
    let mut editor = DocumentEditor::from_bytes(page()).unwrap();
    let err = editor.replace_page_text(0, "D", "E").unwrap_err();
    assert!(matches!(err, pdf_oxide::Error::Encode(_)), "{err:?}");
}

#[test]
fn test_a_character_the_page_shows_in_that_font_is_accepted() {
    let mut editor = DocumentEditor::from_bytes(page()).unwrap();
    assert_eq!(editor.replace_page_text(0, "D", "B").unwrap(), 1);
    let out = text_after(editor);
    let doc = PdfDocument::from_bytes(out).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains('B'), "{text:?}");
}

#[test]
fn test_a_code_with_no_text_outside_the_changed_part_is_kept() {
    // "B" is changed to "D"; the unmapped code before it is not part of the
    // match and must still be shown.
    let mut editor = DocumentEditor::from_bytes(page()).unwrap();
    assert_eq!(editor.replace_page_text(0, "B", "D").unwrap(), 1);
    let out = text_after(editor);
    let doc = PdfDocument::from_bytes(out).unwrap();
    let content = doc.get_page_content_data(0).unwrap();
    let ops = pdf_oxide::content::parse_content_stream(&content).unwrap();
    let first_string = ops.iter().find_map(|op| match op {
        pdf_oxide::content::Operator::Tj { text } => Some(text.clone()),
        _ => None,
    });
    assert_eq!(first_string.as_deref(), Some(&b"A\x01D"[..]));
}

/// Where a character is drawn, by the left edge of its box.
fn left_of(doc: &PdfDocument, ch: char) -> f32 {
    let chars = doc.extract_chars(0).unwrap();
    chars
        .iter()
        .find(|c| c.char == ch)
        .unwrap_or_else(|| panic!("{ch} not drawn"))
        .bbox
        .x
}

/// The text after an edit in the same show operator moves by the difference of
/// the advances (ISO 32000-1 9.4.4: each glyph is placed by the advances before
/// it); the call does not insert a displacement to hold it in place, and does
/// not re-flow other lines. Every glyph is 600/1000 em at 12 pt = 7.2 pt wide.
#[test]
fn test_text_after_an_edit_moves_by_the_difference_of_the_advances() {
    let before = PdfDocument::from_bytes(page()).unwrap();
    // "A", an unmapped code, "B": B follows two advances (A and the code).
    let b_before = left_of(&before, 'B');

    let mut editor = DocumentEditor::from_bytes(page()).unwrap();
    // One glyph becomes three: two more advances before B.
    assert_eq!(editor.replace_page_text(0, "A", "DDD").unwrap(), 1);
    let after = PdfDocument::from_bytes(text_after(editor)).unwrap();
    let b_after = left_of(&after, 'B');
    assert!((b_after - b_before - 2.0 * 7.2).abs() < 0.1, "B moved {}", b_after - b_before);

    // The other line is not re-flowed: D on the second line stays at x = 72.
    let d_second_line = after
        .extract_chars(0)
        .unwrap()
        .into_iter()
        .filter(|c| c.char == 'D' && c.bbox.y < 690.0)
        .map(|c| c.bbox.x)
        .next()
        .expect("the second line is drawn");
    assert!((d_second_line - 72.0).abs() < 0.5, "second line moved to {d_second_line}");
}

#[test]
fn test_a_character_the_page_never_shows_in_an_untagged_embedded_font_is_refused() {
    let mut editor = DocumentEditor::from_bytes(page_with_untagged_embedded_font()).unwrap();
    let err = editor.replace_page_text(0, "D", "E").unwrap_err();
    assert!(matches!(err, pdf_oxide::Error::Encode(_)), "{err:?}");
}
