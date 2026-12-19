//! Editing a page's text in an embedded simple font may use a code the page
//! never shows when the font's embedded program has a glyph for it (ISO
//! 32000-1:2008 §9.6.6, §9.6.6.4: in a TrueType font the code selects its glyph
//! through the encoding's glyph name and the program's `cmap`), and refuses a
//! code whose glyph the program does not have, though the encoding maps it to a
//! character. The page alone cannot say which glyphs a subset kept; the
//! program can.

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// A TrueType program with the Latin letters (and no CJK ideographs).
const PROGRAM: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

/// One page showing "ABD" in `/ABCDEF+Sans`, a subset-tagged TrueType font with
/// `PROGRAM` embedded, WinAnsi-based, whose `/Differences` put the glyph name
/// `uni4E2D` (an ideograph the program lacks) at code 70. Every code from 65
/// to 70 has a width, so the widths alone do not tell which glyphs exist.
fn page() -> Vec<u8> {
    page_showing(b"BT /F1 12 Tf 72 700 Td (ABD) Tj ET")
}

/// [`page`] with the content `content`.
fn page_showing(content: &[u8]) -> Vec<u8> {
    let content = content.to_vec();
    let mut program =
        format!("<< /Length {} /Length1 {} >>\nstream\n", PROGRAM.len(), PROGRAM.len())
            .into_bytes();
    program.extend_from_slice(PROGRAM);
    program.extend_from_slice(b"\nendstream");
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (
            4,
            0,
            [
                format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
                content,
                b"\nendstream".to_vec(),
            ]
            .concat(),
        ),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /TrueType /BaseFont /ABCDEF+Sans /FirstChar 65 \
              /LastChar 70 /Widths [684 686 698 770 632 1000] /FontDescriptor 6 0 R \
              /Encoding << /Type /Encoding /BaseEncoding /WinAnsiEncoding \
              /Differences [70 /uni4E2D] >> >>"
                .to_vec(),
        ),
        (
            6,
            0,
            b"<< /Type /FontDescriptor /FontName /ABCDEF+Sans /Flags 32 \
              /FontBBox [-1021 -463 1793 1232] /ItalicAngle 0 /Ascent 928 /Descent -236 \
              /CapHeight 729 /StemV 80 /FontFile2 7 0 R >>"
                .to_vec(),
        ),
        (7, 0, program),
    ])
}

fn text_after(mut editor: DocumentEditor) -> String {
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    doc.extract_text(0).unwrap()
}

/// 'E' (code 69) is never shown, but the program has its glyph: it is used.
#[test]
fn test_a_character_the_embedded_program_draws_is_accepted_though_the_page_never_shows_it() {
    let mut editor = DocumentEditor::from_bytes(page()).unwrap();
    assert_eq!(editor.replace_page_text(0, "D", "E").unwrap(), 1);
    assert!(text_after(editor).contains("ABE"), "the edit is written");
}

/// Code 70 maps to the ideograph U+4E2D, but the program has no glyph for it:
/// the edit is refused rather than draw nothing (or .notdef) where it stood.
#[test]
fn test_a_character_the_embedded_program_lacks_is_refused_though_the_encoding_maps_it() {
    let mut editor = DocumentEditor::from_bytes(page()).unwrap();
    let err = editor.replace_page_text(0, "D", "\u{4E2D}").unwrap_err();
    assert!(matches!(err, pdf_oxide::Error::Encode(_)), "{err:?}");
}

/// The page shows code 70 itself, a blank where the program has no glyph:
/// that the page shows the code does not make it a glyph to write, and the
/// edit is still refused.
#[test]
fn test_a_character_the_page_shows_without_a_glyph_is_refused_all_the_same() {
    let mut editor =
        DocumentEditor::from_bytes(page_showing(b"BT /F1 12 Tf 72 700 Td (ABDF) Tj ET")).unwrap();
    let err = editor.replace_page_text(0, "D", "\u{4E2D}").unwrap_err();
    assert!(matches!(err, pdf_oxide::Error::Encode(_)), "{err:?}");
}
