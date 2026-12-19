//! Two runs that overlap on a line, the second reaching past the first, are
//! two words when they are drawn in two named fonts and overlap by more than a
//! kern; a kern across two subsets of one face stays inside its word, and a
//! script in a font that names itself nowhere stays attached.
//!
//! A diagram draws two labels of one face, each in a subset of its own, the
//! second starting well inside the first: two labels, read apart. A heading
//! set in a face split into two subsets (more glyphs than one subset holds)
//! kerns a capital against the first letter of the second subset: one word.
//! A formula draws a variable and, overlapping it, its subscript in another
//! nameless font: one token. Judged by layout alone.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::PdfDocument;

/// Two Helvetica subsets: `Flash` at 8.51 pt, and `flash` at 9.01 pt starting
/// inside it, 1.3 pt lower, as two stacked labels of a diagram are drawn.
fn labels() -> Vec<u8> {
    let content = "BT /F1 8.51 Tf 253.61 677.28 Td (Flash) Tj ET \
                   BT /F2 9.01 Tf 256.16 675.95 Td (flash) Tj ET";
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /AAAAAC+Helvetica >>".to_vec()),
        (6, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /AAAAAB+Helvetica >>".to_vec()),
    ])
}

/// Two Type 3 fonts that name themselves nowhere: `t` at 5.72 pt, then `0,`
/// at 4.01 pt starting inside it on its baseline, as a variable and its
/// subscript.
fn subscript() -> Vec<u8> {
    let cmap = "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
                1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
                3 beginbfchar\n<01> <0074>\n<02> <0030>\n<03> <002C>\nendbfchar\nendcmap\nend\nend";
    let glyph = "500 0 0 0 500 500 d1\n0 0 400 500 re f";
    let font = |bbox: &str, widths: &str| {
        format!(
            "<< /Type /Font /Subtype /Type3 /FontBBox [{bbox}] \
             /FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << /g1 7 0 R /g2 7 0 R /g3 7 0 R >> \
             /Encoding << /Type /Encoding /Differences [1 /g1 /g2 /g3] >> \
             /FirstChar 1 /LastChar 3 /Widths [{widths}] /ToUnicode 6 0 R >>"
        )
        .into_bytes()
    };
    let content = "BT /F0 5.72 Tf 66.04 388.27 Td <01> Tj ET \
                   BT /F1 4.01 Tf 66.98 388.27 Td <0203> Tj ET";
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F0 10 0 R /F1 11 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (6, 0, stream_body("", cmap.as_bytes())),
        (7, 0, stream_body("", glyph.as_bytes())),
        (10, 0, font("0 0 500 500", "390 476 476")),
        (11, 0, font("0 0 600 600", "390 476 476")),
    ])
}

/// `T` in one Helvetica subset and `éte` in another at 24 pt, the second
/// starting 1.92 pt (0.08 em) back over the `T`: the kern of the pair.
fn kerned() -> Vec<u8> {
    // `T` is 0.611 em wide: 14.66 pt at 24 pt, so it ends at 86.66.
    let content = "BT /F1 24 Tf 72 700 Td (T) Tj ET BT /F2 24 Tf 84.74 700 Td (\\351te) Tj ET";
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /AAAAAA+Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (
            6,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /BBBBBB+Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ])
}

#[test]
fn test_a_kern_across_two_subsets_of_one_face_stays_inside_its_word() {
    let text = PdfDocument::from_bytes(kerned())
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("Téte"), "a kern was read as a word space: {text:?}");
}

#[test]
fn test_two_labels_of_one_face_in_two_subsets_overlapping_read_apart() {
    let text = PdfDocument::from_bytes(labels())
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("Flash flash"), "the labels ran together: {text:?}");
}

#[test]
fn test_a_much_smaller_run_overlapping_in_another_font_stays_attached() {
    let text = PdfDocument::from_bytes(subscript())
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("t0,"), "the subscript was parted from its variable: {text:?}");
}
