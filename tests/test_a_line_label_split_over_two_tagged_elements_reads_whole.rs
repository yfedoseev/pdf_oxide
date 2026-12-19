//! A line label drawn as two touching glyphs that the structure tree files
//! under elements far apart is read whole, where it is drawn.
//!
//! A form numbers its lines `6b`, `6c`: the digit and the letter are
//! consecutive show operations in one text object, on one baseline, in one
//! font and size, the letter starting exactly where the digit's advance ends.
//! Each is its own marked-content sequence, and the structure tree lists the
//! letter with its line but the digit only after every other line of the
//! page. Read in the tree's order, the line lost its digit (`b Select one`)
//! and the digits came out together after the page's last line (`6 6`). Two
//! glyphs that touch on one baseline, drawn one after the other, are one
//! word (ISO 32000-1:2008 §9.4.4: the second is set where the first's
//! displacement ends); no reading order can put text between them.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Helvetica-Bold `6` at 9 pt advances 556/1000 em = 5.004 pt.
const DIGIT_ADVANCE: f32 = 5.004;

fn page() -> Vec<u8> {
    page_with(b"<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K [0] >>")
}

/// The page, with the first digit's element given as `digit`.
fn page_with(digit: &[u8]) -> Vec<u8> {
    let label = |mcid: u32, x: f32, y: f32, text: &str| {
        format!("/Content <</MCID {mcid}>> BDC /F2 9 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj EMC\n")
    };
    let words = |mcid: u32, x: f32, y: f32, text: &str| {
        format!("/Content <</MCID {mcid}>> BDC /F1 9 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj EMC\n")
    };
    let mut content = String::from("BT\n");
    content += &label(0, 45.4, 700.0, "6");
    content += &label(1, 45.4 + DIGIT_ADVANCE, 700.0, "b");
    content += &words(2, 64.8, 700.0, "Select one: the first of the options.");
    content += &label(3, 45.4, 676.0, "6");
    content += &label(4, 45.4 + DIGIT_ADVANCE, 676.0, "c");
    content += &words(5, 64.8, 676.0, "Account code of the payer");
    content += &words(6, 45.4, 652.0, "A closing line of the form under the numbered lines.");
    content += "ET\n";
    build_pdf_from_objects(&[
        (
            1,
            0,
            b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
                .to_vec(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 5 0 R /F2 11 0 R >> >> /Contents 4 0 R /StructParents 0 >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (6, 0, b"<< /Type /StructTreeRoot /K [7 0 R] /ParentTree 16 0 R >>".to_vec()),
        // The letters and the lines in order, the digits last of all.
        (
            7,
            0,
            b"<< /Type /StructElem /S /Div /P 6 0 R /Pg 3 0 R /K [8 0 R 9 0 R 10 0 R 12 0 R 13 0 R] >>"
                .to_vec(),
        ),
        (8, 0, b"<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K [1 2] >>".to_vec()),
        (9, 0, b"<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K [4 5] >>".to_vec()),
        (10, 0, b"<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K [6] >>".to_vec()),
        (
            11,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (12, 0, digit.to_vec()),
        (13, 0, b"<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K [3] >>".to_vec()),
        (
            16,
            0,
            b"<< /Nums [0 [12 0 R 8 0 R 8 0 R 13 0 R 9 0 R 9 0 R 10 0 R]] >>".to_vec(),
        ),
    ])
}

/// A tagged form's title: its number in a bold face, then its caption in
/// the regular face set on where the number's advance ends, each its own
/// element, the tree listing the number after the rest of the page. A
/// change of face at the joint keeps the number in its own place.
fn page_with_a_form_number_and_caption() -> Vec<u8> {
    // Helvetica-Bold `Form W-2` advances (611 + 611 + 389 + 889 + 278 + 944
    // + 333 + 556) / 1000 em = 4.611 em, 41.499 pt at 9 pt.
    let x = 45.4 + 41.499;
    let content = format!(
        "BT\n/Content <</MCID 0>> BDC /F2 9 Tf 1 0 0 1 45.4 700 Tm (Form W-2) Tj EMC\n\
         /Content <</MCID 1>> BDC /F1 9 Tf 1 0 0 1 {x} 700 Tm (Wage and Tax Statement) Tj EMC\n\
         /Content <</MCID 2>> BDC /F1 9 Tf 1 0 0 1 45.4 676 Tm (A line of the form under its title.) Tj EMC\nET\n"
    );
    build_pdf_from_objects(&[
        (
            1,
            0,
            b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
                .to_vec(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 5 0 R /F2 11 0 R >> >> /Contents 4 0 R /StructParents 0 >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (6, 0, b"<< /Type /StructTreeRoot /K [7 0 R] /ParentTree 16 0 R >>".to_vec()),
        // The caption and the line under it first, the number last of all.
        (7, 0, b"<< /Type /StructElem /S /Div /P 6 0 R /Pg 3 0 R /K [9 0 R 10 0 R 8 0 R] >>".to_vec()),
        (8, 0, b"<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K [0] >>".to_vec()),
        (9, 0, b"<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K [1] >>".to_vec()),
        (10, 0, b"<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K [2] >>".to_vec()),
        (
            11,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (16, 0, b"<< /Nums [0 [8 0 R 9 0 R 10 0 R]] >>".to_vec()),
    ])
}

/// The surface's words, with Markdown emphasis and HTML tags taken out:
/// the label may be set bold on either.
fn words(out: &str) -> String {
    let mut plain = String::new();
    let mut tag: Option<String> = None;
    for c in out.chars() {
        match (c, tag.as_mut()) {
            ('<', None) => tag = Some(String::new()),
            ('>', Some(name)) => {
                // An inline element's tags stand inside a word; any other
                // element's set its text apart.
                let name = name.trim_start_matches('/');
                let name = name.split_whitespace().next().unwrap_or("");
                if !["strong", "em", "b", "i", "span", "a"].contains(&name) {
                    plain.push(' ');
                }
                tag = None;
            },
            (_, Some(name)) => name.push(c),
            ('*', None) => {},
            (_, None) => plain.push(c),
        }
    }
    plain.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_a_digit_and_letter_touching_on_one_baseline_read_as_one_label_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = ConversionOptions::default();
    let mut missed = Vec::new();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let flat = words(&out);
        // The digits are read with their letters and nowhere else, and the
        // lines keep their order.
        let read_whole = flat.contains("6b Select one")
            && flat.contains("6c Account code")
            && flat.matches('6').count() == 2
            && flat.find("6c Account") < flat.find("A closing line");
        if !read_whole {
            missed.push(format!("{surface}: {flat:?}"));
        }
    }
    assert!(missed.is_empty(), "{missed:#?}");
}

/// The glyphs read as one run where they are drawn: on the label's line.
#[test]
fn test_a_label_split_over_two_tagged_elements_is_read_on_its_line() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let line = text
        .lines()
        .find(|l| l.contains("Select one"))
        .unwrap_or_else(|| panic!("{text:?}"));
    assert!(line.trim_start().starts_with("6b"), "{line:?} in {text:?}");
}

/// A digit whose element carries an `/ActualText` replacement stays in its
/// own element, which the replacement stands for (ISO 32000-1:2008
/// §14.9.4): the replacement is read once, and the letter's element keeps
/// its own text.
#[test]
fn test_a_touching_glyph_under_a_replacement_keeps_its_element() {
    let doc = PdfDocument::from_bytes(page_with(
        b"<< /Type /StructElem /S /Span /P 7 0 R /Pg 3 0 R /K [0] /ActualText (Six) >>",
    ))
    .unwrap();
    let text = doc.extract_text(0).unwrap();
    let flat = words(&text);
    assert_eq!(flat.matches("Six").count(), 1, "{flat:?}");
    assert!(flat.contains("b Select one") && !flat.contains("6b"), "{flat:?}");
    assert!(flat.contains("6c Account code"), "{flat:?}");
}

/// A form's number in a bold face and its caption in the regular face set on
/// where the number ends, each its own element, are not glued into one word
/// on any surface.
#[test]
fn test_a_form_number_and_its_caption_in_another_face_stay_apart() {
    let doc = PdfDocument::from_bytes(page_with_a_form_number_and_caption()).unwrap();
    let opts = ConversionOptions::default();
    let mut missed = Vec::new();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let flat = words(&out);
        if flat.contains("W-2Wage") || !flat.contains("Wage and Tax Statement") {
            missed.push(format!("{surface}: {flat:?}"));
        }
    }
    assert!(missed.is_empty(), "{missed:#?}");
}
