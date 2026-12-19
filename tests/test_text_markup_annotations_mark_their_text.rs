//! Text markup annotations mark the text they cover.
//!
//! ISO 32000-1 §12.5.6.10, Table 179: Highlight, Underline, Squiggly and
//! StrikeOut mark the text under their /QuadPoints. Nothing tied them to the
//! text, so markdown and HTML showed none of them. HTML now writes `u`, `s`
//! and `mark`, and markdown `~~` for a strikeout.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// `hello world` at 12 pt Helvetica from x = 72, with a `subtype` markup
/// annotation whose quad covers `hello` (26.68 pt) and not `world`.
fn pdf(subtype: &str) -> Vec<u8> {
    pdf_with(
        "BT /F1 12 Tf 72 700 Td (hello world) Tj ET",
        subtype,
        "[71 711 99 711 71 697 99 697]",
    )
}

/// A page with `content` in 12 pt Helvetica and one `subtype` markup
/// annotation over `quads`.
fn pdf_with(content: &str, subtype: &str, quads: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        format!(
            "<< /Type /Annot /Subtype /{subtype} /Rect [0 0 300 800] \
             /QuadPoints {quads} /C [1 1 0] >>"
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn html(subtype: &str) -> String {
    PdfDocument::from_bytes(pdf(subtype))
        .unwrap()
        .to_html(0, &ConversionOptions::default())
        .unwrap()
}

#[test]
fn test_underline_and_squiggly_underline_their_word() {
    for subtype in ["Underline", "Squiggly"] {
        let h = html(subtype);
        assert!(h.contains("<u>hello</u> world"), "{subtype}: {h}");
    }
}

#[test]
fn test_strikeout_strikes_its_word_in_html_and_markdown() {
    assert!(html("StrikeOut").contains("<s>hello</s> world"));
    let md = PdfDocument::from_bytes(pdf("StrikeOut"))
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap();
    assert!(md.contains("~~hello~~ world"), "{md}");
}

#[test]
fn test_highlight_marks_its_word() {
    assert!(html("Highlight").contains("<mark>hello</mark> world"));
}

/// **The control.** Another annotation type marks nothing.
#[test]
fn test_a_square_marks_nothing() {
    let h = html("Square");
    assert!(h.contains("hello world") && !h.contains("<u>") && !h.contains("<mark>"), "{h}");
}

/// `we com-` / `pile it` on two lines, the whole of both under one
/// annotation: one quad per line.
fn wrapped(subtype: &str) -> PdfDocument {
    PdfDocument::from_bytes(pdf_with(
        "BT /F1 12 Tf 72 700 Td (we com-) Tj 0 -14 Td (pile it) Tj ET",
        subtype,
        "[71 711 130 711 71 697 130 697 71 697 130 697 71 683 130 683]",
    ))
    .unwrap()
}

/// A passage marked across a line wrap is one marked run, and the
/// hyphenated word still joins: each run marked on its own wrote
/// `~~we com-~~ ~~pile it~~` and `<mark>com-</mark><mark>pile`.
#[test]
fn test_a_marked_passage_across_a_wrap_is_one_run_and_the_word_joins() {
    let md = wrapped("StrikeOut")
        .to_markdown(0, &ConversionOptions::default())
        .unwrap();
    assert!(md.contains("~~we compile it~~"), "{md}");
    let h = wrapped("Highlight")
        .to_html(0, &ConversionOptions::default())
        .unwrap();
    assert!(h.contains("<mark>we compile it</mark>"), "{h}");
}
