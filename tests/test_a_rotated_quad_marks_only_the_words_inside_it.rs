//! A `/QuadPoints` quadrilateral that is not its own bounding box marks and
//! links the words inside the quadrilateral, not every word its box reaches
//! (ISO 32000-1 Table 173 and Table 179).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// `alpha beta` in 12 pt Helvetica from x = 100 (alpha spans about 100..127,
/// beta about 133..153), with one annotation over `quads`.
fn pdf(annot: &str) -> Vec<u8> {
    let content = "BT /F1 12 Tf 100 700 Td (alpha beta) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        annot.to_string(),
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

fn html(annot: &str) -> String {
    PdfDocument::from_bytes(pdf(annot))
        .unwrap()
        .to_html(0, &ConversionOptions::default())
        .unwrap()
}

/// A slanted quadrilateral over `alpha`. Its bounding box (98..140 by
/// 690..757) holds the centre of the `b` of `beta` (about x 136), but its
/// right edge, from (131, 690) to (140, 757), is at about x 133 at the height
/// of the glyphs (y about 705), so no glyph of `beta` is inside it.
const SLANTED: &str = "[98 757 140 757 98 690 131 690]";

#[test]
fn test_a_slanted_highlight_marks_only_the_word_inside_it() {
    let h = html(&format!(
        "<< /Type /Annot /Subtype /Highlight /Rect [95 685 145 760] /QuadPoints {SLANTED} \
         /C [1 1 0] >>"
    ));
    assert!(h.contains("<mark>alpha</mark> beta"), "{h}");
}

#[test]
fn test_a_slanted_link_anchors_only_the_word_inside_it() {
    let h = html(&format!(
        "<< /Type /Annot /Subtype /Link /Rect [95 685 145 760] /QuadPoints {SLANTED} \
         /A << /S /URI /URI (https://example.com/a) >> /Border [0 0 0] >>"
    ));
    assert!(h.contains(">alpha</a> beta"), "{h}");
}

/// A link whose array has a vertex far outside `/Rect` is the region of
/// `/Rect` (Table 173), here `alpha` alone.
#[test]
fn test_a_link_quad_outside_its_rect_uses_the_rect() {
    let h = html(
        "<< /Type /Annot /Subtype /Link /Rect [95 696 129 718] \
         /QuadPoints [95 718 300 718 95 696 300 696] \
         /A << /S /URI /URI (https://example.com/a) >> /Border [0 0 0] >>",
    );
    assert!(h.contains(">alpha</a> beta"), "{h}");
}

/// The control: an axis-aligned quadrilateral is its box, as before.
#[test]
fn test_an_axis_aligned_highlight_is_unchanged() {
    let h = html(
        "<< /Type /Annot /Subtype /Highlight /Rect [95 696 129 718] \
         /QuadPoints [95 718 129 718 95 696 129 696] /C [1 1 0] >>",
    );
    assert!(h.contains("<mark>alpha</mark> beta"), "{h}");
}

/// Two lines, `alpha beta` and `gamma delta`, one link on the first word of
/// each. The quadrilaterals lean opposite ways, so each one's bounding box
/// reaches the other line while its outline does not: each run must take its
/// own link, not the one whose box overlaps it most.
fn two_lines() -> Vec<u8> {
    let content = "BT /F1 12 Tf 100 700 Td (alpha beta) Tj 0 -20 Td (gamma delta) Tj ET";
    let a = "<< /Type /Annot /Subtype /Link /Rect [-5 665 215 760] \
             /QuadPoints [182 757 212 757 44.7 670 74.7 670] \
             /A << /S /URI /URI (https://example.com/a) >> /Border [0 0 0] >>";
    let b = "<< /Type /Annot /Subtype /Link /Rect [-5 665 215 760] \
             /QuadPoints [-2 720 32 720 148 670 182 670] \
             /A << /S /URI /URI (https://example.com/b) >> /Border [0 0 0] >>";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R 7 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        a.to_string(),
        b.to_string(),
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

#[test]
fn test_two_slanted_links_whose_boxes_overlap_each_anchor_their_own_line() {
    let h = PdfDocument::from_bytes(two_lines())
        .unwrap()
        .to_html(0, &ConversionOptions::default())
        .unwrap();
    // Each link wraps its own word, whatever attributes follow the address.
    let wraps = |url: &str, word: &str| {
        h.split("<a href=\"").any(|part| {
            part.starts_with(url)
                && part
                    .split("</a>")
                    .next()
                    .is_some_and(|t| t.ends_with(&format!(">{word}")))
        })
    };
    assert!(wraps("https://example.com/a\"", "alpha"), "{h}");
    assert!(wraps("https://example.com/b\"", "gamma"), "{h}");
}
