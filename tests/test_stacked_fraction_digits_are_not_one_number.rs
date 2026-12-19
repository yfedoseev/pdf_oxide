//! An inline stacked fraction's digits are not read as one number.
//!
//! A numerator set directly above its denominator, both small digits at one
//! x, reached the line assembler one after the other in structure order. The
//! second run starts where the first does, a large overlap that no arm
//! separated, so `¹⁄₄` drawn denominator first read `41`. A word's glyphs
//! advance along the line; two runs stacked at one x are two tokens.

use pdf_oxide::PdfDocument;

/// `start` at 10.91 pt, then a fraction's denominator `4` and its
/// numerator `1` at 7.97 pt at one x, the denominator first.
const FRACTION: &str = "BT /F1 10.91 Tf 72 537.26 Td (start) Tj ET \
     BT /F1 7.97 Tf 100.07 533.50 Td (4) Tj ET \
     BT /F1 7.97 Tf 100.08 541.56 Td (1) Tj ET \
     BT /F1 10.91 Tf 108 537.26 Td (more) Tj ET";

/// An acute (`´`) drawn over the `e` of `cafe` (18.5 pt at 10.91 pt
/// Times-Roman; the `e` advances 4.84 pt).
const ACCENT: &str = "BT /F1 10.91 Tf 72 537.26 Td (cafe) Tj ET \
     BT /F1 10.91 Tf 86.5 537.26 Td (\\264) Tj ET \
     BT /F1 10.91 Tf 95 537.26 Td (open) Tj ET";

/// A chart label `Sep 10` turned 60°, one text object placing each glyph
/// with its own matrix, each glyph's box overlapping the next as they climb
/// (Times-Roman at 7.97 pt).
const ROTATED: &str = "BT /F1 7.97 Tf \
     0.5 0.866 -0.866 0.5 300.00 400.00 Tm (S) Tj \
     0.5 0.866 -0.866 0.5 302.22 403.84 Tm (e) Tj \
     0.5 0.866 -0.866 0.5 303.99 406.90 Tm (p) Tj \
     0.5 0.866 -0.866 0.5 305.98 410.35 Tm ( 1) Tj \
     0.5 0.866 -0.866 0.5 308.97 415.53 Tm (0) Tj ET";

/// A tagged page: one paragraph whose one marked-content sequence draws
/// `body`.
fn page(body: &str) -> Vec<u8> {
    build(body, true)
}

/// The same page untagged: `body` drawn with no structure tree.
fn untagged_page(body: &str) -> Vec<u8> {
    build(body, false)
}

fn build(body: &str, tagged: bool) -> Vec<u8> {
    let content = if tagged {
        format!("/P << /MCID 0 >> BDC {body} EMC")
    } else {
        body.to_string()
    };
    let catalog = if tagged {
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R /MarkInfo << /Marked true >> >>"
    } else {
        "<< /Type /Catalog /Pages 2 0 R >>"
    };
    let objects = [
        catalog.to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /StructTreeRoot /K 7 0 R /ParentTree 9 0 R /ParentTreeNextKey 1 >>".to_string(),
        "<< /Type /StructElem /S /Document /P 6 0 R /K [8 0 R] >>".to_string(),
        "<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 0 >>".to_string(),
        "<< /Nums [0 [8 0 R]] >>".to_string(),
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
fn test_a_stacked_fractions_digits_are_two_tokens() {
    let text = PdfDocument::from_bytes(page(FRACTION))
        .unwrap()
        .extract_text(0)
        .unwrap();
    // Either digit may come out as a script form (`₄`, `¹`); neither may
    // share a token with the other.
    let one = |c: char| matches!(c, '1' | '¹' | '₁');
    let four = |c: char| matches!(c, '4' | '⁴' | '₄');
    let tokens: Vec<&str> = text.split_whitespace().collect();
    assert!(
        !tokens
            .iter()
            .any(|t| t.chars().any(one) && t.chars().any(four)),
        "{text}"
    );
    assert!(text.chars().any(one) && text.chars().any(four), "{text}");
}

/// **The guard.** An accent drawn over its letter still composes with it.
#[test]
fn test_an_accent_over_its_letter_still_composes() {
    let text = PdfDocument::from_bytes(page(ACCENT))
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("café") || text.contains("cafe\u{301}"), "{text}");
}

/// **The guard.** A rotated label's glyphs, each box overlapping the next
/// as they climb, are not a stacked fraction: no space comes between them.
#[test]
fn test_a_rotated_labels_glyphs_take_no_fraction_space() {
    let text = PdfDocument::from_bytes(untagged_page(ROTATED))
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("10"), "{text}");
    assert!(text.contains("Se"), "{text}");
}
