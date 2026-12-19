//! A tracked run drawn twice a point or two apart — a shadow, or bold faked
//! by overprinting — reads once, as it does untracked.
//!
//! ISO 32000-1:2008 §9.3.2: character spacing widens every glyph's advance,
//! so a tracked word's glyphs stand apart with empty space between them. The
//! second copy of the word, shifted by less than a glyph, sets a glyph of its
//! own near the edge of each of those gaps. A glyph of a copy of the run is
//! not a glyph drawn between the run's own: both copies are one word drawn
//! twice, and the duplicate is removed as an untracked copy is.

use pdf_oxide::PdfDocument;

fn pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    let xref = out.len();
    out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).bytes());
    for o in offsets {
        out.extend(format!("{o:010} 00000 n \n").bytes());
    }
    out.extend(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .bytes(),
    );
    out
}

fn read(content: &str) -> String {
    let doc = PdfDocument::from_bytes(pdf(content)).expect("open");
    doc.extract_text(0)
        .expect("text")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn test_a_tracked_word_overprinted_a_little_apart_reads_once() {
    for shift in [1.0f32, 1.5, 2.0] {
        for tc in [0.0f32, 3.0, 4.0] {
            let content = format!(
                "BT /F1 10 Tf {tc} Tc 1 0 0 1 72 700 Tm (LITTLE) Tj ET \
                 BT /F1 10 Tf {tc} Tc 1 0 0 1 {x} 700 Tm (LITTLE) Tj ET",
                x = 72.0 + shift
            );
            assert_eq!(read(&content), "LITTLE", "Tc {tc}, copy {shift} pt right");
        }
    }
}
