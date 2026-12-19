//! A label drawn over the end of another on the same baseline is a separate
//! word on every surface.
//!
//! A chart places its labels where its points are; two neighbouring labels
//! can collide, the second starting inside the first. The second run starts
//! well left of where the first one ends — further back than the first run's
//! last glyph — so it cannot be the next letters of the same word (§9.4.4:
//! the first run's glyph widths put its end exactly). Joined without a space
//! the two read as one word (`EngineBeta`).
//!
//! The page: `Alpha Engine` at x = 160 and `Beta Studio` at x = 210 on the
//! same baseline, 9 pt Helvetica, so the second starts inside `Engine`.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    page_with(
        "BT /F1 9 Tf 1 0 0 1 160 551 Tm (Alpha Engine) Tj ET\n\
         BT /F1 9 Tf 1 0 0 1 200 551 Tm (Beta Studio) Tj ET",
    )
}

fn page_with(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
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
fn test_a_label_drawn_over_another_is_a_separate_word() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
        ("text", doc.extract_text(0).unwrap()),
    ] {
        assert!(!out.contains("EngineBeta"), "{surface}: the labels are two words: {out}");
        assert!(out.contains("Beta Studio"), "{surface}: {out}");
    }
}
