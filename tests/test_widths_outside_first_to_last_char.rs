//! A code outside a font's `FirstChar`..`LastChar` advances by the width the
//! specification gives it.
//!
//! Table 122: such a code in a simple font takes the descriptor's
//! `/MissingWidth`. Table 112: in a Type 3 font its width "shall be 0". The
//! extractor read neither — it guessed 500 or 600 units from the fixed-pitch
//! flag — so the characters after such a code were placed too far along.

use pdf_oxide::PdfDocument;

fn doc(font: &str, extra: &[&str], text: &str) -> PdfDocument {
    let content = format!("BT /F1 12 Tf 72 700 Td ({text}) Tj ET");
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        font.to_string(),
    ];
    objects.extend(extra.iter().map(|s| s.to_string()));
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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
    PdfDocument::from_bytes(pdf).unwrap()
}

/// The x origin of each character of page 0.
fn xs(doc: &PdfDocument) -> Vec<(char, f32)> {
    doc.extract_chars(0)
        .unwrap()
        .into_iter()
        .map(|c| (c.char, c.bbox.x))
        .collect()
}

#[test]
fn test_a_code_past_last_char_advances_by_missing_width() {
    // Widths cover `A` only; `B` is past LastChar. MissingWidth 250 at 12 pt
    // is a 3 pt advance.
    let d = doc(
        "<< /Type /Font /Subtype /Type1 /BaseFont /SomeFont /FirstChar 65 /LastChar 65 \
         /Widths [600] /FontDescriptor 6 0 R /Encoding /WinAnsiEncoding >>",
        &[
            "<< /Type /FontDescriptor /FontName /SomeFont /Flags 32 /MissingWidth 250 \
           /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 \
           /StemV 80 >>",
        ],
        "ABA",
    );
    let x = xs(&d);
    let advance = x[2].1 - x[1].1;
    assert!(
        (advance - 3.0).abs() < 0.2,
        "B advanced {advance} pt, not MissingWidth's 3: {x:?}"
    );
}

#[test]
fn test_a_type3_code_past_last_char_advances_by_nothing() {
    let d = doc(
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] \
         /FontMatrix [0.001 0 0 0.001 0 0] /FirstChar 65 /LastChar 65 /Widths [600] \
         /Encoding << /Type /Encoding /Differences [65 /A 66 /B] >> \
         /CharProcs << /A 6 0 R /B 6 0 R >> >>",
        &["<< /Length 20 >>\nstream\n600 0 d0 0 0 m 1 1 l\nendstream"],
        "ABA",
    );
    let x = xs(&d);
    let advance = x[2].1 - x[1].1;
    assert!(advance.abs() < 0.2, "a Type 3 code past LastChar advanced {advance} pt: {x:?}");
}
