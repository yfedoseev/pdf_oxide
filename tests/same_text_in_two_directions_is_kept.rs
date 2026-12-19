//! Two runs of the same text drawn from one point in different directions
//! are two runs, not one drawn twice.
//!
//! The duplicate filter that removes a run painted twice over itself (a
//! stroke pass and a fill pass, a fake bold) compared text and origin only.
//! A page that writes words outward from one centre in four directions has
//! every run starting at that centre, so a word repeated in another
//! direction was taken for a duplicate and dropped.

use pdf_oxide::PdfDocument;

/// Four runs from (100, 100), at 45°, 135°, 225° and 315°; the second and
/// fourth are the same word.
fn page() -> Vec<u8> {
    let r = std::f32::consts::FRAC_1_SQRT_2;
    let runs = [
        (r, -r, "Hello,"),
        (-r, -r, "world!"),
        (-r, r, "Goodbye,"),
        (r, r, "world!"),
    ];
    let mut content = String::from("BT /F1 12 Tf\n");
    for (a, b, text) in runs {
        content += &format!("{a} {b} {} {a} 100 100 Tm ({text}) Tj\n", -b);
    }
    content += "ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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
fn test_a_word_repeated_in_another_direction_is_kept() {
    let text = PdfDocument::from_bytes(page())
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert_eq!(text.matches("world!").count(), 2, "{text:?}");
    assert!(text.contains("Hello,") && text.contains("Goodbye,"), "{text:?}");
}

#[test]
fn test_spans_keep_both_runs() {
    let spans = PdfDocument::from_bytes(page())
        .unwrap()
        .extract_spans(0)
        .unwrap();
    let worlds = spans.iter().filter(|s| s.text.contains("world!")).count();
    assert_eq!(worlds, 2, "{:?}", spans.iter().map(|s| &s.text).collect::<Vec<_>>());
}
