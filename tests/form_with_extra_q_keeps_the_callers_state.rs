//! An unbalanced `Q` inside a form XObject cannot reach the states its caller
//! saved.
//!
//! ISO 32000-1:2008 §8.10.1: painting a form saves the graphics state, runs
//! the form's content, and restores the state; §8.4.2: `q` and `Q` pair
//! within one content stream. The text extractor shared its state stack with
//! the forms it entered, so a form with one `Q` too many popped a state the
//! page had saved, and the page's own `Q` after `Do` restored the wrong one:
//! text after it was placed by a stale matrix.

use pdf_oxide::PdfDocument;

fn page(form_content: &str) -> Vec<u8> {
    let content = "q 1 0 0 1 0 300 cm q /Fm1 Do Q BT /F1 12 Tf 72 100 Td (After form) Tj ET Q \
                   BT /F1 12 Tf 72 100 Td (Page level) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> /XObject << /Fm1 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] \
             /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n{form_content}\nendstream",
            form_content.len()
        ),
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

/// The y of the first character of each of the two page lines.
fn line_ys(form_content: &str) -> (f32, f32) {
    let doc = PdfDocument::from_bytes(page(form_content)).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let y = |t: &str| {
        spans
            .iter()
            .find(|s| s.text.contains(t))
            .unwrap_or_else(|| panic!("{t:?} not found in {spans:?}"))
            .bbox
            .y
    };
    (y("After form"), y("Page level"))
}

#[test]
fn test_extra_q_in_a_form_does_not_pop_the_callers_state() {
    // The page translates by 300 before the form; "After form" sits at
    // 100 + 300, "Page level" (after the page's own Q) at 100.
    let (after, page_level) = line_ys("Q Q BT /F1 12 Tf 72 50 Td (Inside) Tj ET");
    assert!(
        (after - page_level - 300.0).abs() < 1.0,
        "the form's extra Q reached the page's states: after {after}, page {page_level}"
    );
}

#[test]
fn test_balanced_form_leaves_the_callers_state() {
    // The control.
    let (after, page_level) = line_ys("q BT /F1 12 Tf 72 50 Td (Inside) Tj ET Q");
    assert!((after - page_level - 300.0).abs() < 1.0, "after {after}, page {page_level}");
}
