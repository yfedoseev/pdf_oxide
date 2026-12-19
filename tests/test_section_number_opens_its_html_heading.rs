//! A section number set as its own run opens the HTML heading of its title.
//!
//! A producer that sets `2.1` and `Variational form` as two runs left the
//! number failing the heading test alone (a bare number is not a heading)
//! while the title passed, so HTML wrote `<p><strong>2.1 </strong></p>`
//! followed by `<h4>Variational form</h4>`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A bold 14 pt `number` at x = 72 and its bold title starting at `title_x`,
/// over a few lines of 10 pt body text.
fn page(number: &str, title_x: f32) -> Vec<u8> {
    page_led_by("", number, 72.0, title_x)
}

/// [`page`], the heading line opened by `lead` at x = 72, in another bold
/// face, and the number at `number_x`.
fn page_led_by(lead: &str, number: &str, number_x: f32, title_x: f32) -> Vec<u8> {
    // Led, the number is set in a third bold face, or it would merge into a
    // run with the lead or the title.
    let number_font = if lead.is_empty() { "F2" } else { "F4" };
    let mut content = format!(
        "BT /F3 14 Tf 72 700 Td ({lead}) Tj ET\nBT /{number_font} 14 Tf {number_x} 700 Td ({number}) Tj ET\n\
         BT /F2 14 Tf {title_x} 700 Td (Introduction) Tj ET\n"
    );
    for (k, line) in [
        "The method is set out in the sections below and",
        "compared with the earlier approach on three data",
        "sets, each described where it is first used here.",
    ]
    .iter()
    .enumerate()
    {
        content.push_str(&format!("BT /F1 10 Tf 72 {} Td ({line}) Tj ET\n", 676 - 12 * k as i32));
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R /F4 8 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier-Bold >>".to_string(),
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

fn html(number: &str, title_x: f32) -> String {
    PdfDocument::from_bytes(page(number, title_x))
        .unwrap()
        .to_html(0, &ConversionOptions::default())
        .unwrap()
}

#[test]
fn test_a_section_number_opens_its_heading() {
    for number in ["1", "2.1", "3.4.2"] {
        let h = html(number, 72.0 + 14.0 * (number.len() as f32 * 0.6 + 0.6));
        assert!(h.contains(&format!(">{number} Introduction</h")), "{number}: {h}");
        assert!(!h.contains(&format!("<p><strong>{number}")), "{number}: {h}");
    }
}

/// **The control.** A number far from the title on its line (a page number
/// in a running head) is not the title's.
#[test]
fn test_a_distant_number_stays_apart() {
    let h = html("7", 300.0);
    assert!(h.contains(">Introduction</h"), "{h}");
    assert!(!h.contains("7 Introduction"), "{h}");
}

/// The number opens a heading of its own: a heading run before it on the line
/// is not continued by it.
#[test]
fn test_a_section_number_does_not_continue_the_heading_before_it() {
    let h = PdfDocument::from_bytes(page_led_by("Overview", "1", 300.0, 312.0))
        .unwrap()
        .to_html(0, &ConversionOptions::default())
        .unwrap();
    assert!(h.contains(">1 Introduction</h"), "{h}");
    assert!(!h.contains("Overview 1"), "{h}");
}
