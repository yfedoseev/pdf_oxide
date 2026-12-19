//! A link over words that wrap from one line to the next gives one
//! `/QuadPoints` quadrilateral per line. HTML writes it as one anchor whose
//! text is the linked words of both lines, with the words either side of
//! it keeping their spaces.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const SIZE: f32 = 12.0;
const X0: f32 = 72.0;
const Y1: f32 = 700.0;
const Y2: f32 = 685.0;
const LINE1: &str = "Read the timetable at the Valley";
const LINE2: &str = "Railway office for more details";

/// Helvetica advances (thousandths of an em) for the letters used here.
fn advance(s: &str) -> f32 {
    s.chars()
        .map(|c| match c {
            'i' | 'l' => 222.0,
            ' ' | 't' | 'f' => 278.0,
            'r' => 333.0,
            'y' | 'k' | 's' | 'c' => 500.0,
            'm' => 833.0,
            'V' => 667.0,
            'R' => 722.0,
            _ => 556.0,
        })
        .sum::<f32>()
        * SIZE
        / 1000.0
}

fn page() -> Vec<u8> {
    let content = format!(
        "BT /F1 {SIZE} Tf 1 0 0 1 {X0} {Y1} Tm ({LINE1}) Tj 1 0 0 1 {X0} {Y2} Tm ({LINE2}) Tj ET"
    );
    let q1x0 = X0 + advance(&LINE1[..LINE1.find("Valley").unwrap()]);
    let q1x1 = q1x0 + advance("Valley");
    let q2x0 = X0;
    let q2x1 = X0 + advance("Railway");
    let (b1, t1, b2, t2) = (Y1 - 2.0, Y1 + 10.0, Y2 - 2.0, Y2 + 10.0);
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /Annots [6 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        format!(
            "<< /Type /Annot /Subtype /Link /Rect [{q2x0} {b2} {q1x1} {t1}] \
             /QuadPoints [{q1x0} {t1} {q1x1} {t1} {q1x1} {b1} {q1x0} {b1} \
             {q2x0} {t2} {q2x1} {t2} {q2x1} {b2} {q2x0} {b2}] \
             /A << /S /URI /URI (https://example.org/valley) >> /Border [0 0 0] >>"
        ),
    ];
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
    pdf
}

#[test]
fn test_a_wrapped_link_is_one_anchor_holding_the_words_of_both_lines() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert_eq!(html.matches("<a ").count(), 1, "one link, one anchor:\n{html}");
    let start = html.find("<a ").unwrap();
    let rest = &html[start..];
    let body = &rest[rest.find('>').unwrap() + 1..rest.find("</a>").unwrap()];
    let text = body.split_whitespace().collect::<Vec<_>>().join(" ");
    assert_eq!(text, "Valley Railway", "the anchor holds both lines' words:\n{html}");
    assert!(
        html.contains("the <a ") && html.contains("</a> office"),
        "the words either side keep their spaces:\n{html}"
    );
}
