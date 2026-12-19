//! An unchecked check box reads in markdown and HTML as well as a checked one.
//!
//! ISO 32000-1 §12.7.4.2.3: a check box has two states, its on state and
//! `Off`; the off state is information as much as the on state. A checked box
//! read `[x]` and an unchecked one nothing, so the converters could not tell
//! an unchecked box from no field. Markdown now writes `[ ]` beside `[x]` and
//! HTML a disabled check box in each state; plain text, read beside
//! pdftotext, keeps only the checked mark.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A page with the labels `Alpha` and `Beta`, each with a check box to its
/// left: the first on (`/AS /Yes`), the second off.
fn pdf() -> Vec<u8> {
    let content = "BT /F1 12 Tf 130 705 Td (Alpha) Tj 0 -40 Td (Beta) Tj ET";
    let check_box = |state: &str, y: u32, name: &str| {
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Btn /T ({name}) /V /{state} /AS /{state} \
             /Rect [100 {y} 115 {}] /P 3 0 R >>",
            y + 15
        )
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R 7 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R 7 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        check_box("Yes", 702, "a"),
        check_box("Off", 662, "b"),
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

fn doc() -> PdfDocument {
    PdfDocument::from_bytes(pdf()).unwrap()
}

#[test]
fn test_markdown_marks_both_check_box_states() {
    let md = doc().to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("[x]"), "{md}");
    assert!(md.contains("[ ]"), "{md}");
    let line = |label: &str| md.lines().find(|l| l.contains(label)).unwrap_or_default();
    assert!(line("Alpha").contains("[x]"), "{md}");
    assert!(line("Beta").contains("[ ]"), "{md}");
}

#[test]
fn test_html_writes_a_check_box_in_each_state() {
    let html = doc().to_html(0, &ConversionOptions::default()).unwrap();
    assert_eq!(
        html.matches("<input type=\"checkbox\" disabled checked")
            .count(),
        1,
        "{html}"
    );
    assert_eq!(
        html.matches("<input type=\"checkbox\" disabled aria")
            .count(),
        1,
        "{html}"
    );
    assert!(!html.contains("[x]") && !html.contains("[ ]"), "{html}");
}

/// **The control.** Plain text keeps only the checked mark, as before.
#[test]
fn test_plain_text_keeps_only_the_checked_mark() {
    let text = doc().extract_text(0).unwrap();
    assert_eq!(text.matches("[x]").count(), 1, "{text}");
    assert!(!text.contains("[ ]"), "{text}");
}
