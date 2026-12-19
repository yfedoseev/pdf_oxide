//! A wrapped part title over a small-print body stays one block in Markdown.
//!
//! The page has the shape of a regulations volume's page: an 8 pt body,
//! one 12 pt bold subchapter line, and a part title set in 10 pt bold that
//! wraps over several lines. The 12 pt line alone is half again the body's
//! size, which makes the body the heading base; that line is the page's
//! heading. The 10 pt title lines are not headings of their own — taken one by
//! one, the lines that did not end in a hyphen became `###` fragments between
//! bold paragraphs (`### ERN OFFICES OF THE AGENCY,`).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let body = "The rules in this part set out how the shared rooms and the tools \
                may be used by the staff who";
    let mut content = String::from("BT /F2 12 Tf 228 714 Td (SECTION A\\227GENERAL) Tj ET\n");
    content.push_str(
        "BT /F2 10 Tf 10 TL 132 684 Td (PART 1\\227RULES FOR SHARED EQUIP-) Tj \
         10 -10 Td (MENT IN THE NORTHERN AND SOUTH-) Tj T* (ERN OFFICES OF THE AGENCY,) Tj \
         T* (WITH TERMS FOR LOANS OF STOR-) Tj T* (AGE SPACE AND TOOLS) Tj ET\n",
    );
    content.push_str("BT /F2 8 Tf 180 620 Td (Subpart A\\227Scope) Tj ET\n");
    content.push_str("BT /F1 8 Tf 9.6 TL 72 600 Td ");
    for _ in 0..25 {
        content.push_str(&format!("({body}) Tj T* "));
    }
    content.push_str("ET\nBT /F1 10 Tf 303 74 Td (5) Tj ET\n");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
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
fn test_a_wrapped_small_print_part_title_is_one_block() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    for fragment in ["ERN OFFICES", "AGE SPACE"] {
        assert!(
            !md.lines()
                .any(|l| l.starts_with('#') && l.contains(fragment)),
            "a wrapped line of the part title is not a heading of its own: {md}"
        );
    }
    let title_line = md
        .lines()
        .find(|l| l.contains("PART 1"))
        .unwrap_or_default();
    assert!(
        title_line.contains("ERN OFFICES"),
        "the part title's lines stay one block: {md}"
    );
}

#[test]
fn test_the_lone_large_line_over_small_print_is_still_a_heading() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("SECTION A")),
        "{md}"
    );
}
