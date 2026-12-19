//! A form's amounts, filled into text fields in a column at the right of its
//! numbered rows, read on their rows in Markdown and HTML as in plain text.
//!
//! Each row is a sentence that ends in dot leaders and its line number; the
//! amount stands in a single-line, auto-sized field a little further right,
//! its `/Rect` taller than the text. Plain text places a single-line field's
//! value on the baseline of the label beside it; Markdown and HTML kept the
//! rectangle's placement, so the amounts read as a column of their own, or
//! on lines of their own apart from the rows they belong to. The text is
//! synthetic, in the shape of a tax return's income lines.

use pdf_oxide::PdfDocument;

/// Rows: label text, line number, amount.
const ROWS: [(&str, &str, &str); 3] = [
    (
        "qa Xxxxx, xxxxxxxx, xxxx, xxx. Xxxxxx Xxxx(x) X-2 . . . . . . . . .",
        "7",
        "52,000",
    ),
    (
        "qb Xxxxxxx xxxxxxxx. Xxxxxx Xxxxxxxx X xx xxxxxxxx . . . . . . . .",
        "8a",
        "1,250",
    ),
    (
        "qc Xxxxxxxx xxxxxxxxx. Xxxxxx Xxxxxxxx X xx xxxxxxxx . . . . . . .",
        "9a",
        "3,400",
    ),
];

fn form() -> Vec<u8> {
    let mut content = String::new();
    let mut fields = Vec::new();
    for (k, (label, number, amount)) in ROWS.iter().enumerate() {
        let y = 600.0 - 24.0 * k as f32;
        content += &format!("BT /F1 9 Tf 72 {y} Td ({label}) Tj ET\n");
        content += &format!("BT /F1 9 Tf 440 {y} Td ({number}) Tj ET\n");
        // A 17 pt tall field whose box sits lower than the text's line.
        let (y0, y1) = (y - 5.0, y + 12.0);
        fields.push(format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (f{k}) /F 4 \
             /Rect [460 {y0} 580 {y1}] /DA (/Helv 0 Tf 0 g) /Q 2 /V ({amount}) >>"
        ));
    }
    let n_fields = fields.len();
    let refs: Vec<String> = (0..n_fields).map(|i| format!("{} 0 R", 6 + i)).collect();
    let mut objects: Vec<String> = vec![
        format!(
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{}] /DA (/Helv 0 Tf 0 g) >> >>",
            refs.join(" ")
        ),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> /Annots [{}] >>",
            refs.join(" ")
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    objects.extend(fields);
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

/// Each row's label, line number and amount on one line of `out`.
fn assert_rows(out: &str, surface: &str) {
    for (label, number, amount) in ROWS {
        let marker = &label[..2];
        let line = out
            .lines()
            .find(|l| l.contains(marker))
            .unwrap_or_else(|| panic!("{surface}: {marker} missing:\n{out}"));
        assert!(
            line.contains(number) && line.contains(amount),
            "{surface}: the row {marker} does not hold its number {number} and amount {amount}:\n{out}"
        );
    }
}

#[test]
fn test_a_forms_amounts_read_on_their_rows_in_text() {
    let doc = PdfDocument::from_bytes(form()).unwrap();
    assert_rows(&doc.extract_text(0).unwrap(), "text");
}

#[test]
fn test_a_forms_amounts_read_on_their_rows_in_markdown() {
    let doc = PdfDocument::from_bytes(form()).unwrap();
    assert_rows(&doc.to_markdown(0, &Default::default()).unwrap(), "markdown");
}

#[test]
fn test_a_forms_amounts_read_on_their_rows_in_html() {
    let doc = PdfDocument::from_bytes(form()).unwrap();
    assert_rows(&doc.to_html(0, &Default::default()).unwrap(), "html");
}

#[test]
fn test_a_forms_amounts_read_on_their_rows_in_plain_text_conversion() {
    let doc = PdfDocument::from_bytes(form()).unwrap();
    assert_rows(&doc.to_plain_text(0, &Default::default()).unwrap(), "plain text");
}
