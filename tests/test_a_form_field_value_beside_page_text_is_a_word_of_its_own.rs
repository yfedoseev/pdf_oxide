//! A page that reads `1 + 2 = 3`, where the numbers are the values of three
//! text fields and the operators are page text, keeps every value a word of
//! its own. Each value is set smaller than the operators and stands higher,
//! in its field's rectangle, which is the shape of a superscript; it was
//! read as one (`1+2 =3`).
//!
//! ISO 32000-1:2008 §12.7.3: a field is an element of its own; its value is
//! not part of the word of the text beside it.

use pdf_oxide::PdfDocument;

/// Field rectangles (x0, x1) on one row, y from 472.5 to 532.5.
const FIELDS: [(f32, f32, &str); 3] =
    [(42.0, 168.0, "1"), (219.0, 345.0, "2"), (420.0, 546.0, "3")];

fn page() -> Vec<u8> {
    let content = "BT /F1 72 Tf 172.968 479.148 Td (+) Tj ET\n\
                   BT /F1 72 Tf 360.468 477.312 Td (=) Tj ET";
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R 8 0 R 10 0 R] >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R 8 0 R 10 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    for (i, (x0, x1, value)) in FIELDS.iter().enumerate() {
        let ap = format!("/Tx BMC q BT 0 g /F1 50 Tf 1 12.65 Td ({value}) Tj ET Q EMC");
        objects.push(format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (Field{i}) /V ({value}) \
             /Rect [{x0} 472.5 {x1} 532.5] /P 3 0 R /AP << /N {} 0 R >> >>",
            7 + 2 * i
        ));
        objects.push(format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 {} 60] \
             /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n{ap}\nendstream",
            x1 - x0,
            ap.len()
        ));
    }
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
fn test_each_field_value_is_a_word_of_its_own() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let words: Vec<&str> = out
            .split(|c: char| c.is_whitespace() || c == '<' || c == '>')
            .filter(|w| !w.is_empty())
            .collect();
        for value in ["1", "2", "3"] {
            assert!(words.contains(&value), "{surface}: {value:?} is not a word: {out}");
        }
        // Not set as a script on any surface.
        assert!(!out.contains("<sup>") && !out.contains('^'), "{surface}: {out}");
        // In the page's order, where the surface places field values among
        // the page text (plain text does; markdown and HTML place them after
        // it, a separate defect).
        if surface == "text" {
            let at = |w: &str| words.iter().position(|x| *x == w).unwrap();
            assert!(
                at("1") < at("+") && at("+") < at("2") && at("2") < at("=") && at("=") < at("3"),
                "{surface}: {out}"
            );
        }
    }
}

/// Markdown and HTML place each field value where the page shows it, among
/// the page text, as plain text does: `1 + 2 = 3`, not the operators first
/// and the values after them.
#[test]
fn test_field_values_stand_in_the_page_order_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let words: Vec<&str> = out
            .split(|c: char| c.is_whitespace() || c == '<' || c == '>')
            .filter(|w| !w.is_empty())
            .collect();
        let at = |w: &str| words.iter().position(|x| *x == w).unwrap();
        assert!(
            at("1") < at("+") && at("+") < at("2") && at("2") < at("=") && at("=") < at("3"),
            "{surface}: {out}"
        );
    }
}
