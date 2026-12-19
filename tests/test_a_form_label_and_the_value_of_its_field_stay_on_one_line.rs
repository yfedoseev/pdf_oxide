//! A form's labels and the values of its fields stay together in Markdown.
//!
//! The page lays out label and field pairs two to a row: a label at the left
//! with its field to the right, and a second pair further across on the rows
//! where the first pair's value sits half a line off. A grid found from the
//! text of the labels alone is a table of labels, and the fields' values were
//! written after it, each apart from its label. A grid with neither a ruling
//! nor a structure element behind it, over a page that has fields whose
//! values stand inside it, is not kept.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// (label, label x, label y from the top, value)
const PAIRS: [(&str, f32, f32, &str); 6] = [
    ("Item A", 94.0, 52.0, "1.00"),
    ("Item B", 94.0, 80.0, "2.00"),
    ("Item C", 308.0, 83.0, "4.00"),
    ("Sum A+B", 86.0, 107.0, "3.00"),
    ("Sum C", 306.0, 109.0, "232,324.00"),
    ("Overall", 93.0, 148.0, "7.00"),
];

fn form() -> Vec<u8> {
    let mut objects: Vec<String> = vec![String::new(); 5];
    let mut annots = Vec::new();
    let mut fields = Vec::new();
    let mut content = String::new();
    for (k, (label, x, top, value)) in PAIRS.iter().enumerate() {
        content.push_str(&format!("BT /F1 12 Tf {x} {} Td ({label}) Tj ET\n", 792.0 - top - 12.0));
        let (fx, fy) = (x + 46.0, 792.0 - top - 22.0);
        objects.push(format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (f{k}) /V ({value}) \
             /DA (/Helv 12 Tf 0 g) /Rect [{fx:.2} {fy:.2} {:.2} {:.2}] /F 4 /P 3 0 R >>",
            fx + 150.0,
            fy + 22.0
        ));
        annots.push(objects.len());
        fields.push(objects.len());
    }
    let refs = |ids: &[usize]| {
        ids.iter()
            .map(|i| format!("{i} 0 R"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    objects[0] = format!(
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{}] /DA (/Helv 0 Tf 0 g) \
         /DR << /Font << /Helv 5 0 R >> >> >> >>",
        refs(&fields)
    );
    objects[1] = "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string();
    objects[2] = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /Helv 5 0 R >> >> /Annots [{}] >>",
        refs(&annots)
    );
    objects[3] = format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len());
    objects[4] =
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string();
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
fn test_a_form_label_and_the_value_of_its_field_stay_on_one_line() {
    let doc = PdfDocument::from_bytes(form()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(!md.lines().any(|l| l.trim_start().starts_with('|')), "{md}");
    for (label, _, _, value) in PAIRS {
        assert!(
            md.lines().any(|l| l.contains(label) && l.contains(value)),
            "{label} and {value} are apart:\n{md}"
        );
    }
}
