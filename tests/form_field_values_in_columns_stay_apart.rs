//! Field values of a three-column form stay in their own columns in Markdown.
//!
//! The form has three columns of fields, each a FreeText label above a text
//! widget. One row's widgets set their value in 24 pt, so the three values of
//! that row stand a few points apart across the columns' gutters. A seam
//! between two runs is bridged when an annotation sits in it — an inline
//! badge set between two words is one — but the label and the widget of the
//! next column only graze the seam's edge (the label's box starts a fraction
//! of a point left of its widget), and a widget is its own value's box, not
//! something set between two runs. Bridged, the row's three values became one
//! heading line (`# valA4 valB4 valC4`).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn form() -> Vec<u8> {
    let columns = [56.7f32, 219.6, 382.6];
    let sizes: Vec<u32> = (0..12).map(|r| if r == 4 { 24 } else { 12 }).collect();
    let mut objects: Vec<String> = vec![String::new(); 5];
    let mut annots = Vec::new();
    let mut fields = Vec::new();
    for (c, &x) in columns.iter().enumerate() {
        let col = ["A", "B", "C"][c];
        let mut y = 55.4f32;
        for (r, &size) in sizes.iter().enumerate() {
            objects.push(format!(
                "<< /Type /Annot /Subtype /FreeText /Rect [{x:.2} {:.2} {:.2} {:.2}] \
                 /Contents (Label{col}{r}) /DA (/Helv 6 Tf 0 g) /F 4 >>",
                792.0 - (y + 12.0),
                x + 90.0,
                792.0 - y
            ));
            annots.push(objects.len());
            objects.push(format!(
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (f{col}{r}) /V (val{col}{r}) \
                 /DA (/Helv {size} Tf 0 g) /Rect [{x:.2} {:.2} {:.2} {:.2}] /F 4 /P 3 0 R >>",
                792.0 - (y + 30.4),
                x + 143.0,
                792.0 - (y + 8.4)
            ));
            annots.push(objects.len());
            fields.push(objects.len());
            y += 35.4;
        }
    }
    let refs = |ids: &[usize]| {
        ids.iter()
            .map(|i| format!("{i} 0 R"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let content = "BT /F1 8 Tf 56.7 765 Td (Form Title) Tj ET";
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
fn test_large_field_values_of_one_row_stay_in_their_columns() {
    let doc = PdfDocument::from_bytes(form()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(
        !md.lines()
            .any(|l| l.contains("valA4") && l.contains("valB4")),
        "values of different columns are not one line: {md}"
    );
}
