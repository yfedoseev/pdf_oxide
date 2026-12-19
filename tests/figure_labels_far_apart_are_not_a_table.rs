//! Labels of a figure set rows far apart are not a table.
//!
//! A page heads a figure of eight panels, two by four, with a one-word label
//! under each panel, below a header drawn by a form XObject. The label rows
//! stand some 85 pt apart in 10 pt type — eight lines' height. The text-only
//! table fallback found two aligned columns among the labels and the header
//! and title lines above them and took them for a grid. Rows of a table follow
//! one another within a few line heights; rows this far apart are separate
//! captions (pdfminer reads such a gap, past `line_margin`, as the end of a
//! text box).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let header = "BT /F2 11 Tf 136.063 51.450 Td [(Sample Report 013)] TJ ET \
                  BT /F1 10 Tf 136.063 38.832 Td [(by the Example Author - example.org)] TJ ET \
                  BT /F1 10 Tf 136.063 26.332 Td [(www.example.org)] TJ ET";
    let mut content = String::from(
        "q 1 0 0 1 0 765.354567 cm /XT5 Do Q\n\
         BT /F2 20 Tf 178.168 745.515 Td [(Panel Overview Figure)] TJ ET\n",
    );
    let labels = [
        (144.567, 645.023, "Upper"),
        (357.166, 645.023, "Lower"),
        (201.260, 559.984, "Inner"),
        (357.166, 559.984, "Outer"),
        (201.260, 474.945, "Front"),
        (357.166, 474.945, "Back"),
        (201.260, 389.905, "Left"),
        (357.166, 389.905, "Right"),
    ];
    for (x, y, s) in labels {
        content += &format!("BT /F1 10 Tf {x} {y} Td [({s})] TJ ET\n");
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.28 841.89] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> /XObject << /XT5 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 595.276 76.535] \
             /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Length {} >>\nstream\n{header}\nendstream",
            header.len()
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

#[test]
fn test_figure_labels_rows_far_apart_are_not_a_table() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(!md.lines().any(|l| l.starts_with('|')), "no table: {md}");
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(!html.contains("<table"), "no table: {html}");
}
