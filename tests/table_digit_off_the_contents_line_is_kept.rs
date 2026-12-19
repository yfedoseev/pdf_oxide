//! A cell's digit is stripped as a form line number only where it numbers
//! lines.
//!
//! Forms number their lines with a digit at the left of the line (`1  Name`),
//! and a table detected over a form strips that number from the cell. A
//! contour plot's frame and gridlines also make a grid, and its labels sit in
//! the cells: a `1` set above and left of a `0.75` is a label of its own, not
//! the number of the `0.75` line. Stripped, the label left the text surface
//! too, because the flow de-duplication removed what the cell had claimed.

use pdf_oxide::PdfDocument;

/// A framed plot area split by one vertical and one horizontal rule, with
/// contour labels at 4.1 pt; `extra` is one more label.
fn plot(extra: (f32, f32, &str)) -> Vec<u8> {
    let label = |x: f32, y: f32, s: &str| format!("BT /F1 4.1 Tf {x} {y} Td ({s}) Tj ET\n");
    let mut content = String::from(
        "0.5 w 82.889 205.741 443.388 281.932 re S\n\
         0.8 w 437.54 205.741 m 437.54 487.673 l S\n\
         0.8 w 526.277 268.419 m 82.889 268.419 l S\n",
    );
    content += &label(310.0, 292.0, "1.25");
    content += &label(487.0, 302.0, "1");
    content += &label(390.0, 235.0, "0.75");
    content += &label(509.0, 236.0, "0.75");
    content += &label(extra.0, extra.1, extra.2);
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.28 841.89] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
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

fn ones(pdf: Vec<u8>) -> (usize, String) {
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    (text.split_whitespace().filter(|w| *w == "1").count(), text)
}

#[test]
fn test_a_digit_above_a_cells_content_is_kept() {
    // The extra `1` sits 19 pt above and left of the right-hand `0.75`.
    let (n, text) = ones(plot((456.0, 255.0, "1")));
    assert_eq!(n, 2, "both contour labels `1` are text: {text:?}");
}

#[test]
fn test_a_lone_digit_on_a_contents_line_is_kept() {
    // A `1` on the `0.75` line, to its left. A form's line numbers count its
    // lines down the rows, 1, 2, 3 at one x; a lone digit counts nothing and
    // is a label the page shows. Only content marked as an artifact may be
    // left out of the text (ISO 32000-1:2008 §14.8.2.2).
    let (n, text) = ones(plot((470.0, 236.0, "1")));
    assert_eq!(n, 2, "a lone digit beside a value is text: {text:?}");
}
