//! A line of text set just above the top rule of a ruled box, starting left of
//! the box, is no row of the table the box holds: it reads once, whole, in
//! text and in Markdown. Invented text.

use pdf_oxide::PdfDocument;

/// A payment slip: a box ruled from x 215 to 577 between y 162 and 198, split
/// by verticals at x 432 and 540, holding a bold prompt with a note under it,
/// a large `26` and two small labels; and 7 pt above its top rule, starting
/// at x 204.7, left of the box, a bold 8 pt line.
fn page() -> Vec<u8> {
    let rules: [(f32, f32, f32, f32); 10] = [
        (215.0, 198.0, 432.2, 198.0),
        (216.0, 199.0, 216.0, 173.0),
        (215.0, 162.0, 432.2, 162.0),
        (216.0, 175.0, 216.0, 161.0),
        (431.0, 162.0, 540.2, 162.0),
        (432.0, 199.0, 432.0, 161.0),
        (539.8, 198.0, 577.0, 198.0),
        (539.8, 162.0, 577.0, 162.0),
        (576.0, 199.0, 576.0, 161.0),
        (540.0, 199.0, 540.0, 161.0),
    ];
    let mut content = String::from("2 w\n");
    for (x0, y0, x1, y1) in rules {
        content.push_str(&format!("{x0} {y0} m {x1} {y1} l S\n"));
    }
    content.push_str(
        "BT /F2 8 Tf 1 0 0 1 204.7 205.26 Tm (Never fold this slip or the cheque to the return.) Tj ET\n\
         BT /F2 10 Tf 1 0 0 1 232 177.83 Tm (Write the sum you are sending.) Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 232 166.47 Tm (Make the cheque out to the office named.) Tj ET\n\
         BT /F2 20 Tf 1 0 0 1 510.4 204.69 Tm (26) Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 475.3 190.97 Tm (Units) Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 548.79 190.97 Tm (Parts) Tj ET\n",
    );
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

const LINE: &str = "fold this slip or the cheque to the return.";

#[test]
#[ignore = "open: a line above a ruled box's top rule is read twice"]
fn test_a_line_above_a_ruled_box_reads_once_in_text() {
    let t = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert_eq!(t.matches(LINE).count(), 1, "the line reads once: {t:?}");
    assert!(t.contains("Never fold this slip"), "the line reads whole: {t:?}");
}

#[test]
#[ignore = "open: a line above a ruled box's top rule is read twice and split into a cell"]
fn test_a_line_above_a_ruled_box_reads_once_in_markdown() {
    let md = PdfDocument::from_bytes(page())
        .expect("open")
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown");
    assert_eq!(md.matches(LINE).count(), 1, "the line reads once: {md:?}");
    assert!(md.contains("Never fold this slip"), "the line reads whole: {md:?}");
}
