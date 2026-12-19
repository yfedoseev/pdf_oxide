//! Two label lines set on a white box painted over a chart's gridlines are
//! read once, as text: the gridlines under the box do not make them table
//! cells, and they are not read a second time. Invented text.

use pdf_oxide::PdfDocument;

/// Five vertical gridlines (x 316–419) and three horizontal ones (y 206.6,
/// 221.0, 235.6); white boxes painted over part of them; then two 8 pt
/// Helvetica label lines at x 310.17, baselines 220.93 and 211.01.
fn page() -> Vec<u8> {
    let mut content = String::from("0.454 w\n");
    for x in [418.7, 393.3, 367.7, 342.0, 316.2] {
        content.push_str(&format!("{x} 106.1 m {x} 250.1 l S\n"));
    }
    for y in [206.6, 221.0, 235.6] {
        content.push_str(&format!("418.7 {y} m 213.3 {y} l S\n"));
    }
    content.push_str("1 g 307.8 198.9 99.9 30.4 re f 283.6 178.2 94.7 11.7 re f 0 g\n");
    content.push_str("BT /F1 8 Tf 1 0 0 1 310.17 220.93 Tm (GATE TIME \\(t) Tj ET\n");
    content.push_str("BT /F1 8 Tf 1 0 0 1 310.17 211.01 Tm (IS THE SPAN WHERE THE) Tj ET\n");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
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

fn doc() -> PdfDocument {
    PdfDocument::from_bytes(page()).expect("open")
}

#[test]
#[ignore = "open: a label on a white box over gridlines is read twice"]
fn test_a_label_on_a_white_box_over_a_grid_reads_once_in_text() {
    let t = doc().extract_text(0).expect("text");
    assert_eq!(t.matches("GATE TIME").count(), 1, "{t:?}");
    assert_eq!(t.matches("WHERE THE").count(), 1, "{t:?}");
}

#[test]
#[ignore = "open: a label on a white box over gridlines is made a Markdown table"]
fn test_a_label_on_a_white_box_over_a_grid_is_no_table_in_markdown() {
    let md = doc()
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown");
    assert!(!md.contains("|---"), "no table: {md:?}");
    assert_eq!(md.matches("GATE").count(), 1, "{md:?}");
}

/// Both label lines read; this guards it.
#[test]
fn test_a_label_on_a_white_box_over_a_grid_reads_both_lines() {
    let t = doc().extract_text(0).expect("text");
    assert!(t.contains("GATE TIME (t") && t.contains("IS THE SPAN WHERE THE"), "{t:?}");
}
