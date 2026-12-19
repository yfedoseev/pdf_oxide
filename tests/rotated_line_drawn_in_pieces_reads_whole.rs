//! A line of rotated text drawn in pieces reads as one line.
//!
//! A producer sets a heading along a baseline turned 90° and draws each
//! accented capital as a text object of its own, so one word arrives as
//! several runs: `BRA`, `Ž`, `EK`, `Á`, ` IHTEGUOBAR`, `Á`, ` ROVDEKA`. The
//! runs share their baseline (ISO 32000-1:2008 §9.4.4: a run's glyphs advance
//! along the writing axis the text matrix sets), and in reading order they are
//! one line; a neighbouring line on another baseline must not come between
//! them.

use pdf_oxide::PdfDocument;

/// One page whose text matrix turns the writing axis 90°, with the page's own
/// `/Rotate`.
fn page(rotate: u32) -> Vec<u8> {
    // Each piece starts where the one before ends, by the font's advances.
    let pieces = [
        (219.1, "BRA"),
        (237.6, "\\216"),
        (243.1, "EK"),
        (255.1, "\\301"),
        (261.1, " IHTEGUOBAR"),
        (323.1, "\\301"),
        (329.1, " ROVDEKA"),
    ];
    let mut content: String = pieces
        .iter()
        .map(|(y, t)| format!("BT /F1 1 Tf 0 9 -9 0 43.08 {y} Tm ({t}) Tj ET\n"))
        .collect();
    content += "BT /F1 1 Tf 0 9 -9 0 60 219.1 Tm (Second line of the page) Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Rotate {rotate} \
             /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
        ),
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

fn assert_whole(rotate: u32) {
    let text = PdfDocument::from_bytes(page(rotate))
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(
        text.contains("BRAŽEKÁ IHTEGUOBARÁ ROVDEKA"),
        "/Rotate {rotate}: the pieces of one line read as one: {text:?}"
    );
}

#[test]
fn test_rotated_line_drawn_in_pieces_reads_whole() {
    assert_whole(0);
}

#[test]
fn test_rotated_line_drawn_in_pieces_reads_whole_on_a_rotated_page() {
    assert_whole(90);
}

#[test]
fn test_rotated_pages_pieces_come_out_of_extract_spans_in_line_order() {
    // On a `/Rotate 90` page the runs are ordered in their upright frame;
    // the pieces of the heading keep their order along the line, ahead of
    // the line below.
    let doc = PdfDocument::from_bytes(page(90)).unwrap();
    let texts: Vec<String> = doc
        .extract_spans(0)
        .unwrap()
        .iter()
        .map(|s| s.text.clone())
        .collect();
    let at = |t: &str| texts.iter().position(|x| x.contains(t)).unwrap();
    assert!(
        at("BRA") < at("EK") && at("EK") < at("IHTEGUOBAR") && at("ROVDEKA") < at("Second"),
        "{texts:?}"
    );
}
