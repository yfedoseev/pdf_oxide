//! A ruled table cell holds two values side by side, the right one set 2.5 pt
//! higher than the left (8 pt type: their glyphs overlap by most of their
//! height). They are one line of the cell, read left to right; taken as two
//! lines by their baselines, the higher one was read first (`8% 4%`). Values
//! on one baseline guard the plain case. A footnote mark half the size, set
//! high after a header word, is read after that word on its line. Invented
//! text.

use pdf_oxide::PdfDocument;

/// A 3 × 3 ruled grid; the last row's right cell holds `4%` at x 305 and
/// `8%` at x 325, `raise` points higher.
fn page(raise: f32) -> Vec<u8> {
    let run = |x: f32, y: f32, t: &str| format!("BT /F1 8 Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET\n");
    let mut c = String::from("0.5 w\n");
    for x in [100, 200, 300, 400] {
        c += &format!("{x} 500 m {x} 560 l S\n");
    }
    for y in [560, 540, 520, 500] {
        c += &format!("100 {y} m 400 {y} l S\n");
    }
    c += &run(105.0, 546.0, "Group");
    c += &run(205.0, 546.0, "Last year");
    c += &run(305.0, 546.0, "This year");
    c += "BT /F1 4.5 Tf 1 0 0 1 336 550.66 Tm ((1)) Tj ET\n";
    c += &run(105.0, 526.0, "Tested");
    c += &run(205.0, 526.0, "170");
    c += &run(225.0, 526.0, "159");
    c += &run(305.0, 526.0, "10");
    c += &run(325.0, 526.0, "19");
    c += &run(105.0, 506.0, "Share");
    c += &run(205.0, 506.0, "67%");
    c += &run(230.0, 506.0, "65%");
    c += &run(305.0, 506.0, "4%");
    c += &run(325.0, 506.0 + raise, "8%");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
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

fn markdown(raise: f32) -> String {
    PdfDocument::from_bytes(page(raise))
        .expect("open")
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown")
}

#[test]
fn test_a_raised_value_beside_another_in_a_cell_reads_after_it() {
    let md = markdown(2.5);
    assert!(md.contains("| 4% 8% |"), "left to right: {md:?}");
}

/// Two values on one baseline; this guards it.
#[test]
fn test_two_values_on_one_baseline_in_a_cell_read_left_to_right() {
    let md = markdown(0.0);
    assert!(md.contains("| 4% 8% |"), "left to right: {md:?}");
}

/// A footnote mark set high after a header word stays after it.
#[test]
fn test_a_footnote_mark_after_a_cells_word_reads_after_it() {
    let md = markdown(0.0);
    assert!(md.contains("| This year (1) |"), "mark after its word: {md:?}");
}
