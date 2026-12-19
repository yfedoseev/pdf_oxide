//! Digit runs drawn apart are read as separate numbers; no decimal point is
//! written between them.
//!
//! Text extraction reports the characters a page shows (ISO 32000-1:2008
//! §9.10); a `.` that no glyph draws is not on the page. Two pure-digit runs
//! 0.4–1.3 em apart, the second one or two digits long, were joined with an
//! invented `.`, meant for a form that prints an amount's integer and cents
//! in separate boxes. A register table's bit-number row `8 7 6 5 4 3 2 1 0`
//! and its reset row `0 0 0 0` came out as `8.7 6.5 4.3 2.1 0` and
//! `0.0 0.0` — numbers the page does not contain.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A page showing each of `runs` in its own text object (`BT` … `ET`, as
/// table generators draw cells) in Helvetica at 10 pt on one baseline, at the
/// x positions given.
fn page(runs: &[(&str, f32)]) -> Vec<u8> {
    let mut content = String::new();
    for (text, x) in runs {
        content.push_str(&format!("BT /F1 10 Tf {x} 700 Td ({text}) Tj ET\n"));
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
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

/// The page's text, Markdown and HTML, whitespace collapsed.
fn surfaces(pdf: Vec<u8>) -> [String; 3] {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = ConversionOptions::default();
    let squash = |s: String| s.split_whitespace().collect::<Vec<_>>().join(" ");
    [
        squash(doc.extract_text(0).unwrap()),
        squash(doc.to_markdown(0, &opts).unwrap()),
        squash(doc.to_html(0, &opts).unwrap()),
    ]
}

/// Digits 8 down to 0, 13.9 pt apart (each glyph 5.56 pt wide, so the gaps
/// are 0.83 em).
fn bit_row() -> Vec<(&'static str, f32)> {
    ["8", "7", "6", "5", "4", "3", "2", "1", "0"]
        .into_iter()
        .enumerate()
        .map(|(i, d)| (d, 100.0 + 13.9 * i as f32))
        .collect()
}

#[test]
fn test_a_bit_number_row_keeps_its_digits_apart() {
    for s in surfaces(page(&bit_row())) {
        assert!(!s.contains('.'), "no point is drawn: {s:?}");
        assert!(s.contains("8 7 6 5 4 3 2 1 0"), "{s:?}");
    }
}

#[test]
fn test_a_reset_value_row_keeps_its_digits_apart() {
    let row: Vec<(&str, f32)> = ["0", "0", "0", "1"]
        .into_iter()
        .enumerate()
        .map(|(i, d)| (d, 100.0 + 13.9 * i as f32))
        .collect();
    for s in surfaces(page(&row)) {
        assert!(!s.contains('.'), "{s:?}");
        assert!(s.contains("0 0 0 1"), "{s:?}");
    }
}

#[test]
fn test_an_amount_in_two_boxes_is_read_as_drawn() {
    // Integer and cents printed in separate boxes 9 pt apart, with no point
    // drawn: both numbers are kept, apart, as the page shows them.
    let s = surfaces(page(&[("123456", 100.0), ("72", 142.36)]));
    for s in s {
        assert!(!s.contains("123456.72"), "{s:?}");
        assert!(s.contains("123456 72"), "{s:?}");
    }
}

#[test]
fn test_a_drawn_decimal_point_is_kept() {
    let s = surfaces(page(&[("2.5", 100.0)]));
    for s in s {
        assert!(s.contains("2.5"), "{s:?}");
    }
}
