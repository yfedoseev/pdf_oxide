//! A register's 32-bit grid, one digit to a cell a little over an em wide,
//! reads as a table of 33 columns: its label and one column per bit.
//!
//! The page: three rows of filled cells (a wide label cell and 32 narrow
//! ones). The bit numbers 31 to 10 are one run set across their cells, spaces
//! between, and 9 to 0 a run each; the reset value is a digit per cell. A
//! ruled grid may have no more columns than its width over its text allows,
//! and an allowance of two ems a column held this one to 32: it was read as
//! six columns of several bits each.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Left edge of a bit cell, 0 for bit 31.
fn cell(i: usize) -> f32 {
    246.16 + 9.12 * i as f32
}

fn page() -> Vec<u8> {
    let mut fills = String::new();
    let mut runs = String::new();
    for (r, label) in ["Bit number", "ID", "Reset 0x00000000"].iter().enumerate() {
        let y = 700.0 - 14.0 * r as f32;
        fills += &format!("0.87 0.87 0.87 rg 85 {y} 161.16 13.5 re f\n");
        for i in 0..32 {
            fills += &format!("0.87 0.87 0.87 rg {} {y} 9.12 13.5 re f\n", cell(i));
        }
        let base = y + 4.0;
        runs += &format!("0 Tc 1 0 0 1 87 {base} Tm ({label}) Tj\n");
        match r {
            0 => {
                // 31 to 10 in one run: each number with its space is one cell.
                let numbers: Vec<String> = (10..=31).rev().map(|n| n.to_string()).collect();
                runs += &format!(
                    "-0.2033 Tc 1 0 0 1 248.2 {base} Tm ({} ) Tj 0 Tc\n",
                    numbers.join(" ")
                );
                for i in 22..32 {
                    runs += &format!("1 0 0 1 {} {base} Tm ({}) Tj\n", cell(i) + 2.6, 31 - i);
                }
            },
            1 => runs += &format!("1 0 0 1 {} {base} Tm (A) Tj\n", cell(31) + 2.6),
            _ => {
                for i in 0..32 {
                    runs += &format!("1 0 0 1 {} {base} Tm (0) Tj\n", cell(i) + 2.6);
                }
            },
        }
    }
    let content = format!("{fills}0 g\nBT /F1 7 Tf\n{runs}ET\n");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.28 841.89] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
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

#[test]
fn test_a_bit_grid_of_one_digit_cells_keeps_every_column() {
    let md = PdfDocument::from_bytes(page())
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap();
    let numbers = md
        .lines()
        .find(|l| l.starts_with("| Bit number"))
        .unwrap_or_else(|| panic!("a bit-number row: {md}"));
    assert_eq!(numbers.matches('|').count(), 34, "33 cells: {numbers}");
    assert!(
        numbers.contains("| 31 | 30 | 29 |") && numbers.contains("| 1 | 0 |"),
        "{numbers}"
    );
    let reset = md.lines().find(|l| l.contains("Reset 0x00000000")).unwrap();
    assert_eq!(reset.matches("| 0 ").count(), 32, "a reset bit per cell: {reset}");
}
