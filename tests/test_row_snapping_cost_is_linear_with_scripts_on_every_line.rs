//! Putting a page's runs on their rows costs time in proportion to the
//! runs, also when every line carries smaller runs beside its text.
//!
//! A run set smaller than the rest of its row (a footnote mark, a script)
//! is asked whether it continues another run in its own type and whether
//! another run stands over or under it. Each question was answered by a
//! pass over every run on the page, so a page of N such runs cost N passes
//! of N.
//!
//! The page holds lines of ten pairs: a word at 10 pt and a mark at 7 pt
//! raised 3 pt where the word's advance ends, each its own text object. Two pages are
//! measured, one with eight times the lines of the other. Expected: the
//! larger costs about eight times the smaller, not about sixty-four, and
//! every word and mark is read.

mod common;

use common::cost::thread_cpu;
use pdf_oxide::PdfDocument;
use std::time::Duration;

const PAIRS_PER_LINE: usize = 10;

fn page(lines: usize) -> Vec<u8> {
    let height = 72 + lines * 14;
    let mut c = String::with_capacity(lines * PAIRS_PER_LINE * 90);
    for l in 0..lines {
        let y = height - 36 - 14 * l;
        for k in 0..PAIRS_PER_LINE {
            let x = 20 + 55 * k;
            c.push_str(&format!("BT /F1 10 Tf {x} {y} Td (word) Tj ET\n"));
            // Where the word's advance ends: `word` is 21.67 pt wide in
            // Helvetica at 10 pt, so the mark begins as its script.
            c.push_str(&format!("BT /F1 7 Tf {:.2} {} Td (1) Tj ET\n", x as f32 + 21.67, y + 3));
        }
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 {height}] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn cost(lines: usize, tries: usize) -> Duration {
    let pdf = page(lines);
    (0..tries)
        .map(|_| {
            let doc = PdfDocument::from_bytes(pdf.clone()).expect("open");
            let start = thread_cpu();
            let text = doc.extract_text(0).expect("text");
            let elapsed = thread_cpu().saturating_sub(start);
            assert_eq!(text.matches("word").count(), lines * PAIRS_PER_LINE, "every word read");
            assert_eq!(text.matches('1').count(), lines * PAIRS_PER_LINE, "every mark read");
            elapsed
        })
        .min()
        .expect("at least one try")
}

#[test]
fn test_snapping_rows_with_a_script_on_every_line_is_linear() {
    let (small, large) = common::cost::least_costs(|| cost(60, 1), || cost(480, 1));
    // Linear work: about 8x. Quadratic work: about 64x.
    let ratio = large.as_secs_f64() / small.as_secs_f64().max(1e-6);
    assert!(
        ratio < 20.0 || large < Duration::from_millis(250),
        "60 lines took {small:?}, 480 took {large:?}: ratio {ratio:.1}"
    );
}
