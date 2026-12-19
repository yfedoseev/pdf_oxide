//! A long run of operands that ends in a byte no object can start with is
//! read once, not once per operand.
//!
//! Input: one page whose text object holds a few thousand numeric operands
//! followed by a lone `)` and then a well-formed `(after) Tj`. The `)` starts
//! no object (§7.2.2 gives a closing delimiter no role at the start of one),
//! so the operator the numbers belong to cannot be read.
//!
//! Expected: reading resumes past the unreadable byte having read each byte a
//! bounded number of times, so the page is extracted in time proportional to
//! its length and the `Tj` after the damage still shows "after". Recovery that
//! restarts one byte later and re-reads every remaining operand up to the same
//! byte does quadratic work: a few kilobytes take tens of seconds in the
//! default test profile, against a few milliseconds for a single pass.
//!
//! ISO 32000-1:2008 §7.8.2 describes a content stream as a sequence of
//! operands and operators; it prescribes no recovery, and nothing in it needs
//! an operand read more than once. Annex C.1: a construct past an
//! implementation limit is an error, not unbounded work.

mod common;

use pdf_oxide::PdfDocument;
use std::time::Duration;

/// Numeric operands before the stray byte. A single pass over them is a few
/// milliseconds; re-reading the tail from every operand is about
/// `OPERANDS² / 2` object parses.
const OPERANDS: usize = 8_000;

fn pdf(objects: &[Vec<u8>]) -> Vec<u8> {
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

/// A page whose text object reads `operands` numbers, a stray `)`, then
/// shows "after".
fn page(operands: usize) -> Vec<u8> {
    let mut content = String::from("BT /F1 12 Tf 72 700 Td\n");
    content.push_str(&"1 ".repeat(operands));
    content.push_str(")\n(after) Tj\nET\n");
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(content.as_bytes());
    stream.extend_from_slice(b"\nendstream");
    pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

#[test]
fn test_a_run_of_operands_with_no_operator_is_read_once() {
    let doc = PdfDocument::from_bytes(page(OPERANDS)).expect("open");
    let start = common::cost::thread_cpu();
    let text = doc.extract_text(0).expect("extract");
    let took = common::cost::thread_cpu().saturating_sub(start);
    assert!(
        took < Duration::from_secs(2),
        "{OPERANDS} operands before one unreadable byte took {took:?}; \
         a single pass over them takes milliseconds"
    );
    assert!(
        text.contains("after"),
        "the operator after the unreadable byte was lost: {text:?}"
    );
}
