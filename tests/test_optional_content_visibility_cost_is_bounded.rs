//! An optional-content visibility expression whose subexpressions are shared
//! through indirect references costs time in proportion to its distinct
//! objects, not to the number of paths through them.
//!
//! Input: one page with a single `/OC /MC0 BDC … EMC` section. `/MC0` is a
//! membership dictionary whose `/VE` is a chain of thirteen indirect arrays,
//! each `[/And R R R]` naming the next array three times; the last names one
//! group, which is on. The expression has fourteen distinct objects, but
//! walking it as a tree visits 3^13 (about 1.6 million) leaves.
//!
//! Expected: every group is on, so the expression is true and the section's
//! text is extracted, in time bounded by the distinct objects (a value per
//! indirect object computed once). Re-loading and re-evaluating each shared
//! node at every reference takes tens of seconds in the default test profile.
//!
//! ISO 32000-1:2008 §8.11.2.2 (Table 99, `/VE`): operands of a visibility
//! expression are groups or further expressions, and §7.3.10 lets any of them
//! be an indirect object, so an expression that reuses a subexpression is
//! legal. Annex C.1: a construct past an implementation limit is an error,
//! not unbounded work.

mod common;

use pdf_oxide::PdfDocument;
use std::time::Duration;

/// Levels of `[/And R R R]`; the leaves sit at this depth, inside the
/// evaluator's own nesting allowance.
const LEVELS: usize = 13;
/// References from each level to the next.
const BRANCHES: usize = 3;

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

/// Objects: 1 catalog, 2 pages, 3 page, 4 content, 5 font, 6 membership
/// dictionary, 7 the group, 8.. the expression levels (8 is the root).
fn page() -> Vec<u8> {
    let content = "/OC /MC0 BDC BT /F1 12 Tf 72 700 Td (layered text) Tj ET EMC\n\
                   BT /F1 12 Tf 72 600 Td (plain text) Tj ET\n";
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R \
           /OCProperties << /OCGs [7 0 R] /D << /BaseState /ON >> >> >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> /Properties << /MC0 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /OCMD /OCGs [7 0 R] /VE 8 0 R >>".to_vec(),
        b"<< /Type /OCG /Name (Shared group) >>".to_vec(),
    ];
    for level in 0..LEVELS {
        let next = if level + 1 < LEVELS { 8 + level + 1 } else { 7 };
        let refs = vec![format!("{next} 0 R"); BRANCHES].join(" ");
        objects.push(format!("[/And {refs}]").into_bytes());
    }
    pdf(&objects)
}

#[test]
fn test_a_visibility_expression_with_shared_operands_is_evaluated_once_per_operand() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let start = common::cost::thread_cpu();
    let text = doc.extract_text(0).expect("extract");
    let took = common::cost::thread_cpu().saturating_sub(start);
    assert!(
        took < Duration::from_secs(2),
        "a visibility expression of {} distinct objects took {took:?} to evaluate",
        LEVELS + 1
    );
    assert!(text.contains("plain text"), "premise: {text:?}");
    assert!(
        text.contains("layered text"),
        "every group is on, so the expression is true and the section shows: {text:?}"
    );
}
