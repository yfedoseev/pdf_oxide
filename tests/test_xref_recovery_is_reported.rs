//! A document whose cross-reference table had to be rebuilt says so.
//!
//! `WarningCategory::XrefRecovery` was declared at `warnings.rs:47` and mapped
//! to `"xref_recovery"` at `:84`, and **raised nowhere in the crate** — the same
//! declared-and-never-constructed shape as an earlier report's `FontNotEmbedded`.
//!
//! It is the single most useful thing a caller can know about such a document:
//!
//! * it explains a slow open — the rebuild scans the whole file for `N G obj`
//!   headers, which is why an earlier report measures 778–956 ms against a 2.7 ms clean
//!   open on the same document;
//! * it explains disagreements *afterwards*. A rebuilt table can reach objects
//!   the page tree does not describe, so `page_count()` and `extract_text(i)`
//!   can legitimately disagree about how many pages exist — which is an earlier report's
//!   damaging half, where `page_count()` returns 0 on a page that extracts.
//!
//! This test covers the reporting. The count disagreement itself is not fixed
//! here: reproducing it needs the reporter's structure-aware mutants, whose
//! seed keeps its page tree inside an object stream, and a fix that changed
//! `page_count` without one would be unmeasurable.

use pdf_oxide::document::PdfDocument;

/// A document whose `startxref` points at nothing, so the table has to be
/// rebuilt by scanning. The objects themselves are intact and well-formed.
fn pdf_with_an_unusable_startxref() -> Vec<u8> {
    let content = "BT /F1 12 Tf 1 0 0 1 60 700 Tm (Recovered) Tj ET\n";
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    for (i, body) in objs.iter().enumerate() {
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    // No xref table at all, and a startxref pointing past the end of the file.
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n999999999\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

/// The same objects with a correct xref table — the control.
fn healthy_pdf() -> Vec<u8> {
    let content = "BT /F1 12 Tf 1 0 0 1 60 700 Tm (Healthy) Tj ET\n";
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

fn recovery_warnings(pdf: Vec<u8>) -> (String, Vec<String>) {
    let doc = PdfDocument::from_bytes(pdf).expect("open fixture");
    let text = doc.extract_text(0).unwrap_or_default();
    let warnings = doc
        .structured_warnings()
        .iter()
        .filter(|w| w.message.contains("cross-reference table"))
        .map(|w| w.message.clone())
        .collect();
    (text, warnings)
}

#[test]
fn test_rebuilt_xref_is_reported() {
    let (text, warnings) = recovery_warnings(pdf_with_an_unusable_startxref());
    // Premise: recovery must actually have succeeded, or this is testing a
    // failed open rather than a silent recovery.
    assert!(
        text.contains("Recovered"),
        "premise: the document must still read after recovery.\nGot: {text:?}"
    );
    assert!(
        !warnings.is_empty(),
        "the cross-reference table was rebuilt by scanning the whole file and \
         nothing was reported. That scan is why such a document opens hundreds \
         of times slower, and why its page tree can disagree with its objects \
         afterwards"
    );
}

#[test]
fn test_healthy_document_is_not_reported() {
    // The control: a warning on every document is a warning nobody reads.
    let (text, warnings) = recovery_warnings(healthy_pdf());
    assert!(text.contains("Healthy"), "premise: the control must read.\nGot: {text:?}");
    assert!(
        warnings.is_empty(),
        "a document with a usable xref was reported as recovered.\nGot: {warnings:?}"
    );
}
