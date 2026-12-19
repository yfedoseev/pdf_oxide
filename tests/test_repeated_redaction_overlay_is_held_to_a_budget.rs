//! A redaction's repeated overlay text cannot grow the file without bound.
//!
//! ISO 32000-1:2008 §12.5.6.23, Table 192: after the content under a
//! redaction is removed, its /OverlayText is drawn over the region, repeated
//! to fill it with /Repeat. The text is the file's own data, so a long text
//! repeated across a large region multiplied the file's size: 5,000
//! characters across a 5,000 pt square wrote a 4 MB content stream. The
//! text is cut to 1,024 characters and the repetition held to a budget.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::RedactionOptions;

fn pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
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

fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut s = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    s.extend_from_slice(data);
    s.extend_from_slice(b"\nendstream");
    s
}

fn redacted(pdf: Vec<u8>) -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor.apply_all_redactions().unwrap();
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .unwrap();
    editor
        // Uncompressed, so the size is the overlay content as written.
        .save_to_bytes_with_options(SaveOptions {
            compress: false,
            ..SaveOptions::full_rewrite()
        })
        .unwrap()
}

#[test]
fn test_repeated_overlay_text_is_held_to_a_budget() {
    // 5,000 characters of narrow text at 1 pt, repeated across a large
    // region: unbounded, a few megabytes of content.
    let long = "i".repeat(5000);
    let objects = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 5000 5000] /Contents 4 0 R \
          /Annots [5 0 R] >>"
            .to_vec(),
        stream("", b""),
        format!(
            "<< /Type /Annot /Subtype /Redact /Rect [0 0 5000 5000] /OverlayText ({long}) \
             /DA (/Helv 1 Tf 0 g) /Repeat true >>"
        )
        .into_bytes(),
    ];
    let out = redacted(pdf(&objects));
    assert!(out.len() < 512 * 1024, "the saved file is {} bytes", out.len());
}
