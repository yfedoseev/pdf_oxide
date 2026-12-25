//! Destructive redaction refuses a page whose content is damaged.
//!
//! The parser goes on past an operator it does not know, wrong operands and
//! bytes it cannot read (§7.8.2 has no rule for them), and other readers go on
//! in ways of their own. What the page shows may then stand elsewhere than the
//! redaction looks, and was left in the file with a report of success.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::{RedactionOptions, RedactionReport};

const SECRET: &str = "Account number";

fn page(content: &str) -> Vec<u8> {
    page_with(content, "")
}

/// [`page`], with `resources` beside its font.
fn page_with(content: &str, resources: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> {resources} >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, object) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{object}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let size = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for offset in &offsets {
        pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn redact(content: &str) -> pdf_oxide::Result<RedactionReport> {
    let mut editor = DocumentEditor::from_bytes(page(content)).expect("open editor");
    editor
        .add_redaction(0, [60.0, 690.0, 300.0, 720.0], None)
        .expect("queue redaction");
    editor.apply_redactions_destructive(RedactionOptions::default())
}

#[track_caller]
fn assert_refused(content: &str, reason: &str) {
    match redact(content) {
        Ok(report) => panic!("redacted, {} glyphs removed: {content}", report.glyphs_removed),
        Err(e) => assert_eq!(
            e.to_string(),
            format!(
                "Unsupported feature: the page's content is damaged, so what it shows cannot be \
                 located with certainty; redaction is refused rather than risk leaving text: \
                 Invalid PDF: {reason}"
            ),
            "{content}"
        ),
    }
}

#[test]
fn test_operators_written_together_are_refused() {
    assert_refused(
        &format!("BT /F1 12 Tf 72 600 Td (First) Tj ETBT /F1 12 Tf 72 700 Td ({SECRET}) Tj ET"),
        "operator 'ETBT' is not defined, outside a compatibility section",
    );
}

#[test]
fn test_a_number_that_reads_as_two_is_refused() {
    assert_refused(
        &format!("BT /F1 12 Tf 72 7-00 Td ({SECRET}) Tj ET"),
        "Operator 'Td' requires 2 operands (tx, ty), got 3",
    );
    assert_refused(
        &format!("BT /F1 12 Tf 1 0 0 1 72 700-5 Tm ({SECRET}) Tj ET"),
        "Operator 'Tm' requires 6 operands (a, b, c, d, e, f), got 7",
    );
}

#[test]
fn test_content_that_ends_within_an_operator_is_refused() {
    assert_refused(
        &format!("BT /F1 12 Tf 72 700 Td ({SECRET}) T"),
        "operator 'T' is not defined, outside a compatibility section",
    );
    assert_refused(
        &format!("BT /F1 12 Tf 72 700 Td ({SECRET})"),
        "content stream ends with 1 operand(s) and no operator",
    );
}

#[test]
fn test_bytes_that_are_no_token_are_refused() {
    assert_refused(
        &format!("BT /F1 12 Tf 72 700 Td )>> ({SECRET}) Tj ET"),
        "content stream has an unreadable operand",
    );
}

#[test]
fn test_sound_content_is_redacted() {
    for content in [
        format!("BT /F1 12 Tf 72 700 Td ({SECRET}) Tj ET"),
        format!("% a comment\nBT/F1 12 Tf 72 700 Td[({SECRET})-20()]TJ ET BX 1 2 unknown EX"),
    ] {
        let report = redact(&content).expect("sound content is redacted");
        assert!(report.glyphs_removed > 0, "{content}");
    }
}

/// The pen may come from the page's graphics state dictionary (Table 58): text
/// stroked with it reaches into a region its letters alone do not touch, and a
/// line of it that crosses the region is counted.
#[test]
fn test_the_pen_of_the_pages_graphics_state_is_used() {
    let state = "/ExtGState << /Wide << /LW 60 >> >>";
    let removed = |resources: &str| {
        let content = format!("BT /Wide gs 1 Tr /F1 12 Tf 72 670 Td ({SECRET}) Tj ET");
        let bytes = page_with(&content, resources);
        let mut editor = DocumentEditor::from_bytes(bytes).expect("open editor");
        editor
            .add_redaction(0, [60.0, 690.0, 300.0, 720.0], None)
            .expect("queue redaction");
        editor.apply_redactions_destructive(RedactionOptions::default())
    };
    assert!(removed(state).expect("redacted").glyphs_removed > 0);
    let thin = removed("/ExtGState << /Wide << /LW 1 >> >>").expect("redacted");
    assert_eq!(thin.glyphs_removed, 0);
}
