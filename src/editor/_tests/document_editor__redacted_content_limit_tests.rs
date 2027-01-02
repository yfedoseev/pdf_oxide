use super::*;
use crate::redaction::{RedactionOptions, RedactionRegion};

/// Three pages of an object each, which name one content stream.
fn editor() -> DocumentEditor {
    let content = "BT /F1 12 Tf 72 720 Td (Public) Tj 0 -100 Td (Private) Tj ET";
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R \
                /Resources << /Font << /F1 7 0 R >> >> >>";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>".to_string(),
        page.to_string(),
        page.to_string(),
        page.to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = String::from("%PDF-1.7\n");
    let mut table = format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for (i, object) in objects.iter().enumerate() {
        table += &format!("{:010} 00000 n \n", pdf.len());
        pdf += &format!("{} 0 obj\n{object}\nendobj\n", i + 1);
    }
    let start = pdf.len();
    pdf += &format!(
        "{table}trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF",
        objects.len() + 1
    );
    DocumentEditor::from_bytes(pdf.into_bytes()).expect("editor")
}

/// Each redacted page has content of its own, held until the save: together they have a
/// limit, and a page over it is refused and not marked as done.
#[test]
fn test_redacted_pages_that_share_a_stream_have_a_limit_together() {
    let mut editor = editor();
    for page in 0..3 {
        editor
            .redaction_regions
            .insert(page, vec![RedactionRegion::from_rect(70.0, 610.0, 200.0, 640.0, None)]);
    }
    let options = RedactionOptions::default();
    let mut redact = |editor: &mut DocumentEditor, page| {
        editor.apply_redactions_destructive_for_page(page, &options)
    };
    redact(&mut editor, 0).expect("first page");
    let of_one = editor.redacted_content[&0].len();
    editor.max_redacted_content = 2 * of_one;
    redact(&mut editor, 1).expect("second page");
    // A page done again takes the place of what it had.
    redact(&mut editor, 1).expect("second page again");
    let refused = redact(&mut editor, 2).expect_err("third page");
    assert_eq!(
        refused.to_string(),
        format!(
            "Invalid operation: the contents of the redacted pages take more than {} bytes \
             together; save those redacted so far before others",
            2 * of_one
        )
    );
    assert!(!editor.redacted_content.contains_key(&2));
}
