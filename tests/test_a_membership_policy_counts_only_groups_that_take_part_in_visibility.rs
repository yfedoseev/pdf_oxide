//! An optional-content membership dictionary's `/P` policy counts only the
//! groups that take part in visibility, and its entries may be indirect.
//!
//! ISO 32000-1:2008 §8.11.2.3: "If there is no match, the group shall have no
//! effect on visibility" — a group whose intent the configuration does not use
//! is left out of the policy, not counted as on. §8.11.2.2, Table 99 defines
//! `/P` and `/VE`, and §7.3.10 allows any value to be written as an indirect
//! object. A visibility expression past the evaluation limit is reported.

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

/// One page drawing "member text" inside `/OC /MC0 BDC … EMC`, where `/MC0` is
/// object 6, and "plain text" outside it. Groups are objects 7 and 8; `extra`
/// are objects 9 onwards.
fn page(oc_properties: &str, membership: &str, groups: [&str; 2], extra: &[String]) -> Vec<u8> {
    let content = "/OC /MC0 BDC BT /F1 12 Tf 72 700 Td (member text) Tj ET EMC\n\
                   BT /F1 12 Tf 72 600 Td (plain text) Tj ET\n";
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R /OCProperties {oc_properties} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> /Properties << /MC0 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        membership.to_string(),
        groups[0].to_string(),
        groups[1].to_string(),
    ];
    objects.extend(extra.iter().cloned());
    let mut pdf = b"%PDF-1.5\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_group_outside_the_configuration_intent_does_not_count_for_all_off() {
    // Group 7 takes part and is off; group 8 is a /Design group, which the
    // default /View configuration does not use. /AllOff holds.
    let pdf = page(
        "<< /OCGs [7 0 R 8 0 R] /D << /OFF [7 0 R] >> >>",
        "<< /Type /OCMD /OCGs [7 0 R 8 0 R] /P /AllOff >>",
        [
            "<< /Type /OCG /Name (Viewed) >>",
            "<< /Type /OCG /Name (Designed) /Intent /Design >>",
        ],
        &[],
    );
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(
        text.contains("member text"),
        "the only participating group is off, so /AllOff holds and the section shows; \
         a non-participating group was counted as on: {text:?}"
    );
    assert!(text.contains("plain text"), "{text:?}");
}

#[test]
fn test_an_indirect_visibility_policy_is_read() {
    // /P is /AllOn through a reference, and group 8 is off.
    let pdf = page(
        "<< /OCGs [7 0 R 8 0 R] /D << /OFF [8 0 R] >> >>",
        "<< /Type /OCMD /OCGs [7 0 R 8 0 R] /P 9 0 R >>",
        ["<< /Type /OCG /Name (A) >>", "<< /Type /OCG /Name (B) >>"],
        &["/AllOn".to_string()],
    );
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(
        !text.contains("member text"),
        "/P is /AllOn through a reference and one group is off, so the section is hidden; \
         the policy was read as the default /AnyOn: {text:?}"
    );
    assert!(text.contains("plain text"), "{text:?}");
}

#[test]
fn test_an_indirect_group_list_is_read() {
    // /OCGs is an array through a reference; /AllOn with group 8 off hides.
    let pdf = page(
        "<< /OCGs [7 0 R 8 0 R] /D << /OFF [8 0 R] >> >>",
        "<< /Type /OCMD /OCGs 9 0 R /P /AllOn >>",
        ["<< /Type /OCG /Name (A) >>", "<< /Type /OCG /Name (B) >>"],
        &["[7 0 R 8 0 R]".to_string()],
    );
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(
        !text.contains("member text"),
        "an indirect /OCGs array was read as no group: {text:?}"
    );
}

#[test]
fn test_a_deep_visibility_expression_is_evaluated_or_reported() {
    // Twenty nested /Not pairs over group 7, which is off.
    let mut ve = "7 0 R".to_string();
    for _ in 0..20 {
        ve = format!("[/Not [/Not {ve}]]");
    }
    let membership = format!("<< /Type /OCMD /OCGs [7 0 R] /VE {ve} >>");
    let pdf = page(
        "<< /OCGs [7 0 R 8 0 R] /D << /OFF [7 0 R] >> >>",
        &membership,
        ["<< /Type /OCG /Name (A) >>", "<< /Type /OCG /Name (B) >>"],
        &[],
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let text = doc.extract_text(0).unwrap();
    let reported = doc.structured_warnings().iter().any(|w| {
        w.category == WarningCategory::SpecViolation && w.message.contains("visibility expression")
    });
    assert!(
        !text.contains("member text") || reported,
        "a deep /VE over a group that is off was shown as visible with no report: {text:?}"
    );
}
