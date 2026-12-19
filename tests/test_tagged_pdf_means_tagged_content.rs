//! A tagged-PDF shell over untagged content is not tagged PDF.
//!
//! PDF/A level A requires the content itself to be tagged (ISO 19005-2 §6.8.2,
//! built on ISO 32000-1 §14.8): every piece of real content belongs to a
//! structure element through a marked-content sequence with an MCID, and
//! everything else is marked as an artifact. The validator checked only that
//! `/MarkInfo /Marked true` and a `/StructTreeRoot` were present, and the
//! converter's `add_structure` wrote exactly that — an empty structure tree
//! over untagged content — so the library certified its own shell as PDF/A-2a.

use pdf_oxide::compliance::{
    validate_pdf_a, ActionType, ConversionConfig, ErrorCode, PdfAConverter, PdfALevel,
};
use pdf_oxide::PdfDocument;

fn document(catalog_extra: &str, content: &str, extra: &[String]) -> Vec<u8> {
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R /Lang (en) {catalog_extra} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /StructParents 0 \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    objects.extend_from_slice(extra);
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

fn untagged_content_reported(bytes: Vec<u8>) -> bool {
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    validate_pdf_a(&doc, PdfALevel::A2a)
        .unwrap()
        .errors
        .iter()
        .any(|e| e.code == ErrorCode::InvalidStructureTree)
}

const SHELL: &str = "/MarkInfo << /Marked true >> /StructTreeRoot 5 0 R";

#[test]
fn test_an_empty_structure_tree_over_untagged_content_is_not_tagged() {
    let bytes = document(
        SHELL,
        "BT /F1 12 Tf 72 720 Td (untagged) Tj ET 0 0 m 10 10 l S",
        &["<< /Type /StructTreeRoot /K [] >>".to_string()],
    );
    assert!(untagged_content_reported(bytes));
}

#[test]
#[allow(deprecated)] // the option is what this test exercises
fn test_conversion_does_not_fabricate_tagging() {
    let bytes = document("", "BT /F1 12 Tf 72 720 Td (untagged) Tj ET", &[]);
    let mut doc = PdfDocument::from_bytes(bytes).unwrap();
    let converter =
        PdfAConverter::new(PdfALevel::A2a).with_config(ConversionConfig::new().add_structure(true));
    let result = converter.convert(&mut doc).unwrap();
    assert!(
        !result
            .actions
            .iter()
            .any(|a| a.action_type == ActionType::AddedStructure),
        "a structure tree was fabricated over untagged content"
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.error_code == ErrorCode::MissingDocumentStructure),
        "the missing tagging was not reported as unfixable: {:?}",
        result.errors
    );
}

/// **The control.** Content inside an MCID sequence, and an artifact, is
/// tagged.
#[test]
fn test_tagged_content_is_tagged() {
    let bytes = document(
        SHELL,
        "/P <</MCID 0>> BDC BT /F1 12 Tf 72 720 Td (tagged) Tj ET EMC \
         /Artifact BMC 0 0 m 10 10 l S EMC",
        &[
            "<< /Type /StructTreeRoot /K [6 0 R] /ParentTree 7 0 R >>".to_string(),
            "<< /Type /StructElem /S /P /P 5 0 R /Pg 3 0 R /K 0 >>".to_string(),
            "<< /Nums [0 [6 0 R]] >>".to_string(),
        ],
    );
    assert!(!untagged_content_reported(bytes));
}
