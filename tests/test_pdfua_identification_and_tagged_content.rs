//! PDF/UA requires its identification and tagged content.
//!
//! ISO 14289-1 §5: a conforming file identifies itself with `pdfuaid:part` in
//! its XMP, and §7.1 requires all real content to be tagged — in the
//! structure tree through marked content, or marked as an artifact. The
//! validator declared both rules and checked neither: a document with
//! `/Marked true`, an empty structure tree, a title and a language validated
//! as PDF/UA-1 over untagged content and without any identification.

use pdf_oxide::compliance::{validate_pdf_ua, PdfUaLevel, UaErrorCode};
use pdf_oxide::PdfDocument;

fn document(pdfuaid: Option<&str>, content: &str, tagged_tree: bool) -> Vec<u8> {
    let xmp = pdfuaid.map(|part| {
        format!(
            r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:pdfuaid="http://www.aiim.org/pdfua/ns/id/" pdfuaid:part="{part}"/>
</rdf:RDF></x:xmpmeta>"#
        )
    });
    let tree = if tagged_tree {
        "<< /Type /StructTreeRoot /K [6 0 R] /ParentTree 7 0 R >>"
    } else {
        "<< /Type /StructTreeRoot /K [] >>"
    };
    let mut objects = vec![
        format!(
            "<< /Type /Catalog /Pages 2 0 R /Lang (en) /MarkInfo << /Marked true >> \
             /StructTreeRoot 5 0 R /ViewerPreferences << /DisplayDocTitle true >> {} >>",
            if xmp.is_some() { "/Metadata 8 0 R" } else { "" }
        ),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /StructParents 0 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        tree.to_string(),
        "<< /Type /StructElem /S /P /P 5 0 R /Pg 3 0 R /K 0 >>".to_string(),
        "<< /Nums [0 [6 0 R]] >>".to_string(),
    ];
    if let Some(xmp) = &xmp {
        objects.push(format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{xmp}\nendstream",
            xmp.len()
        ));
    }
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
        format!(
            "trailer\n<< /Size {n} /Root 1 0 R /Info << /Title (Report) >> >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    pdf
}

const TAGGED: &str = "/P <</MCID 0>> BDC 0 0 m 10 10 l S EMC";

fn raises(bytes: Vec<u8>, code: UaErrorCode) -> bool {
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    validate_pdf_ua(&doc, PdfUaLevel::Ua1)
        .unwrap()
        .errors
        .iter()
        .any(|e| e.code == code)
}

#[test]
fn test_the_identification_is_required() {
    assert!(raises(document(None, TAGGED, true), UaErrorCode::MissingPdfuaId));
    assert!(raises(document(Some("2"), TAGGED, true), UaErrorCode::InvalidPdfuaId));
}

#[test]
fn test_untagged_content_is_reported() {
    assert!(raises(
        document(Some("1"), "0 0 m 10 10 l S", false),
        UaErrorCode::ContentNotTagged
    ));
}

/// **The control.** An identified, tagged document raises neither.
#[test]
fn test_an_identified_tagged_document_passes_these_rules() {
    for code in [
        UaErrorCode::MissingPdfuaId,
        UaErrorCode::InvalidPdfuaId,
        UaErrorCode::ContentNotTagged,
    ] {
        assert!(!raises(document(Some("1"), TAGGED, true), code), "{code:?}");
    }
}
