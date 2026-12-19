//! An annotation action that does not parse is dropped with a warning.
//!
//! ISO 32000-1:2008 §12.6.2, Table 193: `/S` is required in every action
//! dictionary, and each type's table marks the entries it requires (Table 206:
//! a URI action's `/URI`; Table 199: a GoTo action's `/D`). A reader may
//! ignore an action it cannot use, but the reader turned the parse error into
//! "no action" silently: a link whose action was lost looked like a link that
//! never had one.
//!
//! The page: three links — `/A << /S /URI >>` (no `/URI`), `/A << /S /GoTo >>`
//! (no `/D`), and a valid URI action.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let link = |a: &str, x: u32| {
        format!("<< /Type /Annot /Subtype /Link /Rect [{x} 700 {} 720] /A {a} >>", x + 50)
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R 5 0 R 6 0 R] >>"
            .to_string(),
        link("<< /S /URI >>", 50),
        link("<< /S /GoTo >>", 150),
        link("<< /S /URI /URI (http://example.com) >>", 250),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut off = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        off.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for o in &off {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_an_action_that_does_not_parse_is_reported() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots.len(), 3);
    let with_action = annots.iter().filter(|a| a.action.is_some()).count();
    assert_eq!(with_action, 1, "only the valid link keeps its action");
    let reported: Vec<String> = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.spec_section == Some("12.6.2"))
        .map(|w| w.message)
        .collect();
    assert_eq!(reported.len(), 2, "{reported:?}");
    assert!(reported.iter().any(|m| m.contains("/URI")), "{reported:?}");
    assert!(reported.iter().any(|m| m.contains("/D")), "{reported:?}");
}
