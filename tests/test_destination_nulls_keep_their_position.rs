//! An explicit destination's null parameters keep their place.
//!
//! ISO 32000-1 Table 151: in `[page /XYZ left top zoom]` a null means "leave
//! the current value unchanged". The parser kept only the numbers, so
//! `[page /XYZ null null 2]` came out as one parameter, `2`, and a consumer
//! read it as `left` rather than the zoom it is.

use pdf_oxide::annotations::LinkDestination;
use pdf_oxide::PdfDocument;

fn page_with_link(dest: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R] >>".to_string(),
        format!("<< /Type /Annot /Subtype /Link /Rect [72 700 200 720] /Dest {dest} >>"),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_null_left_and_top_stay_in_place_before_the_zoom() {
    let doc = PdfDocument::from_bytes(page_with_link("[3 0 R /XYZ null null 2]")).unwrap();
    let annot = doc.get_annotations(0).unwrap().remove(0);
    match annot.destination {
        Some(LinkDestination::Explicit {
            fit_type, params, ..
        }) => {
            assert_eq!(fit_type, "XYZ");
            assert_eq!(params, vec![None, None, Some(2.0)]);
        },
        other => panic!("no explicit destination: {other:?}"),
    }
}
