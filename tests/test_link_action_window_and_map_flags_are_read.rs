//! A link action's `/IsMap` and `/NewWindow` flags are read.
//!
//! ISO 32000-1 Table 206: a URI action with `/IsMap true` has the mouse
//! position appended to its URI. Table 200: a GoToR action's `/NewWindow`
//! says whether the target opens in a new window. The annotation reader parsed
//! both actions and dropped both keys.

use pdf_oxide::PdfDocument;

fn page_with_links() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R 5 0 R 6 0 R] >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Link /Rect [72 700 200 720] \
         /A << /S /URI /URI (https://example.com/map) /IsMap true >> >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Link /Rect [72 650 200 670] \
         /A << /S /GoToR /F (other.pdf) /D [0 /Fit] /NewWindow true >> >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Link /Rect [72 600 200 620] \
         /A << /S /URI /URI (https://example.com/plain) >> >>"
            .to_string(),
    ];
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

#[test]
fn test_is_map_and_new_window_reach_the_annotation() {
    let doc = PdfDocument::from_bytes(page_with_links()).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots.len(), 3);
    assert!(annots[0].uri_is_map, "URI /IsMap true was dropped");
    assert_eq!(annots[1].new_window, Some(true), "GoToR /NewWindow was dropped");
    // **The control.** A plain URI link is neither.
    assert!(!annots[2].uri_is_map);
    assert_eq!(annots[2].new_window, None);
}
