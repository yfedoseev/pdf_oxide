use super::*;

/// An ExtGState `/Font` names its font by reference (Table 58). A font
/// the resources do not list under a name is parsed once and kept, so a
/// content stream that repeats `gs` does not parse it again each time.
#[test]
fn test_ext_gstate_font_is_parsed_once() {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let doc = crate::document::PdfDocument::from_bytes(pdf).unwrap();
    let mut extractor = TextExtractor::new();
    extractor.set_document(&doc);
    extractor.set_resources(Object::Dictionary(HashMap::new()));
    let font = ObjectRef::new(3, 0);
    let first = extractor.font_name_for_ref(font).expect("the font loads");
    let held = Arc::clone(&extractor.fonts[&first]);
    // Dropping the name forces the lookup to go through the cache again.
    extractor.fonts.clear();
    let second = extractor.font_name_for_ref(font).expect("the font loads");
    assert_eq!(first, "Helvetica");
    assert_eq!(first, second);
    assert!(Arc::ptr_eq(&held, &extractor.fonts[&second]), "parsed once, then shared");
}
