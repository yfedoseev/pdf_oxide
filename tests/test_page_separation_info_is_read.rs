//! A preseparated page's separation dictionary is readable.
//!
//! ISO 32000-1 §14.11.4, Table 364: each page of a preseparated document
//! carries a `/SeparationInfo` dictionary naming the pages that are the
//! separations of the same document page, the device colorant this one is
//! rendered with, and optionally its colour space. It was never read, so a
//! preseparated document could not be recognised as one.

use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] \
         /SeparationInfo << /Pages [3 0 R 4 0 R] /DeviceColorant /Cyan \
         /ColorSpace [/Separation /Cyan /DeviceCMYK \
           << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [1 0 0 0] /N 1 >>] >> >>"
            .to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] \
         /SeparationInfo << /Pages [3 0 R 4 0 R] /DeviceColorant (PANTONE 35 CV) >> >>"
            .to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>".to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_separation_plates_name_their_pages_and_colorant() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();

    let cyan = doc
        .separation_info(0)
        .unwrap()
        .expect("plate 1 has no separation info");
    assert_eq!(cyan.pages, vec![0, 1]);
    assert_eq!(cyan.device_colorant, "Cyan");
    let Some(Object::Array(space)) = &cyan.color_space else {
        panic!("the colour space was not read: {:?}", cyan.color_space);
    };
    assert_eq!(space[0], Object::Name("Separation".to_string()));

    let spot = doc
        .separation_info(1)
        .unwrap()
        .expect("plate 2 has no separation info");
    assert_eq!(spot.pages, vec![0, 1]);
    assert_eq!(spot.device_colorant, "PANTONE 35 CV");
    assert_eq!(spot.color_space, None);

    // **The control.** A composite page is not a plate.
    assert_eq!(doc.separation_info(2).unwrap(), None);
}
