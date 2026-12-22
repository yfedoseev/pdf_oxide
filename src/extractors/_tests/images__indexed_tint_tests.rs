use super::*;
use crate::object::Object;

/// A one-page document with nothing on it, for evaluating functions.
fn doc() -> crate::document::PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>",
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
    crate::document::PdfDocument::from_bytes(pdf).unwrap()
}

/// §8.6.6.3-4: a palette over a Separation base holds one tint byte per
/// entry, and the tint transform turns it into the alternate colour.
#[test]
fn indexed_separation_palette_is_tint_transformed() {
    let doc = doc();
    let reals = |v: &[f64]| Object::Array(v.iter().map(|&x| Object::Real(x)).collect());
    let function = Object::Dictionary(std::collections::HashMap::from([
        ("FunctionType".to_string(), Object::Integer(2)),
        ("Domain".to_string(), reals(&[0.0, 1.0])),
        ("C0".to_string(), reals(&[1.0, 1.0, 1.0])),
        ("C1".to_string(), reals(&[1.0, 0.0, 0.0])),
        ("N".to_string(), Object::Integer(1)),
    ]));
    let cs = Object::Array(vec![
        Object::Name("Indexed".into()),
        Object::Array(vec![
            Object::Name("Separation".into()),
            Object::Name("Spot".into()),
            Object::Name("DeviceRGB".into()),
            function,
        ]),
        Object::Integer(1),
        Object::String(vec![0x00, 0xFF]),
    ]);
    let r = resolve_indexed_palette(Some(&doc), &cs).unwrap().unwrap();
    assert_eq!(r.base_fmt, PixelFormat::RGB);
    assert_eq!(r.palette, vec![255, 255, 255, 255, 0, 0]);
}
