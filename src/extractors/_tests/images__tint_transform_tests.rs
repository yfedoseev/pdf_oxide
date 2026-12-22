use super::*;
use crate::object::Object;
use std::collections::HashMap;

fn doc() -> crate::document::PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 3\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    crate::document::PdfDocument::from_bytes(pdf).unwrap()
}

fn nums(v: &[f64]) -> Object {
    Object::Array(v.iter().map(|&x| Object::Real(x)).collect())
}

fn dict(entries: Vec<(&str, Object)>) -> HashMap<String, Object> {
    entries
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect()
}

fn space(inks: usize, alternate: &str, function: Object) -> Object {
    let head = if inks == 1 {
        vec![
            Object::Name("Separation".into()),
            Object::Name("Spot".into()),
        ]
    } else {
        vec![
            Object::Name("DeviceN".into()),
            Object::Array((0..inks).map(|i| Object::Name(format!("Ink{i}"))).collect()),
        ]
    };
    Object::Array([head, vec![Object::Name(alternate.into()), function]].concat())
}

fn type0(domain: &[f64], size: &[i64], outputs: usize, table: &[u8]) -> Object {
    Object::Stream {
        dict: dict(vec![
            ("FunctionType", Object::Integer(0)),
            ("Domain", nums(domain)),
            ("Range", nums(&[0.0, 1.0].repeat(outputs))),
            ("Size", Object::Array(size.iter().map(|&s| Object::Integer(s)).collect())),
            ("BitsPerSample", Object::Integer(8)),
        ]),
        data: bytes::Bytes::copy_from_slice(table),
    }
}

fn eval(cs: Object, inks: &[u8]) -> Option<Vec<u8>> {
    let doc = doc();
    let tint = resolve_tint_transform(Some(&doc), &cs)?;
    tint.evaluate(inks)
}

/// An ICC profile held at a reference, as a document stores it: the
/// profile's `/N` is in the stream's dictionary, and the alternate
/// `[/ICCBased 3 0 R]` names it only by reference.
fn doc_with_cmyk_profile() -> crate::document::PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        "<< /N 4 /Length 0 >>\nstream\n\nendstream",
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

/// A one-ink space whose alternate is a four-component ICC profile held
/// at a reference: the transform puts the tint on the fourth (black)
/// component, and each sample becomes four, the profile's count, not the
/// three an unread profile is taken for (which painted every tint as
/// the RGB black of its first three zeros).
#[test]
fn test_a_tint_transform_into_a_referenced_icc_profile_takes_the_profiles_components() {
    let doc = doc_with_cmyk_profile();
    let f = Object::Stream {
        dict: dict(vec![
            ("FunctionType", Object::Integer(4)),
            ("Domain", nums(&[0.0, 1.0])),
            ("Range", nums(&[0.0, 1.0].repeat(4))),
        ]),
        data: bytes::Bytes::from_static(b"{ 0 0 0 4 -1 roll }"),
    };
    let cs = Object::Array(vec![
        Object::Name("DeviceN".into()),
        Object::Array(vec![Object::Name("Black".into())]),
        Object::Array(vec![
            Object::Name("ICCBased".into()),
            Object::Reference(crate::object::ObjectRef::new(3, 0)),
        ]),
        f,
    ]);
    let tint = resolve_tint_transform(Some(&doc), &cs).expect("a tint transform");
    assert_eq!(tint.alternate, ColorSpace::ICCBased(4));
    assert_eq!(tint.alternate_format, PixelFormat::CMYK);
    assert_eq!(tint.evaluate(&[64]), Some(vec![0, 0, 0, 64]));
}

#[test]
fn test_sampled_tint_transform() {
    let cs = space(1, "DeviceRGB", type0(&[0.0, 1.0], &[2], 3, &[255, 255, 255, 0, 0, 255]));
    assert_eq!(eval(cs.clone(), &[0]), Some(vec![255, 255, 255]));
    assert_eq!(eval(cs.clone(), &[255]), Some(vec![0, 0, 255]));
    assert_eq!(eval(cs, &[51]), Some(vec![204, 204, 255]), "interpolated at 0.2");
}

#[test]
fn test_exponential_tint_transform() {
    let f = Object::Dictionary(dict(vec![
        ("FunctionType", Object::Integer(2)),
        ("Domain", nums(&[0.0, 1.0])),
        ("C0", nums(&[0.0, 0.0, 0.0, 0.0])),
        ("C1", nums(&[0.0, 1.0, 1.0, 0.0])),
        ("N", Object::Integer(1)),
    ]));
    assert_eq!(eval(space(1, "DeviceCMYK", f), &[255]), Some(vec![0, 255, 255, 0]));
}

#[test]
fn test_stitching_tint_transform() {
    let piece = |c0: &[f64], c1: &[f64]| {
        Object::Dictionary(dict(vec![
            ("FunctionType", Object::Integer(2)),
            ("Domain", nums(&[0.0, 1.0])),
            ("C0", nums(c0)),
            ("C1", nums(c1)),
            ("N", Object::Integer(1)),
        ]))
    };
    let f = Object::Dictionary(dict(vec![
        ("FunctionType", Object::Integer(3)),
        ("Domain", nums(&[0.0, 1.0])),
        ("Bounds", nums(&[0.5])),
        ("Encode", nums(&[0.0, 1.0, 0.0, 1.0])),
        ("Functions", Object::Array(vec![piece(&[1.0], &[0.5]), piece(&[0.5], &[0.0])])),
    ]));
    let cs = space(1, "DeviceGray", f);
    assert_eq!(eval(cs.clone(), &[0]), Some(vec![255]));
    assert_eq!(eval(cs, &[255]), Some(vec![0]));
}

#[test]
fn test_calculator_tint_transform() {
    let f = Object::Stream {
        dict: dict(vec![
            ("FunctionType", Object::Integer(4)),
            ("Domain", nums(&[0.0, 1.0])),
            ("Range", nums(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0])),
        ]),
        data: bytes::Bytes::from_static(b"{ 1 exch sub dup dup }"),
    };
    assert_eq!(eval(space(1, "DeviceRGB", f), &[255]), Some(vec![0, 0, 0]));
}

/// A sampled transform of three inks: 2×2×2 corners, the first output
/// the first ink, the second the third ink.
#[test]
fn test_three_ink_sampled_tint_transform() {
    let mut table = Vec::new();
    for c in 0..8u8 {
        let (a, _b, c3) = (c & 1, (c >> 1) & 1, (c >> 2) & 1);
        table.extend_from_slice(&[a * 255, c3 * 255]);
    }
    let f = type0(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0], &[2, 2, 2], 2, &table);
    let doc = doc();
    // Two outputs for an RGB alternate is malformed: the transform is not
    // applied, and nothing is invented.
    assert!(resolve_tint_transform(Some(&doc), &space(3, "DeviceRGB", f.clone())).is_none());
    let prepared = crate::functions::pdf_function::prepare_function(&f, &doc);
    let values =
        crate::functions::pdf_function::eval_pdf_function(&f, &doc, &[1.0, 0.0, 1.0], &prepared);
    assert_eq!(values, Some(vec![1.0, 1.0]));
}

/// An exponential transform carries no /Range, and its outputs are as
/// many as its /C0 has: four, into an RGB alternate of three. Cut to
/// three, the CMYK values would be painted as RGB; nothing is painted.
#[test]
fn test_a_transform_without_a_range_giving_more_values_than_its_space_takes_is_not_cut_short() {
    let f = Object::Dictionary(dict(vec![
        ("FunctionType", Object::Integer(2)),
        ("Domain", nums(&[0.0, 1.0])),
        ("C0", nums(&[0.0, 0.0, 0.0, 0.0])),
        ("C1", nums(&[0.0, 0.0, 0.0, 1.0])),
        ("N", Object::Integer(1)),
    ]));
    assert_eq!(eval(space(1, "DeviceRGB", f), &[128]), None);
}

/// A transform whose /Domain does not give one input per ink is
/// malformed, and the image is left as it is.
#[test]
fn test_domain_that_does_not_match_the_inks_is_refused() {
    let cs = space(2, "DeviceRGB", type0(&[0.0, 1.0], &[2], 3, &[0; 6]));
    let doc = doc();
    assert!(resolve_tint_transform(Some(&doc), &cs).is_none());
}
