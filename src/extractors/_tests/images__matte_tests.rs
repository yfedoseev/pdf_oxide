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

/// A 1 x 1 image in `[/Separation /Spot /DeviceRGB f]`, tint 0 white and
/// tint 1 red, holding the one tint sample given.
fn separation_image(tint: u8) -> Object {
    let mut f = HashMap::new();
    f.insert("FunctionType".to_string(), Object::Integer(2));
    f.insert("Domain".to_string(), nums(&[0.0, 1.0]));
    f.insert("C0".to_string(), nums(&[1.0, 1.0, 1.0]));
    f.insert("C1".to_string(), nums(&[1.0, 0.0, 0.0]));
    f.insert("N".to_string(), Object::Integer(1));
    let space = Object::Array(vec![
        Object::Name("Separation".into()),
        Object::Name("Spot".into()),
        Object::Name("DeviceRGB".into()),
        Object::Dictionary(f),
    ]);
    let mut d = HashMap::new();
    d.insert("Type".to_string(), Object::Name("XObject".into()));
    d.insert("Subtype".to_string(), Object::Name("Image".into()));
    d.insert("Width".to_string(), Object::Integer(1));
    d.insert("Height".to_string(), Object::Integer(1));
    d.insert("BitsPerComponent".to_string(), Object::Integer(8));
    d.insert("ColorSpace".to_string(), space);
    Object::Stream {
        dict: d,
        data: bytes::Bytes::copy_from_slice(&[tint]),
    }
}

#[test]
fn test_unblend_matte_samples_works_on_each_component_of_the_image_space() {
    // One ink at α 128/255 pre-blended over full ink: stored 127 is tint 0.
    let mut tint = [127u8];
    assert!(unblend_matte_samples(&mut tint, 1, &[128], &[1.0]));
    assert_eq!(tint[0], 0);
    // Four CMYK components over a black-ink matte, α 0.5: C 0.2 stored as
    // 0.1, K 0.5 stored as 0.75.
    let mut cmyk = [26u8, 0, 0, 191];
    assert!(unblend_matte_samples(&mut cmyk, 4, &[128], &[0.0, 0.0, 0.0, 1.0]));
    assert!(cmyk[0].abs_diff(51) <= 1, "{cmyk:?}");
    assert!(cmyk[3].abs_diff(128) <= 1, "{cmyk:?}");
    // A pixel the mask hides entirely is left alone.
    let mut hidden = [200u8];
    assert!(unblend_matte_samples(&mut hidden, 1, &[0], &[1.0]));
    assert_eq!(hidden[0], 200);
    // A matte of another component count is refused, the samples untouched.
    let mut rgb = [10u8, 20, 30];
    assert!(!unblend_matte_samples(&mut rgb, 3, &[128], &[1.0]));
    assert_eq!(rgb, [10, 20, 30]);
}

#[test]
fn test_a_separation_image_is_unblended_before_its_tint_transform() {
    let doc = doc();
    let image = separation_image(127);
    let mask = [128u8];
    let mut unblend = MatteUnblend {
        mask: &mask,
        mask_size: (1, 1),
        matte: &[1.0],
        applied: false,
    };
    let img =
        extract_image_unblending_matte(Some(&doc), &image, None, None, None, &mut unblend).unwrap();
    assert!(unblend.applied);
    let rgb = img.to_dynamic_image().unwrap().to_rgb8();
    let px = rgb.get_pixel(0, 0).0;
    // Tint 0 is white; un-blending the converted RGB instead gives pink.
    assert!(px.iter().all(|&c| c >= 250), "got {px:?}, expected white");
}

#[test]
fn test_a_matte_is_undone_only_on_decoded_one_byte_samples() {
    // Unpacked: /Decode folded in.
    assert!(samples_are_decoded_bytes(false, true, false, true));
    // 8-bit with the default /Decode, never unpacked.
    assert!(samples_are_decoded_bytes(false, false, true, false));
    // 8-bit whose non-default /Decode the unpack refused: raw values.
    assert!(!samples_are_decoded_bytes(false, false, true, true));
    // Sub-byte samples left packed, and a buffer kept raw.
    assert!(!samples_are_decoded_bytes(false, false, false, false));
    assert!(!samples_are_decoded_bytes(true, true, true, false));
}

#[test]
fn test_a_mask_of_another_size_leaves_the_matte_to_the_caller() {
    let doc = doc();
    let image = separation_image(127);
    let mask = [128u8, 128];
    let mut unblend = MatteUnblend {
        mask: &mask,
        mask_size: (2, 1),
        matte: &[1.0],
        applied: false,
    };
    extract_image_unblending_matte(Some(&doc), &image, None, None, None, &mut unblend).unwrap();
    assert!(!unblend.applied);
}
