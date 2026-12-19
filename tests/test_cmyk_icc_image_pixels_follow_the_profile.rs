//! An image in a CMYK ICCBased space (ISO 32000-1:2008 §8.6.5.5) is read
//! into sRGB through its embedded profile: every pixel comes out within one
//! 8-bit level of the colour management module's own conversion of it.
#![cfg(all(feature = "icc-qcms", not(feature = "icc-lcms2")))]

use pdf_oxide::PdfDocument;

/// A CMYK printer profile whose `A2B0` is a 16-bit lookup table of three
/// points per side mapping inks to L*a*b*: each ink darkens and tints. Its
/// output is in the legacy 16-bit L*a*b* encoding (L* 100 at 0xFF00) when
/// `legacy`, as ICC.1 writes a 16-bit L*a*b* table, or across the full
/// 16-bit range for a CMM that does not read the legacy encoding.
fn cmyk_profile(legacy: bool) -> Vec<u8> {
    let put = |out: &mut Vec<u8>, v: f32| {
        out.extend_from_slice(&((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_be_bytes())
    };
    let mut lut = b"mft2\0\0\0\0\x04\x03\x03\0".to_vec();
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x0001_0000] {
        lut.extend_from_slice(&v.to_be_bytes());
    }
    lut.extend_from_slice(&2u16.to_be_bytes());
    lut.extend_from_slice(&2u16.to_be_bytes());
    for _ in 0..4 {
        put(&mut lut, 0.0);
        put(&mut lut, 1.0);
    }
    for n in 0..81usize {
        let [c, m, y, k] = [n / 27, n / 9 % 3, n / 3 % 3, n % 3].map(|i| i as f32 / 2.0);
        let l = (1.0 - 0.5 * c - 0.55 * m - 0.1 * y) * (1.0 - 0.85 * k);
        let a = -0.3 * c + 0.5 * m - 0.05 * y;
        let b = -0.4 * c - 0.05 * m + 0.7 * y;
        for v in [l, (a * 100.0 + 128.0) / 255.0, (b * 100.0 + 128.0) / 255.0] {
            put(&mut lut, v);
        }
    }
    let top = if legacy { 65280.0 / 65535.0 } else { 1.0 };
    for _ in 0..3 {
        put(&mut lut, 0.0);
        put(&mut lut, top);
    }
    let mut profile = vec![0u8; 128];
    let total = 128 + 4 + 12 + lut.len() as u32;
    profile[0..4].copy_from_slice(&total.to_be_bytes());
    profile[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes());
    profile[12..16].copy_from_slice(b"prtr");
    profile[16..20].copy_from_slice(b"CMYK");
    profile[20..24].copy_from_slice(b"Lab ");
    profile[36..40].copy_from_slice(b"acsp");
    profile.extend_from_slice(&1u32.to_be_bytes());
    profile.extend_from_slice(b"A2B0");
    profile.extend_from_slice(&144u32.to_be_bytes());
    profile.extend_from_slice(&(lut.len() as u32).to_be_bytes());
    profile.extend_from_slice(&lut);
    profile
}

/// The pixels of a `side` × `side` CMYK image: every ink ramps across it,
/// with runs of one colour along each row.
fn pixels(side: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for row in 0..side {
        for col in 0..side {
            let ramp = |v: usize| (v * 255 / (side - 1)) as u8;
            out.extend_from_slice(&[
                ramp(col),
                ramp(row),
                ramp((col / 4) * 4),
                ramp(side - 1 - row),
            ]);
        }
    }
    out
}

fn document(profile: &[u8], image: &[u8], side: usize) -> Vec<u8> {
    let content = b"q 200 0 0 200 0 0 cm /Im0 Do Q".to_vec();
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
          /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_vec(),
    ];
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(&content);
    stream.extend_from_slice(b"\nendstream");
    objects.push(stream);
    let mut img = format!(
        "<< /Type /XObject /Subtype /Image /Width {side} /Height {side} /BitsPerComponent 8 \
         /ColorSpace [/ICCBased 6 0 R] /Length {} >>\nstream\n",
        image.len()
    )
    .into_bytes();
    img.extend_from_slice(image);
    img.extend_from_slice(b"\nendstream");
    objects.push(img);
    let mut icc = format!("<< /N 4 /Length {} >>\nstream\n", profile.len()).into_bytes();
    icc.extend_from_slice(profile);
    icc.extend_from_slice(b"\nendstream");
    objects.push(icc);
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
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

/// Every pixel of the extracted image is within one level of the CMM's
/// conversion of the same CMYK pixel, and nearly all are equal.
#[test]
fn test_a_cmyk_icc_images_pixels_are_the_profiles_colours() {
    let side = 64;
    let (profile, image) = (cmyk_profile(true), pixels(side));
    let doc = PdfDocument::from_bytes(document(&profile, &image, side)).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(images.len(), 1);
    let got = images[0].to_dynamic_image().unwrap().to_rgb8();
    assert_eq!((got.width(), got.height()), (side as u32, side as u32));
    let src = qcms::Profile::new_from_slice(&cmyk_profile(false), false).unwrap();
    let dst = qcms::Profile::new_sRGB();
    let cmm = qcms::Transform::new_to(
        &src,
        &dst,
        qcms::DataType::CMYK,
        qcms::DataType::RGB8,
        qcms::Intent::RelativeColorimetric,
    )
    .unwrap();
    let mut want = vec![0u8; side * side * 3];
    cmm.convert(&image, &mut want);
    let mut off = 0;
    for (i, (g, w)) in got.as_raw().iter().zip(&want).enumerate() {
        let d = (i16::from(*g) - i16::from(*w)).abs();
        assert!(d <= 1, "channel {i}: {g} against the CMM's {w}");
        off += usize::from(d == 1);
    }
    assert!(off * 100 <= want.len() * 3, "{off} of {} channels one level off", want.len());
}
