thread_local! {
    /// How many embedded profiles this thread has decoded and parsed.
    pub(super) static PROFILE_PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A CMYK output profile whose `A2B0` 8-bit LUT maps every colour to
/// one neutral grey (ICC.1:2004-10 §10.8).
#[cfg(any(feature = "icc-qcms", feature = "icc-lcms2"))]
pub(crate) fn constant_cmyk_profile() -> Vec<u8> {
    let mut lut = b"mft1\0\0\0\0\x04\x03\x02\0".to_vec();
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x0001_0000] {
        lut.extend_from_slice(&v.to_be_bytes());
    }
    for _ in 0..4 {
        lut.extend(0..=255u8);
    }
    for _ in 0..16 {
        lut.extend_from_slice(&[135, 128, 128]);
    }
    for _ in 0..3 {
        lut.extend(0..=255u8);
    }
    let mut profile = vec![0u8; 128];
    let total = 128 + 4 + 12 + lut.len() as u32;
    profile[0..4].copy_from_slice(&total.to_be_bytes());
    profile[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes());
    profile[12..16].copy_from_slice(b"prtr");
    profile[16..20].copy_from_slice(b"CMYK");
    profile[20..24].copy_from_slice(b"Lab ");
    profile[36..40].copy_from_slice(b"acsp");
    profile[68..72].copy_from_slice(&0x0000_F6D6u32.to_be_bytes());
    profile[72..76].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    profile[76..80].copy_from_slice(&0x0000_D32Du32.to_be_bytes());
    profile.extend_from_slice(&1u32.to_be_bytes());
    profile.extend_from_slice(b"A2B0");
    profile.extend_from_slice(&144u32.to_be_bytes());
    profile.extend_from_slice(&(lut.len() as u32).to_be_bytes());
    profile.extend_from_slice(&lut);
    profile
}

/// An ICCBased space whose profile stream is held directly, not by a
/// reference, has its profile decoded and parsed once for the cache that
/// converts its colours, as a referenced one has.
#[cfg(any(feature = "icc-qcms", feature = "icc-lcms2"))]
#[test]
fn test_a_directly_held_profile_is_parsed_once_per_cache() {
    use crate::object::Object;
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let catalog = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let pages = pdf.len();
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!(
            "xref\n0 3\n0000000000 65535 f \n{catalog:010} 00000 n \n{pages:010} 00000 n \n\
                 trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    let doc = crate::document::PdfDocument::from_bytes(pdf).unwrap();
    let mut dict = std::collections::HashMap::new();
    dict.insert("N".to_string(), Object::Integer(4));
    let space = Object::Array(vec![
        Object::Name("ICCBased".to_string()),
        Object::Stream {
            dict,
            data: constant_cmyk_profile().into(),
        },
    ]);
    let spaces = std::collections::HashMap::new();
    let cache = super::IccTransformCache::new();
    let ctx = super::ResolutionContext::new(&doc, &spaces).with_icc_transform_cache(Some(&cache));
    PROFILE_PARSES.with(|n| n.set(0));
    let first = super::resolve_space(&space, &[0.1, 0.2, 0.3, 0.4], &ctx);
    let second = super::resolve_space(&space, &[0.5, 0.0, 0.0, 0.2], &ctx);
    assert!(matches!(first, super::SpaceColor::IccCmyk { .. }), "{first:?}");
    assert!(matches!(second, super::SpaceColor::IccCmyk { .. }), "{second:?}");
    assert_eq!(PROFILE_PARSES.with(std::cell::Cell::get), 1);
}
