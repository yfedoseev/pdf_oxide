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

/// A document whose objects from 3 on are `bodies`.
fn document_of(bodies: &[String]) -> crate::document::PdfDocument {
    let own = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [] /Count 0 >>".to_string(),
    ];
    let mut pdf = "%PDF-1.4\n".to_string();
    let mut table = "0000000000 65535 f \n".to_string();
    for (index, body) in own.iter().chain(bodies).enumerate() {
        table += &format!("{:010} 00000 n \n", pdf.len());
        pdf += &format!("{} 0 obj\n{body}\nendobj\n", index + 1);
    }
    let size = own.len() + bodies.len() + 1;
    let xref = pdf.len();
    pdf += &format!(
        "xref\n0 {size}\n{table}trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    );
    crate::document::PdfDocument::from_bytes(pdf.into_bytes()).unwrap()
}

/// The object `number` of `doc`, and a reference to it.
fn in_place_and_by_reference(
    doc: &crate::document::PdfDocument,
    number: u32,
) -> [crate::object::Object; 2] {
    let at = crate::object::ObjectRef::new(number, 0);
    [
        doc.load_object(at).unwrap(),
        crate::object::Object::Reference(at),
    ]
}

/// The red, green and blue of `colour`.
fn rgb_of(colour: &super::SpaceColor) -> Option<[f32; 3]> {
    match colour {
        super::SpaceColor::Rgb { r, g, b } => Some([*r, *g, *b]),
        _ => None,
    }
}

/// A shading asks for a colour thousands of times, and a space may name any number of
/// colorants, in place or in an object of its own, itself or through the space it is made
/// of: they are not read for each colour. More than 32 (Annex C) are no space to draw in,
/// and the colour is the grey of its first tint.
#[test]
fn test_the_colorants_of_a_space_are_not_copied_for_each_colour() {
    const COLOURS: usize = 10_000;
    const COLORANTS_NAMED: usize = 50_000;
    let many = "/A ".repeat(COLORANTS_NAMED);
    let none = "/None ".repeat(COLORANTS_NAMED);
    let same = "<< /FunctionType 2 /Domain [0 1] /N 1 >>";
    let doc = document_of(&[
        format!("[{many}]"),
        format!("[/DeviceN [{many}] /DeviceGray {same}]"),
        format!("[/DeviceN [{none}] /DeviceGray {same}]"),
        format!("[/Separation /X 4 0 R {same}]"),
        format!("[/Separation /X [/DeviceN [{many}] /DeviceGray {same}] {same}]"),
        format!("[/DeviceN 3 0 R /DeviceGray {same}]"),
        format!("[/Indexed 4 0 R 1 <{}>]", "00".repeat(1_000_000)),
    ]);
    let spaces = std::collections::HashMap::new();
    let ctx = super::ResolutionContext::new(&doc, &spaces);
    for (number, expected) in [
        (4, 0.75),
        (5, 0.75),
        (6, 0.75),
        (7, 0.75),
        (8, 0.75),
        (9, 0.25),
    ] {
        let [space, _] = in_place_and_by_reference(&doc, number);
        let started = crate::test_clock::thread_cpu();
        for _ in 0..COLOURS {
            let colour = super::resolve_space(&space, &[0.25], &ctx);
            assert_eq!(rgb_of(&colour), Some([expected; 3]), "object {number}");
        }
        let took = crate::test_clock::thread_cpu().saturating_sub(started);
        assert!(took < std::time::Duration::from_secs(3), "object {number}: {took:?}");
    }
}

/// Annex C: a DeviceN space has 32 colorants at most. One of 32 is drawn through its tint
/// transform, which takes the last tint here; one of 33 is the grey of the first.
#[test]
fn test_a_space_of_more_than_32_colorants_is_not_drawn() {
    let space = |colorants: usize| {
        format!("[/DeviceN [{}] /DeviceGray {colorants} 0 R]", "/A ".repeat(colorants))
    };
    let last = |colorants: usize| {
        let (all, pops) = (colorants + 1, "pop ".repeat(colorants));
        let program = format!("{{0 index {all} 1 roll {pops}}}");
        format!(
            "<< /FunctionType 4 /Domain [{}] /Range [0 1] /Length {} >>\nstream\n{program}\nendstream",
            "0 1 ".repeat(colorants),
            program.len()
        )
    };
    let mut bodies = vec!["null".to_string(); 31];
    bodies[0] = space(32);
    bodies[1] = space(33);
    bodies[29] = last(32);
    bodies[30] = last(33);
    let doc = document_of(&bodies);
    let spaces = std::collections::HashMap::new();
    let ctx = super::ResolutionContext::new(&doc, &spaces);
    let colour = |number, colorants: usize| {
        let mut tints = vec![0.25; colorants];
        tints[colorants - 1] = 0.5;
        let [space, _] = in_place_and_by_reference(&doc, number);
        rgb_of(&super::resolve_space(&space, &tints, &ctx))
    };
    assert_eq!(colour(3, 32), Some([0.5; 3]));
    assert_eq!(colour(4, 33), Some([0.75; 3]));
}

/// The palette of an Indexed space may be a stream (§8.6.6.3): it is decoded once for the
/// cache that keeps it, not for each colour, also where it does not read.
#[test]
fn test_a_palette_in_a_stream_is_decoded_once() {
    let doc = document_of(&[
        "<< /Length 6 >>\nstream\n\0\0\0~~~\nendstream".replace('~', "\u{7f}"),
        "<< /Length 3 /Filter /NoSuchFilter >>\nstream\nabc\nendstream".to_string(),
        "[/Indexed /DeviceRGB 1 3 0 R]".to_string(),
        "[/Indexed /DeviceRGB 1 4 0 R]".to_string(),
    ]);
    let spaces = std::collections::HashMap::new();
    let cache = super::TintProgramCache::new();
    let ctx = super::ResolutionContext::new(&doc, &spaces).with_tint_program_cache(Some(&cache));
    super::PALETTES_READ.with(|n| n.set(0));
    for (number, expected) in [(5, 127.0 / 255.0), (6, 1.0)] {
        let [space, _] = in_place_and_by_reference(&doc, number);
        for _ in 0..3 {
            let colour = super::resolve_space(&space, &[1.0], &ctx);
            assert_eq!(rgb_of(&colour), Some([expected; 3]), "object {number}");
        }
    }
    assert_eq!(super::PALETTES_READ.with(std::cell::Cell::get), 2);
}
