//! Text colours in an ICCBased space (ISO 32000-1:2008 §8.6.5.5) are
//! converted through the embedded profile, and the profile's transform is
//! built once for the document: every page, pass and colour plan that uses
//! the profile shares it. Setting the space (`cs`) gives it its initial
//! colour (§8.6.8); a page that sets the space again and again converts that
//! colour once, not once per operator.
#![cfg(all(
    feature = "test-support",
    any(feature = "icc-qcms", feature = "icc-lcms2")
))]

use pdf_oxide::PdfDocument;

/// A CMYK output profile whose one tag, `A2B0`, is an 8-bit LUT mapping
/// every colour to the neutral grey of lightness `l_byte` (ICC.1:2004-10
/// §10.8): a 2-point grid, identity input and output tables.
fn constant_cmyk_profile(l_byte: u8) -> Vec<u8> {
    let mut lut = Vec::new();
    lut.extend_from_slice(b"mft1");
    lut.extend_from_slice(&[0; 4]);
    lut.extend_from_slice(&[4, 3, 2, 0]);
    // The 3×3 matrix, identity (read only for RGB input).
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x0001_0000] {
        lut.extend_from_slice(&v.to_be_bytes());
    }
    for _ in 0..4 {
        lut.extend((0..=255u8).collect::<Vec<_>>());
    }
    for _ in 0..16 {
        lut.extend_from_slice(&[l_byte, 128, 128]);
    }
    for _ in 0..3 {
        lut.extend((0..=255u8).collect::<Vec<_>>());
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

/// A document of `pages` pages, each drawing `content` with the colour
/// space `/CS0`, one ICCBased space every page shares.
fn document(pages: usize, content: &str) -> Vec<u8> {
    let profile = constant_cmyk_profile(135);
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        format!(
            "<< /Type /Pages /Kids [{}] /Count {pages} >>",
            (0..pages)
                .map(|p| format!("{} 0 R", 6 + p))
                .collect::<Vec<_>>()
                .join(" ")
        )
        .into_bytes(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    let mut icc = format!("<< /N 4 /Length {} >>\nstream\n", profile.len()).into_bytes();
    icc.extend_from_slice(&profile);
    icc.extend_from_slice(b"\nendstream");
    objects.push(icc);
    for _ in 0..pages {
        objects.push(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 3 0 R \
              /Resources << /Font << /F1 4 0 R >> /ColorSpace << /CS0 [/ICCBased 5 0 R] >> >> >>"
                .to_vec(),
        );
    }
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

/// Six pages share one ICCBased space: extracting the text of every page,
/// as plain text and as Markdown, builds the profile's transform once.
#[test]
fn test_pages_sharing_one_icc_space_build_one_transform() {
    let content = "/CS0 cs 0.2 0.3 0.4 0.1 scn BT /F1 12 Tf 20 100 Td (Lantern) Tj ET";
    let doc = PdfDocument::from_bytes(document(6, content)).unwrap();
    for page in 0..6 {
        assert!(doc.extract_text(page).unwrap().contains("Lantern"));
        let _ = doc
            .to_markdown(page, &pdf_oxide::converters::ConversionOptions::default())
            .unwrap();
    }
    assert_eq!(doc.text_colour_icc_build_count(), 1);
}

/// A page that sets the ICCBased space forty times before it shows text in
/// the space's initial colour asks the CMM for that colour once per walk
/// of the page, not once per `cs`.
#[test]
fn test_an_icc_space_set_again_and_again_converts_its_initial_colour_once() {
    let content = format!("{}BT /F1 12 Tf 20 100 Td (Lantern) Tj ET", "/CS0 cs\n".repeat(40));
    let doc = PdfDocument::from_bytes(document(1, &content)).unwrap();
    assert!(doc.extract_text(0).unwrap().contains("Lantern"));
    let lookups = doc.text_colour_icc_lookup_count();
    assert!(lookups >= 1, "the text colour is converted through the profile");
    assert!(lookups <= 2, "{lookups} conversions for one initial colour");
}

/// A page showing text in two colours of a CMYK ICCBased space evaluates
/// the profile only at the grid colours around those two and the space's
/// initial colour — eight at most for each — not at every colour of a full
/// interpolation table built in advance.
#[cfg(all(feature = "icc-qcms", not(feature = "icc-lcms2")))]
#[test]
fn test_text_colours_of_a_cmyk_icc_space_evaluate_only_the_colours_they_need() {
    let content = "/CS0 cs 0.2 0.3 0.4 0.1 scn BT /F1 12 Tf 20 100 Td (Lantern) Tj ET \
                   /CS0 cs 0.7 0.1 0.0 0.5 scn BT /F1 12 Tf 20 60 Td (Harbour) Tj ET";
    let doc = PdfDocument::from_bytes(document(1, content)).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Lantern") && text.contains("Harbour"), "{text}");
    let evaluations = doc
        .text_colour_icc_cmyk_profile_evaluations()
        .expect("the CMM tells");
    assert!((1..=24).contains(&evaluations), "{evaluations} profile evaluations");
}
