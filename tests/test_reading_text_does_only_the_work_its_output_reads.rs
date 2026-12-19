//! `extract_text` must not pay for results it never reads, and skipping them
//! must not change what any surface returns.

use pdf_oxide::PdfDocument;

fn pdf_of_objects(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let size = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for at in &offsets {
        pdf.extend_from_slice(format!("{at:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut o = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    o.extend_from_slice(data);
    o.extend_from_slice(b"\nendstream");
    o
}

/// The smallest CMYK profile the colour engine accepts: one lookup table
/// mapping every colour to one Lab value.
fn cmyk_profile() -> Vec<u8> {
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

fn profile_coloured_paths_page() -> Vec<u8> {
    pdf_of_objects(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /ColorSpace << /CS0 [/ICCBased 5 0 R] >> >> >>"
            .to_vec(),
        stream(
            "",
            b"/CS0 cs 0 0 0 1 scn 72 72 100 100 re f /CS0 CS 1 0 0 0 SCN 72 300 m 300 300 l S",
        ),
        stream("/N 4", &cmyk_profile()),
    ])
}

#[cfg(all(
    feature = "test-support",
    any(feature = "icc-qcms", feature = "icc-lcms2")
))]
#[test]
fn test_reading_a_page_of_profile_coloured_paths_builds_no_colour_transform() {
    let doc = PdfDocument::from_bytes(profile_coloured_paths_page()).expect("open");
    assert_eq!(doc.extract_text(0).expect("text").trim(), "");
    assert_eq!(doc.text_colour_icc_build_count(), 0);
}

#[test]
fn test_paths_read_after_text_keep_the_colours_they_have_when_read_first() {
    let doc = PdfDocument::from_bytes(profile_coloured_paths_page()).expect("open");
    doc.extract_text(0).expect("text");
    let after_text = doc.extract_paths(0).expect("paths");
    let fresh = PdfDocument::from_bytes(profile_coloured_paths_page()).expect("open");
    let direct = fresh.extract_paths(0).expect("paths");
    assert_eq!(after_text.len(), 2);
    assert_eq!(format!("{after_text:?}"), format!("{direct:?}"));
}

/// A tagged ruled page, with a `/ClassMap` the file does not hold.
fn tagged_ruled_page() -> Vec<u8> {
    let content = b"/P << /MCID 0 >> BDC BT /F1 12 Tf 80 660 Td (Inside) Tj ET EMC \
        0.5 w 72 690 m 300 690 l S 72 650 m 300 650 l S \
        72 650 m 72 690 l S 186 650 m 186 690 l S 300 650 m 300 690 l S";
    pdf_of_objects(&[
        b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream("", content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Type /StructTreeRoot /ClassMap 99 0 R /K [7 0 R] >>".to_vec(),
        b"<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K 0 >>".to_vec(),
    ])
}

#[test]
fn test_a_tagged_ruled_page_reads_the_same_on_every_surface_in_any_order() {
    let options = pdf_oxide::converters::ConversionOptions::default();
    let text_first = PdfDocument::from_bytes(tagged_ruled_page()).expect("open");
    let text = text_first.extract_text(0).expect("text");
    let markdown = text_first.to_markdown(0, &options).expect("markdown");
    let tables = text_first.extract_tables(0).expect("tables");
    assert!(text.contains("Inside"), "{text:?}");
    assert!(markdown.contains("Inside"), "{markdown:?}");

    let tables_first = PdfDocument::from_bytes(tagged_ruled_page()).expect("open");
    let first_tables = tables_first.extract_tables(0).expect("tables");
    assert_eq!(format!("{first_tables:?}"), format!("{tables:?}"));
    assert_eq!(tables_first.extract_text(0).expect("text"), text);
    assert_eq!(tables_first.to_markdown(0, &options).expect("markdown"), markdown);
}

/// A page whose only CMYK colour is a stroke colour (`K`, §8.6.8) under an
/// output intent with a CMYK profile (§14.11.5). The text path reads fill
/// colour only (a glyph's colour is its fill unless it is stroked), yet
/// setting the stroke colour converted it to RGB through the output intent,
/// and the first conversion built the profile's colour transform.
#[cfg(all(
    feature = "test-support",
    any(feature = "icc-qcms", feature = "icc-lcms2")
))]
fn stroke_cmyk_under_an_output_intent_page() -> Vec<u8> {
    stroke_cmyk_page(b"BT /F1 12 Tf 72 700 Td (Words in the default fill) Tj ET")
}

/// The same page with its text set as a `TJ` array whose offsets open word
/// spaces.
#[cfg(all(
    feature = "test-support",
    any(feature = "icc-qcms", feature = "icc-lcms2")
))]
fn stroke_cmyk_under_an_output_intent_tj_page() -> Vec<u8> {
    stroke_cmyk_page(
        b"BT /F1 12 Tf 72 700 Td [(Words) -600 (in) -600 (the) -600 (default) -600 (fill)] TJ ET",
    )
}

#[cfg(all(
    feature = "test-support",
    any(feature = "icc-qcms", feature = "icc-lcms2")
))]
fn stroke_cmyk_page(text: &[u8]) -> Vec<u8> {
    let mut content = b"0 0 0 1 K 72 300 m 300 300 l S ".to_vec();
    content.extend_from_slice(text);
    pdf_of_objects(&[
        b"<< /Type /Catalog /Pages 2 0 R /OutputIntents [<< /Type /OutputIntent \
          /S /GTS_PDFX /DestOutputProfile 6 0 R >>] >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream("", &content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        stream("/N 4", &cmyk_profile()),
    ])
}

#[cfg(all(
    feature = "test-support",
    any(feature = "icc-qcms", feature = "icc-lcms2")
))]
#[test]
fn test_a_stroke_colour_under_an_output_intent_builds_no_colour_transform_for_text() {
    for page in [
        stroke_cmyk_under_an_output_intent_page(),
        stroke_cmyk_under_an_output_intent_tj_page(),
    ] {
        let doc = PdfDocument::from_bytes(page).expect("open");
        assert!(doc
            .extract_text(0)
            .expect("text")
            .contains("Words in the default fill"));
        assert_eq!(doc.text_colour_icc_build_count(), 0, "colour transforms built for text");
    }
}
