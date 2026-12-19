//! A text span's colour is resolved by the same colour-space engine the
//! renderer fills with (ISO 32000-1:2008 §8.6), so the colour reported for a
//! span is the colour it is painted in: an ICCBased space through its embedded
//! profile (§8.6.5.5), a Separation alternate through the page's Default*
//! space (§8.6.5.6) and the document's CMYK output intent, a DeviceN of only
//! `/None` colorants like a Separation `/None` (§8.6.6.5), Lab components
//! clipped to the space's range (§8.6.5.4); and a colour the engine can only
//! approximate is not reported as if it were exact.

use pdf_oxide::PdfDocument;

/// A one-page PDF. Object 4 is the content stream, object 5 a Helvetica
/// font, and `extra` are objects 6, 7, … in order. `catalog_extra` goes into
/// the catalog dictionary.
fn build_pdf(content: &str, resources: &str, catalog_extra: &str, extra: &[Vec<u8>]) -> Vec<u8> {
    let mut objects: Vec<Vec<u8>> = vec![
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>").into_bytes(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] \
             /Resources << /Font << /F1 5 0 R >> {resources} >> /Contents 4 0 R >>"
        )
        .into_bytes(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    objects.extend(extra.iter().cloned());
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// A stream object of `dict` entries around `data`.
#[cfg(feature = "icc")]
fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut obj = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    obj.extend_from_slice(data);
    obj.extend_from_slice(b"\nendstream");
    obj
}

/// A v2 LUT8 profile from `space` (`RGB ` or `CMYK`) to Lab whose every input
/// gives Lab(`l_byte`, 0, 0): a neutral grey, so whether it was applied is
/// plain from one colour.
#[cfg(feature = "icc")]
fn constant_grey_profile(space: &[u8; 4], l_byte: u8) -> Vec<u8> {
    let in_chan: u8 = if space == b"CMYK" { 4 } else { 3 };
    let mut lut = 0x6d66_7431u32.to_be_bytes().to_vec(); // 'mft1'
    lut.extend_from_slice(&[0, 0, 0, 0, in_chan, 3, 2, 0]);
    for v in [0x0001_0000i32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x0001_0000] {
        lut.extend_from_slice(&(v as u32).to_be_bytes());
    }
    let identity: Vec<u8> = (0..=255u8).collect();
    for _ in 0..in_chan {
        lut.extend_from_slice(&identity);
    }
    for _ in 0..(1usize << in_chan) {
        lut.extend_from_slice(&[l_byte, 128, 128]);
    }
    for _ in 0..3 {
        lut.extend_from_slice(&identity);
    }
    let mut profile = vec![0u8; 128];
    profile[0..4].copy_from_slice(&(144 + lut.len() as u32).to_be_bytes());
    profile[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes());
    profile[12..16].copy_from_slice(b"prtr");
    profile[16..20].copy_from_slice(space);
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

/// The colour of the span reading "Ink" on page 0.
fn span_rgb(pdf: Vec<u8>) -> (f32, f32, f32) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let span = doc
        .extract_spans(0)
        .unwrap()
        .into_iter()
        .find(|s| s.text.contains("Ink"))
        .expect("the text span");
    (span.color.r, span.color.g, span.color.b)
}

fn text(colour: &str) -> String {
    format!("/CS0 cs {colour} BT /F1 12 Tf 10 50 Td (Ink) Tj ET")
}

#[cfg(feature = "icc")]
fn is_grey((r, g, b): (f32, f32, f32)) -> bool {
    (r - g).abs() < 0.03 && (g - b).abs() < 0.03
}

fn close(a: (f32, f32, f32), b: (f32, f32, f32)) -> bool {
    (a.0 - b.0).abs() < 0.01 && (a.1 - b.1).abs() < 0.01 && (a.2 - b.2).abs() < 0.01
}

/// §8.6.5.5: an ICCBased colour is the colour its embedded profile gives; the
/// `/Alternate` is for a reader that cannot use the profile. Full red through
/// a profile that sends every colour to grey is grey, not red.
#[test]
#[cfg(feature = "icc")]
fn test_an_iccbased_text_colour_goes_through_its_profile() {
    let profile = constant_grey_profile(b"RGB ", 128);
    let rgb = span_rgb(build_pdf(
        &text("1 0 0 sc"),
        "/ColorSpace << /CS0 [/ICCBased 6 0 R] >>",
        "",
        &[stream("/N 3 /Alternate /DeviceRGB", &profile)],
    ));
    assert!(is_grey(rgb), "{rgb:?}");
}

/// A Separation colour whose alternate is DeviceCMYK is that CMYK colour, and
/// a document with a CMYK output intent gives its CMYK colours through it — as
/// a bare `k` colour already is. The output intent here sends every CMYK
/// colour to grey.
#[test]
#[cfg(feature = "icc")]
fn test_a_separation_text_colour_with_a_cmyk_alternate_goes_through_the_output_intent() {
    let profile = constant_grey_profile(b"CMYK", 135);
    let rgb = span_rgb(build_pdf(
        &text("1 scn"),
        "/ColorSpace << /CS0 [/Separation /Spot /DeviceCMYK \
         << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 1 1 0] /N 1 >>] >>",
        "/OutputIntents [<< /Type /OutputIntent /S /GTS_PDFX /DestOutputProfile 6 0 R >>]",
        &[stream("/N 4", &profile)],
    ));
    assert!(is_grey(rgb), "{rgb:?}");
}

/// §8.6.5.6: a device space named as a Separation's alternate is replaced by
/// the page's Default* space for that family, as everywhere a device space is
/// selected. The DefaultRGB here is a profile that sends every colour to grey.
#[test]
#[cfg(feature = "icc")]
fn test_a_separation_text_colour_takes_the_pages_default_space_for_its_alternate() {
    let profile = constant_grey_profile(b"RGB ", 128);
    let rgb = span_rgb(build_pdf(
        &text("1 scn"),
        "/ColorSpace << /DefaultRGB [/ICCBased 6 0 R] /CS0 [/Separation /Spot /DeviceRGB \
         << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [1 0 0] /N 1 >>] >>",
        "",
        &[stream("/N 3", &profile)],
    ));
    assert!(is_grey(rgb), "{rgb:?}");
}

/// §8.6.6.5: a DeviceN space whose colorants are all `/None` discards its
/// output "just the same as a Separation colour space for None"; its tint
/// transform is not run. A span in it reports what a span in a Separation
/// `/None` space does.
#[test]
fn test_a_devicen_of_none_colorants_reports_like_a_separation_none() {
    let function = "<< /FunctionType 2 /Domain [0 1] /C0 [0 1 0] /C1 [0 1 0] /N 1 >>";
    let devicen = span_rgb(build_pdf(
        &text("1 1 scn"),
        &format!("/ColorSpace << /CS0 [/DeviceN [/None /None] /DeviceRGB {function}] >>"),
        "",
        &[],
    ));
    let separation = span_rgb(build_pdf(
        &text("1 scn"),
        &format!("/ColorSpace << /CS0 [/Separation /None /DeviceRGB {function}] >>"),
        "",
        &[],
    ));
    assert_eq!(devicen, separation);
}

/// §8.6.5.4: a Lab component outside the space's `/Range` is adjusted to the
/// nearest value in it, so a* = 150 under the default range reads as 100.
#[test]
fn test_a_lab_text_colour_outside_its_range_is_clipped_to_it() {
    let space = "/ColorSpace << /CS0 [/Lab << /WhitePoint [0.9505 1 1.089] >>] >>";
    let outside = span_rgb(build_pdf(&text("50 150 0 sc"), space, "", &[]));
    let edge = span_rgb(build_pdf(&text("50 100 0 sc"), space, "", &[]));
    assert!(close(outside, edge), "{outside:?} against {edge:?}");
}

/// A tint transform that cannot be evaluated — here a function type §7.10
/// does not define — gives no exact colour. The renderer paints its reported
/// approximation; a reported colour is not a guess, so the span keeps the
/// colour it had (black, the space's initial colour being unknown too) rather
/// than the tint read as a grey.
#[test]
fn test_a_text_colour_with_an_unusable_tint_transform_is_not_guessed() {
    let rgb = span_rgb(build_pdf(
        &text("0.25 scn"),
        "/ColorSpace << /CS0 [/Separation /Spot /DeviceRGB << /FunctionType 9 >>] >>",
        "",
        &[],
    ));
    assert!(close(rgb, (0.0, 0.0, 0.0)), "{rgb:?}");
}

/// §8.6.5.6: bare `rg` and `g` colours are in the page's DefaultRGB and
/// DefaultGray spaces when it declares them, as the renderer paints them.
#[test]
#[cfg(feature = "icc")]
fn test_a_bare_rgb_text_colour_takes_the_pages_default_rgb() {
    let profile = constant_grey_profile(b"RGB ", 128);
    let rgb = span_rgb(build_pdf(
        "1 0 0 rg BT /F1 12 Tf 10 50 Td (Ink) Tj ET",
        "/ColorSpace << /DefaultRGB [/ICCBased 6 0 R] >>",
        "",
        &[stream("/N 3", &profile)],
    ));
    assert!(is_grey(rgb), "{rgb:?}");
}

/// A DefaultGray of another family — here a linear CalGray, gamma 1 — gives a
/// bare `g` colour its own conversion, not the device grey: half the white's
/// luminance is a lighter sRGB grey than 0.5.
#[test]
fn test_a_bare_gray_text_colour_takes_a_calibrated_default_gray() {
    let content = "0.5 g BT /F1 12 Tf 10 50 Td (Ink) Tj ET";
    let plain = span_rgb(build_pdf(content, "", "", &[]));
    let calibrated = span_rgb(build_pdf(
        content,
        "/ColorSpace << /DefaultGray [/CalGray << /WhitePoint [0.9505 1 1.089] /Gamma 1 >>] >>",
        "",
        &[],
    ));
    assert!(close(plain, (0.5, 0.5, 0.5)), "{plain:?}");
    assert!(calibrated.0 > 0.7, "{calibrated:?}");
}
