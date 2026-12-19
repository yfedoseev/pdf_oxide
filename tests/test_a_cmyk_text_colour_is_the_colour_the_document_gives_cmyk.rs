//! A DeviceCMYK colour is reported as the colour the document says its CMYK
//! means, the same one the renderer paints: through the page's
//! `/DefaultCMYK` (ISO 32000-1:2008 §8.6.5.6) when it declares one, else the
//! document's CMYK output intent (§14.11.5), else the process-ink model. A
//! span's colour no longer differs from the page it is drawn on.
#![cfg(feature = "icc")]

use pdf_oxide::PdfDocument;

/// A one-page PDF with a CMYK output intent (object 5, `icc_profile`).
fn build_pdf_with_output_intent(
    content: &str,
    resources_inner: &str,
    icc_profile: &[u8],
    extra_objs: &[&[u8]],
) -> Vec<u8> {
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(b"%PDF-1.4\n");

    let cat_off = buf.len();
    buf.extend_from_slice(
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R /OutputIntents [<< /Type /OutputIntent /S /GTS_PDFX /OutputCondition (Synthetic Non-Linear CMYK) /DestOutputProfile 5 0 R >>] >>\nendobj\n",
    );

    let pages_off = buf.len();
    buf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

    let page_off = buf.len();
    let page = format!(
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << {} >> /Contents 4 0 R >>\nendobj\n",
        resources_inner
    );
    buf.extend_from_slice(page.as_bytes());

    let stream_off = buf.len();
    let stream_hdr = format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len());
    buf.extend_from_slice(stream_hdr.as_bytes());
    buf.extend_from_slice(content.as_bytes());
    buf.extend_from_slice(b"\nendstream\nendobj\n");

    let icc_off = buf.len();
    let icc_hdr = format!("5 0 obj\n<< /N 4 /Length {} >>\nstream\n", icc_profile.len());
    buf.extend_from_slice(icc_hdr.as_bytes());
    buf.extend_from_slice(icc_profile);
    buf.extend_from_slice(b"\nendstream\nendobj\n");

    let mut extra_offs: Vec<usize> = Vec::new();
    for obj in extra_objs {
        extra_offs.push(buf.len());
        buf.extend_from_slice(obj);
    }

    let xref_off = buf.len();
    let total_objs = 5 + extra_objs.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", total_objs + 1).as_bytes());
    for off in [cat_off, pages_off, page_off, stream_off, icc_off] {
        buf.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
    }
    for off in extra_offs {
        buf.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            total_objs + 1,
            xref_off
        )
        .as_bytes(),
    );
    buf
}

/// A CMYK profile that maps every colour to one gray, `l_byte` in L*.
fn build_constant_cmyk_icc(l_byte: u8) -> Vec<u8> {
    let in_chan: u8 = 4;
    let out_chan: u8 = 3;
    let grid: u8 = 2;
    let mut lut = Vec::with_capacity(2048);

    lut.extend_from_slice(&0x6d66_7431u32.to_be_bytes());
    lut.extend_from_slice(&0u32.to_be_bytes());
    lut.push(in_chan);
    lut.push(out_chan);
    lut.push(grid);
    lut.push(0);

    let identity: [i32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x0001_0000];
    for v in identity {
        lut.extend_from_slice(&(v as u32).to_be_bytes());
    }
    for _ in 0..in_chan {
        for i in 0..256u16 {
            lut.push(i as u8);
        }
    }
    let grid_size = (grid as usize).pow(in_chan as u32);
    for _ in 0..grid_size {
        lut.push(l_byte);
        lut.push(128);
        lut.push(128);
    }
    for _ in 0..out_chan {
        for i in 0..256u16 {
            lut.push(i as u8);
        }
    }

    let mut profile = vec![0u8; 128];
    let total_size: u32 = 128 + 4 + 12 + lut.len() as u32;
    profile[0..4].copy_from_slice(&total_size.to_be_bytes());
    profile[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes());
    profile[12..16].copy_from_slice(b"prtr");
    profile[16..20].copy_from_slice(b"CMYK");
    profile[20..24].copy_from_slice(b"Lab ");
    profile[36..40].copy_from_slice(b"acsp");
    profile[64..68].copy_from_slice(&0u32.to_be_bytes());
    profile[68..72].copy_from_slice(&0x0000_F6D6u32.to_be_bytes());
    profile[72..76].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    profile[76..80].copy_from_slice(&0x0000_D32Du32.to_be_bytes());

    profile.extend_from_slice(&1u32.to_be_bytes());
    profile.extend_from_slice(&0x4132_4230u32.to_be_bytes());
    profile.extend_from_slice(&144u32.to_be_bytes());
    profile.extend_from_slice(&(lut.len() as u32).to_be_bytes());
    profile.extend_from_slice(&lut);

    profile
}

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

const TEXT: &str = "0 1 1 0 k BT /F1 12 Tf 10 50 Td (Ink colour) Tj ET";
const FONT: &str = "6 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n";

#[test]
fn test_a_cmyk_text_colour_goes_through_the_output_intent() {
    let icc = build_constant_cmyk_icc(135);
    let (r, g, b) = span_rgb(build_pdf_with_output_intent(
        TEXT,
        "/Font << /F1 6 0 R >>",
        &icc,
        &[FONT.as_bytes()],
    ));
    // The constant profile's gray, not the ink model's red.
    assert!((r - g).abs() < 0.02 && (g - b).abs() < 0.02, "({r}, {g}, {b})");
}

#[test]
fn test_a_default_cmyk_wins_over_the_output_intent() {
    let intent = build_constant_cmyk_icc(135);
    let default = build_constant_cmyk_icc(30);
    let mut extra = format!("7 0 obj\n<< /N 4 /Length {} >>\nstream\n", default.len()).into_bytes();
    extra.extend_from_slice(&default);
    extra.extend_from_slice(b"\nendstream\nendobj\n");
    let (r, _, _) = span_rgb(build_pdf_with_output_intent(
        TEXT,
        "/Font << /F1 6 0 R >> /ColorSpace << /DefaultCMYK [/ICCBased 7 0 R] >>",
        &intent,
        &[FONT.as_bytes(), &extra],
    ));
    let (r_intent, _, _) = span_rgb(build_pdf_with_output_intent(
        TEXT,
        "/Font << /F1 6 0 R >>",
        &intent,
        &[FONT.as_bytes()],
    ));
    assert!(r < r_intent - 0.1, "the darker DefaultCMYK profile: {r} against {r_intent}");
}

/// A form XObject declaring its own `/DefaultCMYK` does not change what the
/// page's DeviceCMYK means once the form ends: the text after it takes the
/// output intent, as text on a page without the form does.
#[test]
fn test_a_forms_default_cmyk_ends_with_the_form() {
    let intent = build_constant_cmyk_icc(135);
    let default = build_constant_cmyk_icc(30);
    let mut extra = format!("7 0 obj\n<< /N 4 /Length {} >>\nstream\n", default.len()).into_bytes();
    extra.extend_from_slice(&default);
    extra.extend_from_slice(b"\nendstream\nendobj\n");
    let form = "8 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] \
                /Resources << /ColorSpace << /DefaultCMYK [/ICCBased 7 0 R] >> >> \
                /Length 18 >>\nstream\n0 0 0 1 k 0 0 1 1 re f\nendstream\nendobj\n";
    let with_form = span_rgb(build_pdf_with_output_intent(
        &format!("/Fm0 Do {TEXT}"),
        "/Font << /F1 6 0 R >> /XObject << /Fm0 8 0 R >>",
        &intent,
        &[FONT.as_bytes(), &extra, form.as_bytes()],
    ));
    let without = span_rgb(build_pdf_with_output_intent(
        TEXT,
        "/Font << /F1 6 0 R >>",
        &intent,
        &[FONT.as_bytes()],
    ));
    assert!((with_form.0 - without.0).abs() < 0.02, "{with_form:?} against {without:?}");
}
