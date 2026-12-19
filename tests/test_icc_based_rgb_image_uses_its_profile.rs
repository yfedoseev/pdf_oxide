//! An ICC-based RGB image is converted through its embedded profile.
//!
//! ISO 32000-1:2008 §8.6.5.5: an /ICCBased colour space's samples are
//! interpreted through its embedded profile. A three-component image's
//! samples were drawn as if they were sRGB, profile ignored, whether stored
//! raw or as a JPEG; only four-component images used the profile. The
//! profile here (a constant-lightness LUT, the fixture of the output-intent
//! tests) sends every colour to the same neutral grey, so whether it was
//! applied is plain from one pixel.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A v2 RGB → Lab LUT8 profile whose every input is Lab(target_l, 0, 0).
fn build_minimal_rgb_to_lab_lut8_profile(target_l_byte: u8) -> Vec<u8> {
    // LUT8 tag body for in=3 out=3 grid=2.
    // Sizes:
    //   header: 48
    //   input tables: 3 * 256 = 768
    //   CLUT: 2^3 * 3 = 24
    //   output tables: 3 * 256 = 768
    //   total: 1608 bytes
    let in_chan: u8 = 3;
    let out_chan: u8 = 3;
    let grid: u8 = 2;
    let mut lut = Vec::with_capacity(1608);

    // Type signature 'mft1'.
    lut.extend_from_slice(&0x6d66_7431u32.to_be_bytes());
    // Reserved.
    lut.extend_from_slice(&0u32.to_be_bytes());
    lut.push(in_chan);
    lut.push(out_chan);
    lut.push(grid);
    lut.push(0); // padding

    // 9 × s15Fixed16 matrix entries (identity matrix). For RGB inputs
    // qcms applies this matrix to the raw input components before the
    // CLUT lookup; identity preserves them.
    let identity: [i32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x0001_0000];
    for v in identity {
        lut.extend_from_slice(&(v as u32).to_be_bytes());
    }

    // Input tables — identity 0..255 for each of 3 input channels.
    for _ in 0..in_chan {
        for i in 0..256u16 {
            lut.push(i as u8);
        }
    }

    // CLUT: 2^3 = 8 grid points × 3 output channels. Every grid point
    // outputs Lab(target_L, 0, 0) — the constant-CLUT trick that makes
    // the qcms reference unambiguous.
    let grid_size = (grid as usize).pow(in_chan as u32);
    for _ in 0..grid_size {
        lut.push(target_l_byte);
        lut.push(128);
        lut.push(128);
    }

    // Output tables — identity 0..255 for each of 3 output channels.
    for _ in 0..out_chan {
        for i in 0..256u16 {
            lut.push(i as u8);
        }
    }

    debug_assert_eq!(lut.len(), 1608, "RGB LUT8 body size mismatch");

    // ICC profile envelope: 128-byte header + 4 (count) + 12 (one tag
    // entry) + 1608 (A2B0 data) = 1752 bytes.
    let mut profile = vec![0u8; 128];
    let total_size: u32 = 128 + 4 + 12 + lut.len() as u32;
    profile[0..4].copy_from_slice(&total_size.to_be_bytes());
    profile[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes());
    profile[12..16].copy_from_slice(b"prtr");
    // Colour space: 'RGB ' — three-channel input.
    profile[16..20].copy_from_slice(b"RGB ");
    // PCS: 'Lab ' — same Lab→sRGB decoder as the CMYK fixture.
    profile[20..24].copy_from_slice(b"Lab ");
    profile[36..40].copy_from_slice(b"acsp");
    profile[64..68].copy_from_slice(&0u32.to_be_bytes());
    profile[68..72].copy_from_slice(&0x0000_F6D6u32.to_be_bytes()); // X 0.9642
    profile[72..76].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // Y 1.0
    profile[76..80].copy_from_slice(&0x0000_D32Du32.to_be_bytes()); // Z 0.8249

    profile.extend_from_slice(&1u32.to_be_bytes());
    profile.extend_from_slice(&0x4132_4230u32.to_be_bytes()); // 'A2B0'
    profile.extend_from_slice(&144u32.to_be_bytes()); // offset
    profile.extend_from_slice(&(lut.len() as u32).to_be_bytes()); // size
    profile.extend_from_slice(&lut);
    profile
}

/// A page painting a 2 × 2 image over its whole area, with colour space
/// `cs` (object 6 is the profile stream when it is used), the image samples
/// `data` under filter `filter`.
fn page(cs: &str, filter: &str, data: &[u8]) -> Vec<u8> {
    let profile = build_minimal_rgb_to_lab_lut8_profile(128);
    let content = b"q 100 0 0 100 0 0 cm /Im0 Do Q";
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
          /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_vec(),
    ];
    let stream = |dict: String, body: &[u8]| {
        let mut s = format!("<< {dict} /Length {} >>\nstream\n", body.len()).into_bytes();
        s.extend_from_slice(body);
        s.extend_from_slice(b"\nendstream");
        s
    };
    objects.push(stream(String::new(), content));
    objects.push(stream(
        format!(
            "/Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace {cs} \
             /BitsPerComponent 8 {filter}"
        ),
        data,
    ));
    objects.push(stream("/N 3".to_string(), &profile));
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

fn centre(pdf: Vec<u8>) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let i = (50 * img.width as usize + 50) * 4;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

/// Four red pixels.
const RED: [u8; 12] = [255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0];

fn red_jpeg() -> Vec<u8> {
    let img = image::RgbImage::from_pixel(2, 2, image::Rgb([255, 0, 0]));
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 100)
        .encode_image(&img)
        .unwrap();
    out
}

fn is_neutral_grey(px: [u8; 3]) -> bool {
    let (lo, hi) = (*px.iter().min().unwrap(), *px.iter().max().unwrap());
    hi - lo <= 6 && (90..=160).contains(&lo)
}

#[test]
fn test_a_raw_icc_based_rgb_image_goes_through_its_profile() {
    let px = centre(page("[/ICCBased 6 0 R]", "", &RED));
    assert!(is_neutral_grey(px), "{px:?}");
}

#[test]
fn test_a_jpeg_icc_based_rgb_image_goes_through_its_profile() {
    let px = centre(page("[/ICCBased 6 0 R]", "/Filter /DCTDecode", &red_jpeg()));
    assert!(is_neutral_grey(px), "{px:?}");
}

#[test]
fn test_a_device_rgb_image_is_drawn_as_its_samples() {
    let px = centre(page("/DeviceRGB", "", &RED));
    assert!(px[0] > 240 && px[1] < 15 && px[2] < 15, "{px:?}");
}
