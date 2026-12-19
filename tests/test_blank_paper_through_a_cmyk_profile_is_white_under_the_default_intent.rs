//! Under the default rendering intent, relative colorimetric (ISO 32000-1
//! §8.6.5.8), a CMYK profile's paper comes out white.
//!
//! An ICC profile carries one device-to-connection table per intent: `A2B0`
//! perceptual, `A2B1` colorimetric. The colorimetric table is media-relative,
//! so the paper the profile describes is the connection space's white; a
//! perceptual table may tint it. A page whose `/DefaultCMYK` profile has both
//! paints `0 0 0 0 k` white under the default intent and through the
//! perceptual table only when the content asks for that intent (`ri`).
#![cfg(all(
    feature = "rendering",
    feature = "icc-qcms",
    not(feature = "icc-lcms2")
))]

use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 16-bit CMYK → L*a*b* table of three points per side: inks darken and
/// tint the paper; `paper` scales its lightness and shifts it towards blue.
/// Its output is in the legacy 16-bit L*a*b* encoding ICC.1 gives such a
/// table: L* 100 at 0xFF00, a* and b* 0 at 0x8000.
fn table(paper: f32) -> Vec<u8> {
    table_down_to(paper, 0.0)
}

/// [`table`] for a press whose full inks reach only lightness `floor`.
fn table_down_to(paper: f32, floor: f32) -> Vec<u8> {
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
    let shift = (1.0 - paper) * 2.0;
    for n in 0..81usize {
        let [c, m, y, k] = [n / 27, n / 9 % 3, n / 3 % 3, n % 3].map(|i| i as f32 / 2.0);
        let ink = (1.0 - 0.5 * c - 0.55 * m - 0.1 * y).max(0.0) * (1.0 - 0.85 * k);
        let l = paper * (floor + (1.0 - floor) * ink);
        let a = -0.3 * c + 0.5 * m - 0.05 * y;
        let b = -0.4 * c - 0.05 * m + 0.7 * y - shift;
        for v in [l, (a * 100.0 + 128.0) / 255.0, (b * 100.0 + 128.0) / 255.0] {
            put(&mut lut, v);
        }
    }
    for _ in 0..3 {
        put(&mut lut, 0.0);
        put(&mut lut, 65280.0 / 65535.0);
    }
    lut
}

/// A printer profile with a perceptual table that tints the paper and a
/// colorimetric one that keeps it white.
fn profile() -> Vec<u8> {
    with_tables(&[(b"A2B0", table(0.95)), (b"A2B1", table(1.0))])
}

/// A printer profile holding `tables`.
fn with_tables(tables: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut profile = vec![0u8; 128];
    profile[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes());
    profile[12..16].copy_from_slice(b"prtr");
    profile[16..20].copy_from_slice(b"CMYK");
    profile[20..24].copy_from_slice(b"Lab ");
    profile[36..40].copy_from_slice(b"acsp");
    profile.extend_from_slice(&(tables.len() as u32).to_be_bytes());
    let mut at = 132 + 12 * tables.len();
    for (name, data) in tables {
        profile.extend_from_slice(*name);
        profile.extend_from_slice(&(at as u32).to_be_bytes());
        profile.extend_from_slice(&(data.len() as u32).to_be_bytes());
        at += data.len();
    }
    for (_, data) in tables {
        profile.extend_from_slice(data);
    }
    let total = profile.len() as u32;
    profile[0..4].copy_from_slice(&total.to_be_bytes());
    profile
}

/// A 100 × 100 pt page filled with `0 0 0 0 k` under `/DefaultCMYK`, after
/// `prefix` in the content stream.
fn page(prefix: &str) -> Vec<u8> {
    page_with(prefix, &profile())
}

/// [`page`] under the profile `icc`.
fn page_with(prefix: &str, icc: &[u8]) -> Vec<u8> {
    page_inked(prefix, icc, "0 0 0 0")
}

/// A 100 × 100 pt page filled with the CMYK `ink` under the profile `icc`.
fn page_inked(prefix: &str, icc: &[u8], ink: &str) -> Vec<u8> {
    let content = format!("{prefix} {ink} k 0 0 100 100 re f");
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
          /Resources << /ColorSpace << /DefaultCMYK [/ICCBased 5 0 R] >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
    ];
    let mut stream = format!("<< /N 4 /Length {} >>\nstream\n", icc.len()).into_bytes();
    stream.extend_from_slice(icc);
    stream.extend_from_slice(b"\nendstream");
    objects.push(stream);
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

/// The colour at the middle of the rendered page.
fn middle(prefix: &str) -> [u8; 3] {
    middle_of(page(prefix))
}

/// The colour at the middle of `pdf`'s first page.
fn middle_of(pdf: Vec<u8>) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(pdf).expect("the fixture must parse");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let image = render_page(&doc, 0, &opts).expect("render page 0");
    let at = (50 * image.width as usize + 50) * 4;
    [image.data[at], image.data[at + 1], image.data[at + 2]]
}

#[test]
fn test_blank_paper_is_white_under_the_default_intent_and_tinted_only_when_perceptual() {
    assert_eq!(
        middle(""),
        [255, 255, 255],
        "relative colorimetric reads the colorimetric table"
    );
    let perceptual = middle("/Perceptual ri");
    assert!(
        perceptual[0] < 250 && perceptual[2] > perceptual[0],
        "the perceptual table tints the paper bluish, got {perceptual:?}"
    );
}

/// A profile with one table for every intent, its paper written at L* 100,
/// a* b* 0 in the legacy 16-bit encoding (0xFF00, 0x8000, 0x8000): blank
/// paper is white, not the level or two off white the full 16-bit range
/// reads it as.
#[test]
fn test_blank_paper_written_in_the_legacy_16_bit_encoding_is_white() {
    let icc = with_tables(&[(b"A2B0", table(1.0))]);
    assert_eq!(middle_of(page_with("", &icc)), [255, 255, 255]);
}

/// A press whose full inks reach only L* 20: under the default intent the
/// colorimetric table is read with black-point compensation, so full inks
/// draw as black, as colour-managed renderers draw them, and the paper stays
/// white. Without it the press's black is a dark grey and every deep colour
/// on the page comes out washed out.
#[test]
fn test_a_press_black_draws_black_under_the_default_intent() {
    let icc = with_tables(&[(b"A2B0", table(0.95)), (b"A2B1", table_down_to(1.0, 0.2))]);
    let black = middle_of(page_inked("", &icc, "1 1 1 1"));
    assert!(black.iter().all(|&v| v <= 2), "full inks draw black, got {black:?}");
    assert_eq!(middle_of(page_inked("", &icc, "0 0 0 0")), [255, 255, 255]);
}
