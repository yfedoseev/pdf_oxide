//! A colour-key `/Mask` range-tests the samples the file stored, not the ones
//! `/Decode` produced — and it does so through a `/Decode` array and through
//! a sub-byte rescale.
//!
//! ISO 32000-1:2008 §8.9.6.4 (`docs/spec/pdf.md:14939`): the `/Mask` array
//! gives a range **in the image's own sample space**, so a pixel whose stored
//! components all fall inside it is not painted. `/Decode` (Table 90) remaps
//! those samples to colour afterwards. The two therefore have an order: mask
//! first, decode second — which is what pdf.js does.
//!
//! Reports the mask being skipped when both are present. Its diagnosis
//! — that the masker reads the wide flag (`samples_are_raw`) where it should
//! read the narrow one (`decode_folded_in`) — is refuted: *every* rescale
//! leaves the sample space, not only a `/Decode`; expanding an Indexed image,
//! unpacking a sub-byte sample and collapsing a 16-bit sample all do it, and
//! range-testing rescaled samples against raw-space bounds would trade a lost
//! mask for a wrong one. What the masker does instead is carry the **ranges**
//! into the stored space: the fold is the monotone map
//! `Dmin + raw · (Dmax − Dmin) / (2^bpc − 1)` scaled to a byte, so a raw range
//! maps to a contiguous stored range, and the table that produced the samples
//! produces the bounds — exactly, for every `/Decode` and every sub-byte
//! depth. An Indexed image (whose stored samples are palette colours, not
//! indices) is the one case that still has to be skipped, and says so.
//!
#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

const W: usize = 8;
const H: usize = 8;

/// A page painting a solid blue rectangle, then an 8-bpc RGB image over it.
///
/// The image's left half stores components at 5 — inside `/Mask [0 10 …]`, so
/// those pixels must not be painted and the blue must show through. Its right
/// half stores 200, outside the range, so it is painted; under
/// `/Decode [1 0 1 0 1 0]` that becomes 1 − 200/255 ≈ 0.216, a dark grey.
fn page(with_decode: bool, with_mask: bool) -> Vec<u8> {
    let mut samples = Vec::with_capacity(W * H * 3);
    for _ in 0..H {
        for x in 0..W {
            let v = if x < W / 2 { 5u8 } else { 200u8 };
            samples.extend_from_slice(&[v, v, v]);
        }
    }
    let decode = if with_decode {
        "/Decode [1 0 1 0 1 0] "
    } else {
        ""
    };
    let mask = if with_mask {
        "/Mask [0 10 0 10 0 10] "
    } else {
        ""
    };
    let img = format!(
        "<< /Type /XObject /Subtype /Image /Width {W} /Height {H} \
         /ColorSpace /DeviceRGB /BitsPerComponent 8 {decode}{mask}/Length {} >>\nstream\n",
        samples.len()
    );
    // Blue ground, then the image over all of it.
    let content = b"0 0 1 rg 0 0 100 100 re f\nq 100 0 0 100 0 0 cm /Im Do Q".to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << /XObject << /Im 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        [img.into_bytes(), samples, b"\nendstream".to_vec()].concat(),
    ];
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
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// The rendered colour at the centre of the page's left and right halves.
fn halves(pdf: &[u8]) -> ([u8; 3], [u8; 3]) {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("fixture parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("renders");
    let px = image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgba8();
    let at = |x: u32| {
        let p = px.get_pixel(x, px.height() / 2);
        [p[0], p[1], p[2]]
    };
    (at(px.width() / 4), at(px.width() * 3 / 4))
}

fn is_blue(c: [u8; 3]) -> bool {
    c[2] > 150 && c[0] < 100 && c[1] < 100
}

/// The premise, in two parts, because the assertion below needs both: the mask
/// alone must work, and the decode alone must invert.
#[test]
fn test_fixture_masks_and_decodes_separately() {
    let (left, right) = halves(&page(false, true));
    assert!(
        is_blue(left),
        "with /Mask and no /Decode the low-sample half must let the blue \
         through; got {left:?}"
    );
    assert!(!is_blue(right), "and the high-sample half must be painted; got {right:?}");

    let (left_d, _) = halves(&page(true, false));
    // Samples of 5 under /Decode [1 0] become 1 - 5/255, very nearly white.
    assert!(
        left_d[0] > 200 && left_d[1] > 200 && left_d[2] > 200,
        "with /Decode and no /Mask the low-sample half must invert to near \
         white; got {left_d:?}"
    );
}

/// **The mask applies through a `/Decode` array.**
///
/// The extractor folds a non-default `/Decode` into the stored samples, so by
/// the time the masker runs they are no longer in the space the `/Mask`
/// ranges are expressed in. Skipping the mask there lost the transparency —
/// the blue ground was painted over — and applying the raw ranges to the
/// decoded samples would have hidden the wrong pixels. Neither is needed: the
/// fold is the monotone map `Dmin + raw · (Dmax − Dmin) / (2^bpc − 1)`
/// scaled to a byte, so a raw range maps to a contiguous stored range and the
/// same table that produced the samples produces the bounds. The ranges are
/// carried into the stored space and the mask is applied there, exactly.
#[test]
fn test_the_mask_applies_through_a_decode_array() {
    let (left, right) = halves(&page(true, true));
    assert!(
        is_blue(left),
        "samples in the /Mask range are transparent whatever /Decode says about the others; \
         the blue ground must show through. Got {left:?}."
    );
    assert!(
        !is_blue(right),
        "the unmasked half must be painted whatever the mask does; got {right:?}"
    );
}

/// A sub-byte image leaves the raw space too — its samples are rescaled
/// ×85 for 2 bpc — and its mask was skipped for the same reason. The same
/// table carries its ranges: raw 0 → stored 0, raw 3 → stored 255.
#[test]
fn test_the_mask_applies_to_a_rescaled_sub_byte_image() {
    // 2-bpc gray, 8 x 8: left half raw 0 (masked), right half raw 3 (white).
    let mut rows = Vec::new();
    for _ in 0..H {
        // Four samples per byte, MSB first: 00 00 00 00 | 11 11 11 11.
        rows.extend_from_slice(&[0b0000_0000, 0b1111_1111]);
    }
    let img = format!(
        "<< /Type /XObject /Subtype /Image /Width {W} /Height {H} \
         /ColorSpace /DeviceGray /BitsPerComponent 2 /Mask [0 0] /Length {} >>\nstream\n",
        rows.len()
    );
    let content = b"0 0 1 rg 0 0 100 100 re f\nq 100 0 0 100 0 0 cm /Im Do Q".to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << /XObject << /Im 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        [img.into_bytes(), rows, b"\nendstream".to_vec()].concat(),
    ];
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
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let (left, right) = halves(&pdf);
    assert!(is_blue(left), "raw 0 is in /Mask [0 0] and must be transparent; got {left:?}");
    assert!(
        right[0] > 200 && right[1] > 200 && right[2] > 200,
        "raw 3 is white and painted; got {right:?}"
    );
}
