//! An image with a soft mask must composite the same way whatever size it is
//! drawn at.
//!
//! The blit premultiplies before resampling, which is the correct order — a
//! straight-alpha resample bleeds colour across an alpha edge from pixels that
//! contribute none. The SIMD downscale then has to be told the buffer is
//! already premultiplied, because its default is "premultiply, resize,
//! un-premultiply": run over premultiplied input it divides the alpha back out
//! and hands the compositor straight-alpha RGB in a buffer read as
//! premultiplied. Since the compositor computes `dst = src + dst*(1-a)`, the
//! colour is then added at full strength on top of a backdrop it should only
//! have tinted, and the artwork washes out toward white.
//!
//! A uniform alpha round-trips through that mistake unharmed — the divide
//! undoes the extra multiply exactly — so the mask here alternates opaque and
//! transparent rows, which is what a real soft mask looks like and what makes
//! the two resamples disagree.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

const SRC: u32 = 256;
/// 4x down, comfortably inside the `sx < 0.9` fast-path gate.
const PAGE: u32 = 64;
const GREY: u8 = 128;

fn build_pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"%PDF-1.4\n");
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref_pos = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objects.len() + 1,
            xref_pos
        )
        .as_bytes(),
    );
    out
}

fn stream_obj(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut v = format!("<< {} /Length {} >>\nstream\n", dict, data.len()).into_bytes();
    v.extend_from_slice(data);
    v.extend_from_slice(b"\nendstream");
    v
}

/// A `page`-square page covered by one mid-grey `SRC`-square image whose
/// soft mask makes every other row transparent.
fn striped_soft_mask_page(page: u32) -> Vec<u8> {
    let base = vec![GREY; (SRC * SRC) as usize];
    let mut mask = Vec::with_capacity((SRC * SRC) as usize);
    for y in 0..SRC {
        let a = if y % 2 == 0 { 255u8 } else { 0u8 };
        mask.extend(std::iter::repeat_n(a, SRC as usize));
    }
    let objects = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page} {page}] /Contents 4 0 R \
               /Resources << /XObject << /Im 5 0 R >> >> >>"
        )
        .into_bytes(),
        stream_obj("", format!("q {page} 0 0 {page} 0 0 cm /Im Do Q").as_bytes()),
        stream_obj(
            &format!(
                "/Type /XObject /Subtype /Image /Width {SRC} /Height {SRC} \
                 /ColorSpace /DeviceGray /BitsPerComponent 8 /SMask 6 0 R"
            ),
            &base,
        ),
        stream_obj(
            &format!(
                "/Type /XObject /Subtype /Image /Width {SRC} /Height {SRC} \
                 /ColorSpace /DeviceGray /BitsPerComponent 8"
            ),
            &mask,
        ),
    ];
    build_pdf(&objects)
}

/// Mean luminance of the rendered page.
fn mean_tone(pdf: &[u8]) -> f64 {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("synthetic PDF parses");
    let img = render_page(&doc, 0, &RenderOptions::default()).expect("page renders");
    let px = image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgba8();
    let mut sum = 0u64;
    for p in px.pixels() {
        sum += u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]);
    }
    sum as f64 / (px.pixels().len() as f64 * 3.0)
}

/// Half the rows carry mid-grey at full opacity and half carry nothing, so a
/// correct downscale averages to `(128 + 255) / 2`. Getting 255 instead means
/// the alpha was divided back out and the grey was composited at full
/// strength over the white page.
#[test]
fn test_soft_masked_image_keeps_its_tone_when_downscaled() {
    let tone = mean_tone(&striped_soft_mask_page(PAGE));
    let expected = (f64::from(GREY) + 255.0) / 2.0;
    assert!(
        (tone - expected).abs() < 8.0,
        "a half-transparent mid-grey image downscaled 4x should average about \
         {expected:.1}; got {tone:.1}. Near 255 means the SIMD resize \
         un-premultiplied the buffer the blit had already premultiplied."
    );
}

/// The same artwork at 1:1 skips the SIMD resize entirely, so it pins the
/// expected value independently of the path under test: the two must agree.
#[test]
fn downscaling_a_soft_masked_image_matches_drawing_it_full_size() {
    let small = mean_tone(&striped_soft_mask_page(PAGE));
    let full = mean_tone(&striped_soft_mask_page(SRC));
    assert!(
        (small - full).abs() < 8.0,
        "soft-masked artwork must composite the same at any scale; \
         downscaled {small:.1} vs full size {full:.1}"
    );
}

/// Scale-invariance across the whole range, which is the shape of the
/// evidence rather than a single comparison.
///
/// Measured the error growing monotonically as the blit scale fell,
/// while MuPDF stayed flat — 232.30 / 232.24 / 232.22 / 232.37 against our
/// 231.95 / 236.76 / 239.03 / **245.11** at scales 1.0, 0.75, 0.5 and 0.267.
/// That drift is the signature: `use_alpha` divides the alpha back out, so the
/// error is proportional to how much resampling happened, and two scales that
/// both resample can drift together and still agree with each other.
///
/// A correct premultiplied resample is scale-invariant, so this asserts the
/// spread across four scales rather than the gap between two — and it needs no
/// reference engine to say so.
#[test]
fn soft_masked_tone_is_invariant_across_scales() {
    // SRC is the image's own size, so it is the 1:1 case; the rest resample by
    // progressively more.
    let scales = [SRC, SRC * 3 / 4, SRC / 2, PAGE];
    let tones: Vec<f64> = scales
        .iter()
        .map(|&page| mean_tone(&striped_soft_mask_page(page)))
        .collect();

    let lo = tones.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = tones.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        hi - lo < 8.0,
        "a premultiplied resample is scale-invariant, so the tone must not \
         depend on the blit scale; got {tones:?} at page sizes {scales:?}, a \
         spread of {:.2}",
        hi - lo
    );

    // A secondary signal, not the one that bites here. On the corpus the issue
    // measured, the error rose at every reduction in scale; on this fixture the
    // SIMD path engages only at the largest one, so restoring the defect gives
    // `[191.70, 191.52, 191.57, 254.79]` — a spread of 63.27 that the bound
    // above catches and this check does not. It is kept for the shape the
    // corpus shows, and the spread is what makes the test reliable.
    let monotonic_up = tones.windows(2).all(|w| w[1] > w[0] + 1.0);
    assert!(
        !monotonic_up,
        "the tone rose at every reduction in scale — the alpha is being \
         divided back out in proportion to the resampling: {tones:?}"
    );
}

/// A page covered by one fully opaque mid-grey image — no `/SMask` at all.
fn opaque_page(page: u32) -> Vec<u8> {
    let base = vec![GREY; (SRC * SRC) as usize];
    let objects = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page} {page}] /Contents 4 0 R \
               /Resources << /XObject << /Im 5 0 R >> >> >>"
        )
        .into_bytes(),
        stream_obj("", format!("q {page} 0 0 {page} 0 0 cm /Im Do Q").as_bytes()),
        stream_obj(
            &format!(
                "/Type /XObject /Subtype /Image /Width {SRC} /Height {SRC} \
                 /ColorSpace /DeviceGray /BitsPerComponent 8"
            ),
            &base,
        ),
    ];
    build_pdf(&objects)
}

/// **The counter-case.** A fully opaque image must be unaffected by the alpha
/// setting, at any scale.
///
/// This is why the defect went unnoticed for so long — the issue says so:
/// "Fully opaque images are unaffected, which is why it went unnoticed."
/// Dividing by an alpha of 1 changes nothing, so an opaque image renders
/// identically whether `use_alpha` is true or false. That makes this the test
/// that separates a correct fix from one that merely stopped resampling, or
/// that started treating every image as masked: both would move this number.
#[test]
fn test_opaque_image_is_unaffected_at_every_scale() {
    let scales = [SRC, SRC * 3 / 4, SRC / 2, PAGE];
    let tones: Vec<f64> = scales.iter().map(|&p| mean_tone(&opaque_page(p))).collect();
    let expected = f64::from(GREY);
    for (tone, page) in tones.iter().zip(scales) {
        assert!(
            (tone - expected).abs() < 4.0,
            "an opaque mid-grey image must render as mid-grey at every scale; \
             got {tone:.1} at page size {page}, expected about {expected:.1}"
        );
    }
    let lo = tones.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = tones.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(hi - lo < 2.0, "and it must not vary with the blit scale either; got {tones:?}");
}
