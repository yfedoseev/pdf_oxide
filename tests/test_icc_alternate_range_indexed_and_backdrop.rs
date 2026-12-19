//! ICCBased fallbacks, Indexed palettes and a Luminosity backdrop are read
//! in the colour space the file names.
//!
//! ISO 32000-1:2008:
//! - §8.6.5.5: when an ICCBased profile cannot be used, the colour is in the
//!   `/Alternate` space; components range over `/Range`. The resolver fell
//!   back by `/N` (3 → RGB) and clamped components to 0..1.
//! - §8.6.6.3: an Indexed palette holds m × (hival + 1) bytes. An index past
//!   a short palette was painted as a grey taken from the index value; pdf.js
//!   reads the missing entries as zeros.
//! - Table 144: a Luminosity soft mask's `/BC` is a colour in the group's
//!   `/CS`. A three-component `/BC` was always read as RGB.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn file(resources: &str, content: &str, extra: &[String]) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << {resources} >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    objects.extend_from_slice(extra);
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

fn centre(pdf: Vec<u8>) -> (u8, u8, u8) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h / 2) * w + w / 2) * 4;
    (img.data[i], img.data[i + 1], img.data[i + 2])
}

const LAB: &str = "[/Lab << /WhitePoint [0.9505 1 1.089] /Range [-128 127 -128 127] >>]";

#[test]
fn test_unusable_icc_profile_falls_back_to_its_alternate_over_its_range() {
    // The profile bytes are not a profile; the alternate is Lab, and the
    // components 50 0 0 are L* a* b* within /Range: a neutral mid grey. Read
    // by /N as RGB and clamped they are red.
    let profile = "not an ICC profile";
    let p = centre(file(
        "/ColorSpace << /Cs0 [/ICCBased 5 0 R] >>",
        "/Cs0 cs 50 0 0 sc 0 0 100 100 re f",
        &[format!(
            "<< /N 3 /Alternate {LAB} /Range [0 100 -128 127 -128 127] /Length {} >>\n\
             stream\n{profile}\nendstream",
            profile.len()
        )],
    ));
    let spread = p.0.max(p.1).max(p.2) - p.0.min(p.1).min(p.2);
    assert!(spread < 20 && (90..160).contains(&p.0), "expected mid grey, got {p:?}");
}

#[test]
fn test_index_past_a_short_palette_reads_zeros() {
    // hival 1 promises two entries; the palette holds one. Index 1 reads as
    // zeros (black), not as a grey from the index value (white).
    let p = centre(file(
        "/ColorSpace << /Cs0 [/Indexed /DeviceRGB 1 <FF0000>] >>",
        "/Cs0 cs 1 sc 0 0 100 100 re f",
        &[],
    ));
    assert!(p.0 < 40 && p.1 < 40 && p.2 < 40, "expected black, got {p:?}");
}

#[test]
fn test_index_inside_the_palette_reads_its_entry() {
    // The control.
    let p = centre(file(
        "/ColorSpace << /Cs0 [/Indexed /DeviceRGB 1 <FF0000 0000FF>] >>",
        "/Cs0 cs 1 sc 0 0 100 100 re f",
        &[],
    ));
    assert!(p.2 > 200 && p.0 < 40, "expected blue, got {p:?}");
}

#[test]
fn test_luminosity_backdrop_is_read_in_the_group_colour_space() {
    // An empty mask group whose backdrop /BC [50 0 0] is in Lab: L* 50 is
    // the sRGB grey 0.466, whose luminosity (0.30 R + 0.59 G + 0.11 B, the
    // measure the group's own pixels get) is 0.466, so black filled under
    // the mask leaves ≈ 255 × 0.534 ≈ 136. Read as RGB, [50 0 0] clamps to
    // red, luminosity 0.3, giving ≈ 179.
    let p = centre(file(
        "/ExtGState << /GS0 << /SMask << /S /Luminosity /G 5 0 R /BC [50 0 0] >> >> >>",
        "/GS0 gs 0 g 0 0 100 100 re f",
        &[format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] \
             /Group << /S /Transparency /CS {LAB} >> /Length 0 >>\nstream\n\nendstream"
        )],
    ));
    assert!(p.0.abs_diff(136) <= 12, "expected ~136, got {p:?}");
}
