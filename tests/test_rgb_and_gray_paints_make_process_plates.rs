//! A page painted in DeviceRGB or DeviceGray, with no transparency, separates
//! into ink on the process plates `render_separations` makes, as it does
//! plate by plate.
//!
//! Page: 100 x 100 pt, a square filled at 20..80 in black, set four ways:
//! `0 0 0 rg`, `0 g`, `/DeviceGray cs 0 sc`, and no colour operator at all
//! (the initial fill colour, DeviceGray black, Table 52), also after a spot
//! colour set inside `q ... Q`.
//!
//! ISO 32000-1:2008 §10.3.4–§10.3.5: an RGB or gray colour painted on a
//! CMYK device is converted to process colorants (black generation and
//! undercolour removal), so a black fill lays down process ink. The plates
//! made all at once must agree with the plates made one ink at a time; the
//! all-at-once path skipped every process plate it took to be unused, and it
//! took a page that paints only in RGB or gray to use none.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_separation, render_separations};
use pdf_oxide::PdfDocument;

fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /ColorSpace << /Spot [/Separation /Spot /DeviceCMYK \
         << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 1 0 0] /N 1 >>] >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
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

/// The most ink any process plate of `render_separations` carries at the
/// centre, and the same read plate by plate with `render_separation`.
fn process_ink_at_centre(content: &str) -> (u8, u8) {
    let doc = PdfDocument::from_bytes(page(content)).unwrap();
    let centre = |data: &[u8], w: u32, h: u32| data[(h as usize - 1 - 50) * w as usize + 50];
    let together = render_separations(&doc, 0, 72)
        .unwrap()
        .iter()
        .filter(|p| ["Cyan", "Magenta", "Yellow", "Black"].contains(&p.ink_name.as_str()))
        .map(|p| centre(&p.data, p.width, p.height))
        .max()
        .unwrap_or(0);
    let one_by_one = ["Cyan", "Magenta", "Yellow", "Black"]
        .iter()
        .map(|ink| {
            let p = render_separation(&doc, 0, ink, 72).unwrap();
            centre(&p.data, p.width, p.height)
        })
        .max()
        .unwrap_or(0);
    (together, one_by_one)
}

#[test]
fn test_rgb_gray_and_initial_colour_fills_make_process_ink() {
    for content in [
        "0 0 0 rg 20 20 60 60 re f",
        "0 g 20 20 60 60 re f",
        "/DeviceGray cs 0 sc 20 20 60 60 re f",
        "20 20 60 60 re f",
        // The spot colour set inside q ... Q is gone after it: the initial
        // black fills the square.
        "q /Spot cs 1 scn Q 20 20 60 60 re f",
    ] {
        let (together, one_by_one) = process_ink_at_centre(content);
        assert!(one_by_one >= 243, "`{content}`: one plate at a time, black is inked");
        assert_eq!(
            together, one_by_one,
            "`{content}`: the plates made together carry the ink made one by one"
        );
    }
}
