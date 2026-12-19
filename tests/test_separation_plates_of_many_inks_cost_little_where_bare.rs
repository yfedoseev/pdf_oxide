//! Separation plates of a page in many inks cost little where a plate is
//! bare.
//!
//! With overprint off, painting in one ink paints every other plate with
//! tint 0 over the same area (ISO 32000-1:2008 §11.7.4), so each paint
//! operator reaches every plate. Over a plate with no ink there, that tint-0
//! paint changes nothing, and rasterising it once per plate per paint made a
//! page of a few hundred spot labels cost seconds. The page here holds 200
//! inks, each painting its own small square: the plates must be the ones
//! the paints define, within a generous bound.
#![cfg(feature = "rendering")]

mod common;

use pdf_oxide::rendering::render_separations;
use pdf_oxide::PdfDocument;
use std::time::Duration;

const INKS: usize = 200;

fn page() -> Vec<u8> {
    let spaces: String = (0..INKS)
        .map(|i| format!("/CS{i} [/Separation /Spot{i} /DeviceCMYK 6 0 R] "))
        .collect();
    let content: String = (0..INKS)
        .map(|i| {
            let (x, y) = (10 + (i % 20) * 28, 10 + (i / 20) * 28);
            format!("/CS{i} cs 1 scn {x} {y} 20 20 re f\n")
        })
        .collect();
    let objects = [
        (1, "<< /Type /Catalog /Pages 2 0 R >>".to_string()),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string()),
        (
            3,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 300] \
                 /Resources << /ColorSpace << {spaces}>> >> /Contents 4 0 R >>"
            ),
        ),
        (4, format!("<< /Length {} >>\nstream\n{content}endstream", content.len())),
        (
            6,
            "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0 0 1] /N 1 >>".to_string(),
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = [None; 7];
    for (id, body) in &objects {
        offsets[*id] = Some(pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
    for off in &offsets[1..] {
        match off {
            Some(off) => pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes()),
            None => pdf.extend_from_slice(b"0000000000 65535 f \n"),
        }
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_plates_of_many_inks_are_made_within_a_bounded_time() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let start = common::cost::thread_cpu();
    let plates = render_separations(&doc, 0, 72).expect("plates");
    let took = common::cost::thread_cpu().saturating_sub(start);
    // Each spot plate holds its own square at full tint and nothing else.
    let spot = |i: usize| {
        plates
            .iter()
            .find(|p| p.ink_name == format!("Spot{i}"))
            .unwrap_or_else(|| panic!("a plate for Spot{i}"))
    };
    for i in [0, 57, 199] {
        let p = spot(i);
        // The plates share the pixel budget, so a plate may be smaller than
        // the page in points: map the square's centre through its scale.
        let scale = p.width as f64 / 600.0;
        let (x, y) = (10 + (i % 20) * 28 + 10, 10 + (i / 20) * 28 + 10);
        let (px, py) = ((x as f64 * scale) as usize, (y as f64 * scale) as usize);
        let row = p.height as usize - 1 - py;
        assert_eq!(p.data[row * p.width as usize + px], 255, "Spot{i} inside its square");
        let inked = p.data.iter().filter(|&&v| v > 0).count();
        assert!(inked <= 22 * 22, "Spot{i} holds only its square: {inked} pixels");
    }
    assert!(took < Duration::from_secs(10), "{INKS} inks took {took:?}");
}
