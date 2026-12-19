//! A clipping path bounds the paths extracted after it.
//!
//! ISO 32000-1 §8.5.4, Table 61: after the painting operator that follows
//! `W` or `W*`, the clipping path is the intersection of the current one and
//! the new path, and marks outside it are not applied; `q`/`Q` save and
//! restore it. The path extractor ignored `W`/`W*`, so a 100×100 fill drawn
//! after `0 0 10 10 re W n` extracted at its full size.

use pdf_oxide::PdfDocument;

fn pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>".to_string(),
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

/// (x, y, width, height) of each extracted path.
fn boxes(content: &str) -> Vec<(f32, f32, f32, f32)> {
    PdfDocument::from_bytes(pdf(content))
        .unwrap()
        .extract_paths(0)
        .unwrap()
        .iter()
        .map(|p| (p.bbox.x, p.bbox.y, p.bbox.width, p.bbox.height))
        .collect()
}

fn close(a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)) -> bool {
    (a.0 - b.0).abs() < 0.01
        && (a.1 - b.1).abs() < 0.01
        && (a.2 - b.2).abs() < 0.01
        && (a.3 - b.3).abs() < 0.01
}

#[test]
fn test_a_fill_after_a_clip_is_bounded_by_it() {
    let b = boxes("0 0 10 10 re W n 0 g 0 0 100 100 re f");
    assert_eq!(b.len(), 1, "{b:?}");
    assert!(close(b[0], (0.0, 0.0, 10.0, 10.0)), "{b:?}");
}

#[test]
fn test_a_path_outside_the_clip_is_not_extracted() {
    let b = boxes("0 0 10 10 re W n 0 g 50 50 20 20 re f");
    assert!(b.is_empty(), "{b:?}");
}

/// **The control.** `Q` restores the clip saved by `q`.
#[test]
fn test_q_restores_the_clip() {
    let b = boxes("q 0 0 10 10 re W n Q 0 g 0 0 100 100 re f");
    assert_eq!(b.len(), 1, "{b:?}");
    assert!(close(b[0], (0.0, 0.0, 100.0, 100.0)), "{b:?}");
}
