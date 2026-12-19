//! Resizing an image scales it along its own axes: a turned or flipped
//! placement stays turned or flipped.
//!
//! ISO 32000-1:2008 §8.3.3, §8.9.5: an image is placed by all six
//! coefficients of the matrix at its `Do`, its x axis the vector (a, b) and
//! its y axis (c, d). A new width or height is a scale along an axis composed
//! with that matrix; writing the width into `a` and the height into `d`
//! turns a quarter turn (a = d = 0) into a shear and loses a flip.
//!
//! Page: an image drawn under `0 100 -50 0 200 100 cm` (a quarter turn, 100
//! long on its x axis, 50 on its y), and one under `100 0 0 -50 20 80 cm`
//! (flipped in y). Expected after `resize_image(.., 200, 100)`: the saved
//! matrices are `0 200 -100 0 200 100` and `200 0 0 -100 20 80`.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

fn pdf(cm: &str) -> Vec<u8> {
    let content = format!("q {cm} cm /Im1 Do Q\n").into_bytes();
    let image = b"abcd".to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 300] /Contents 4 0 R \
           /Resources << /XObject << /Im1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        [
            b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceGray \
              /BitsPerComponent 8 /Length 4 >>\nstream\n"
                .to_vec(),
            image,
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(obj);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

/// The six numbers of the `cm` that precedes `Do` in the saved page.
fn saved_matrix(bytes: Vec<u8>) -> Vec<f64> {
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let content = String::from_utf8_lossy(&doc.get_page_content_data(0).unwrap()).to_string();
    let at = content.find(" cm").expect("a cm");
    content[..at]
        .split_whitespace()
        .rev()
        .take(6)
        .map(|t| t.parse::<f64>().unwrap())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect()
}

fn resized(cm: &str) -> Vec<f64> {
    let mut editor = DocumentEditor::from_bytes(pdf(cm)).unwrap();
    editor.resize_image(0, "Im1", 200.0, 100.0).unwrap();
    saved_matrix(editor.save_to_bytes().unwrap())
}

fn close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3)
}

#[test]
fn test_a_quarter_turn_stays_a_quarter_turn_at_the_new_size() {
    let m = resized("0 100 -50 0 200 100");
    assert!(close(&m, &[0.0, 200.0, -100.0, 0.0, 200.0, 100.0]), "{m:?}");
}

#[test]
fn test_a_flip_stays_a_flip_at_the_new_size() {
    let m = resized("100 0 0 -50 20 80");
    assert!(close(&m, &[200.0, 0.0, 0.0, -100.0, 20.0, 80.0]), "{m:?}");
}

#[test]
fn test_an_upright_image_is_resized_as_before() {
    let m = resized("100 0 0 50 20 80");
    assert!(close(&m, &[200.0, 0.0, 0.0, 100.0, 20.0, 80.0]), "{m:?}");
}

#[test]
fn test_an_axis_of_no_length_takes_the_new_size_along_the_page_axis() {
    // The image's x axis has collapsed to nothing: there is no direction to keep.
    let m = resized("0 0 0 50 20 80");
    assert!(close(&m, &[200.0, 0.0, 0.0, 100.0, 20.0, 80.0]), "{m:?}");
}
