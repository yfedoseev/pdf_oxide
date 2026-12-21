use super::*;
use crate::extractors::{ColorSpace, ImageData, PdfImage, PixelFormat};

fn empty_document() -> PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (n, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", n + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).expect("open")
}

fn image_with(matrix: [f32; 6], bbox: Option<crate::geometry::Rect>) -> PdfImage {
    let mut image = PdfImage::new(
        1,
        1,
        ColorSpace::DeviceGray,
        8,
        ImageData::Raw {
            pixels: vec![0],
            format: PixelFormat::Grayscale,
        },
    );
    image.set_matrix(matrix);
    if let Some(b) = bbox {
        image.set_bbox(b);
    }
    image
}

/// The image's own matrix is followed by the matrix the form is drawn
/// under; the extent and the rotation come from the result.
#[test]
fn test_an_image_found_in_a_form_is_placed_by_the_matrix_the_form_is_drawn_under() {
    let doc = empty_document();
    let mut image = image_with(
        [100.0, 0.0, 0.0, 50.0, 30.0, 40.0],
        Some(crate::geometry::Rect::new(30.0, 40.0, 100.0, 50.0)),
    );
    // A quarter turn counter-clockwise, then a move of (500, 0).
    let parent = crate::content::Matrix {
        a: 0.0,
        b: 1.0,
        c: -1.0,
        d: 0.0,
        e: 500.0,
        f: 0.0,
    };
    doc.place_image_under(&mut image, parent);
    let m = image.matrix();
    let expected = [0.0, 100.0, -50.0, 0.0, 460.0, 30.0];
    assert!(m.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-3), "{m:?}");
    let b = image.bbox().expect("placed");
    assert!((b.x - 410.0).abs() < 1e-3 && (b.y - 30.0).abs() < 1e-3, "{b:?}");
    assert!((b.width - 50.0).abs() < 1e-3 && (b.height - 100.0).abs() < 1e-3, "{b:?}");
    assert_eq!(image.rotation_degrees(), 90);
}

/// An image with no placement has none made up for it.
#[test]
fn test_an_image_without_a_placement_is_left_unplaced() {
    let doc = empty_document();
    let mut image = image_with([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], None);
    doc.place_image_under(&mut image, crate::content::Matrix::scaling(2.0, 2.0));
    assert!(image.bbox().is_none());
    assert_eq!(image.matrix(), [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
}
