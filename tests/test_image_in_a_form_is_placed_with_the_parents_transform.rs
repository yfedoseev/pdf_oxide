//! An image drawn inside a form XObject is placed by the whole chain of
//! matrices: its own `cm`, the form's `/Matrix`, and the `cm` the form is
//! drawn under (ISO 32000-1:2008 8.3.4, 8.9.5, 8.10). Its `matrix()` must
//! say the same as its `bbox()`: the unit square mapped through `matrix()`
//! is the extent `bbox()` reports.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::PdfDocument;

/// One page drawing a form (object 5) once per entry of `draws`, each under
/// that `cm`; the form has `form_matrix` and paints a small image (object 6)
/// under `inner_cm`.
fn page_with_form(draws: &[[f32; 6]], form_matrix: &str, inner_cm: [f32; 6]) -> Vec<u8> {
    let mut content = String::new();
    for [a, b, c, d, e, f] in draws {
        content.push_str(&format!("q {a} {b} {c} {d} {e} {f} cm /Fm0 Do Q\n"));
    }
    let [a, b, c, d, e, f] = inner_cm;
    let form_content = format!("q {a} {b} {c} {d} {e} {f} cm /Im0 Do Q");
    // Not under the 8 x 8 samples below which extraction leaves an image out.
    let samples = vec![200u8; 8 * 8];
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /XObject << /Fm0 5 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            stream_body(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 1000 1000] /Matrix {form_matrix} \
                     /Resources << /XObject << /Im0 6 0 R >> >>"
                ),
                form_content.as_bytes(),
            ),
        ),
        (
            6,
            0,
            stream_body(
                "/Type /XObject /Subtype /Image /Width 8 /Height 8 \
                 /ColorSpace /DeviceGray /BitsPerComponent 8",
                &samples,
            ),
        ),
    ])
}

/// The unit square through `m` is the rectangle `bbox` (the matrices here
/// do not rotate, so the image of the square is axis-aligned).
fn assert_matrix_places_the_bbox(m: [f32; 6], bbox: &pdf_oxide::geometry::Rect) {
    let [a, b, c, d, e, f] = m;
    let corners = [(0.0f32, 0.0f32), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        .map(|(u, v)| (a * u + c * v + e, b * u + d * v + f));
    let min_x = corners.iter().map(|p| p.0).fold(f32::MAX, f32::min);
    let max_x = corners.iter().map(|p| p.0).fold(f32::MIN, f32::max);
    let min_y = corners.iter().map(|p| p.1).fold(f32::MAX, f32::min);
    let max_y = corners.iter().map(|p| p.1).fold(f32::MIN, f32::max);
    let close = |x: f32, y: f32| (x - y).abs() < 1e-2;
    assert!(
        close(min_x, bbox.x)
            && close(min_y, bbox.y)
            && close(max_x, bbox.x + bbox.width)
            && close(max_y, bbox.y + bbox.height),
        "matrix {m:?} places the image at ({min_x},{min_y})-({max_x},{max_y}), bbox is {bbox:?}"
    );
}

#[test]
fn test_the_matrix_of_an_image_in_a_form_includes_the_cm_the_form_is_drawn_under() {
    // inner [100 0 0 50 30 40], form [0.5 0 0 0.5 10 20], page [2 0 0 3 50 100]
    let bytes = page_with_form(
        &[[2.0, 0.0, 0.0, 3.0, 50.0, 100.0]],
        "[0.5 0 0 0.5 10 20]",
        [100.0, 0.0, 0.0, 50.0, 30.0, 40.0],
    );
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let images = doc.extract_images(0).expect("images");
    assert_eq!(images.len(), 1);
    let bbox = images[0].bbox().expect("placed");
    assert_matrix_places_the_bbox(images[0].matrix(), bbox);
    assert!((bbox.x - 100.0).abs() < 1e-2 && (bbox.y - 220.0).abs() < 1e-2, "{bbox:?}");
    assert!(
        (bbox.width - 100.0).abs() < 1e-2 && (bbox.height - 75.0).abs() < 1e-2,
        "{bbox:?}"
    );
}

/// The second drawing of a form is served from the form's cache; it is
/// placed by its own `cm`, not the first one's.
#[test]
fn test_a_form_drawn_twice_places_its_image_by_each_drawing() {
    let bytes = page_with_form(
        &[
            [2.0, 0.0, 0.0, 3.0, 50.0, 100.0],
            [1.0, 0.0, 0.0, 1.0, 200.0, 300.0],
        ],
        "[0.5 0 0 0.5 10 20]",
        [100.0, 0.0, 0.0, 50.0, 30.0, 40.0],
    );
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let images = doc.extract_images(0).expect("images");
    assert_eq!(images.len(), 2);
    for image in &images {
        assert_matrix_places_the_bbox(image.matrix(), image.bbox().expect("placed"));
    }
    let second = images
        .iter()
        .find(|i| i.bbox().is_some_and(|b| b.x > 150.0))
        .expect("second");
    let bbox = second.bbox().unwrap();
    // inner*form = [50 0 0 25 25 40]; then translate (200, 300).
    assert!((bbox.x - 225.0).abs() < 1e-2 && (bbox.y - 340.0).abs() < 1e-2, "{bbox:?}");
}

/// Guard: a form with an identity `/Matrix` drawn under an identity `cm`
/// keeps the image's own matrix.
#[test]
fn test_an_image_in_a_plain_form_keeps_its_own_matrix() {
    let bytes = page_with_form(
        &[[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]],
        "[1 0 0 1 0 0]",
        [80.0, 0.0, 0.0, 40.0, 10.0, 20.0],
    );
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let images = doc.extract_images(0).expect("images");
    assert_eq!(images[0].matrix(), [80.0, 0.0, 0.0, 40.0, 10.0, 20.0]);
}
