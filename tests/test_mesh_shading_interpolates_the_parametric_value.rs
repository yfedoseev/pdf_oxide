//! A mesh shading with a function interpolates its parametric value t, and
//! the function colours the interpolated t.
//!
//! ISO 32000-1:2008 §8.7.4.5.5 (`docs/spec/pdf.md` 13590): "All linear
//! interpolation within the triangle mesh shall be done using the t values.
//! After interpolation, the results shall be passed to the function(s)".
//! The renderer coloured each vertex and blended the colours, so a function
//! that is not linear in t lost its middle: red → green → blue over t
//! rendered as red blending into blue.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// One vertex of a free-form mesh: flag 0, x and y in 0..100, t in 0..1,
/// all coordinates and t as 16-bit values through /Decode.
fn vertex(x: f32, y: f32, t: f32) -> Vec<u8> {
    let q = |v: f32, max: f32| ((v / max) * 65535.0).round() as u16;
    let mut out = vec![0u8];
    out.extend(q(x, 100.0).to_be_bytes());
    out.extend(q(y, 100.0).to_be_bytes());
    out.extend(q(t, 1.0).to_be_bytes());
    out
}

/// A free-form triangle: t is 0 at the left vertex and 1 along the right
/// edge, so t = x / 100.
fn triangle_mesh() -> Vec<u8> {
    let mut mesh = Vec::new();
    mesh.extend(vertex(0.0, 50.0, 0.0));
    mesh.extend(vertex(100.0, 0.0, 1.0));
    mesh.extend(vertex(100.0, 100.0, 1.0));
    mesh
}

/// One Coons patch over the whole page with straight edges, its corners'
/// t 0 on the left and 1 on the right, so t = x / 100 again: flag 0, the
/// twelve boundary points from (0, 0) up the left edge and round, then the
/// four corner values (0, 0), (0, 100), (100, 100), (100, 0).
fn coons_patch() -> Vec<u8> {
    let q = |v: f32, max: f32| ((v / max) * 65535.0).round() as u16;
    let third = 100.0 / 3.0;
    let points = [
        (0.0, 0.0),
        (0.0, third),
        (0.0, 2.0 * third),
        (0.0, 100.0),
        (third, 100.0),
        (2.0 * third, 100.0),
        (100.0, 100.0),
        (100.0, 2.0 * third),
        (100.0, third),
        (100.0, 0.0),
        (2.0 * third, 0.0),
        (third, 0.0),
    ];
    let mut out = vec![0u8];
    for (x, y) in points {
        out.extend(q(x, 100.0).to_be_bytes());
        out.extend(q(y, 100.0).to_be_bytes());
    }
    for t in [0.0, 0.0, 1.0, 1.0] {
        out.extend(q(t, 1.0).to_be_bytes());
    }
    out
}

fn page(shading_type: u8, mesh: Vec<u8>) -> Vec<u8> {
    let content = b"/Sh0 sh".to_vec();
    let mut shading = format!(
        "<< /ShadingType {shading_type} /ColorSpace /DeviceRGB /BitsPerCoordinate 16 \
         /BitsPerComponent 16 /BitsPerFlag 8 /Decode [0 100 0 100 0 1] \
         /Function << /FunctionType 3 /Domain [0 1] /Bounds [0.5] /Encode [0 1 0 1] \
         /Functions [<< /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 1 0] /N 1 >> \
         << /FunctionType 2 /Domain [0 1] /C0 [0 1 0] /C1 [0 0 1] /N 1 >>] >> \
         /Length {} >>\nstream\n",
        mesh.len()
    )
    .into_bytes();
    shading.extend_from_slice(&mesh);
    shading.extend_from_slice(b"\nendstream");
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(&content);
    stream.extend_from_slice(b"\nendstream");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
          /Resources << /Shading << /Sh0 5 0 R >> >> >>"
            .to_vec(),
        stream,
        shading,
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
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

/// The colour at the page's centre, where t = 0.5.
fn centre(pdf: Vec<u8>) -> (u8, u8, u8) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h / 2) * w + w / 2) * 4;
    (img.data[i], img.data[i + 1], img.data[i + 2])
}

#[test]
fn test_mesh_midpoint_is_coloured_by_the_function_at_the_interpolated_t() {
    let (r, g, b) = centre(page(4, triangle_mesh()));
    assert!(
        g > 180 && r < 80 && b < 80,
        "t = 0.5 is green under the function; got ({r}, {g}, {b})"
    );
}

#[test]
fn test_coons_patch_midpoint_is_coloured_by_the_function_at_the_interpolated_t() {
    let (r, g, b) = centre(page(6, coons_patch()));
    assert!(
        g > 180 && r < 80 && b < 80,
        "t = 0.5 is green under the function; got ({r}, {g}, {b})"
    );
}
