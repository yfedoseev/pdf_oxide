//! A form's `/BBox` is expressed in form space, so `/Matrix` moves it too.
//!
//! ISO 32000-1:2008 §8.10.1 step (c) (`docs/spec/pdf.md:15219`): the form's
//! bounding box is mapped through `/Matrix` along with its content, and the
//! result clips what the form paints. Clipping in the wrong space is not a
//! smaller or larger clip — it is a clip in the wrong *place*, which lets
//! content through on one side while cutting it on the other.
//!
//! An earlier report's synthetic list names this case for exactly that reason — *"a
//! **non-identity `/Matrix`** case so the transform order is pinned"* — along
//! with a transparency-group variant. The other three synthetics it names are
//! covered by the existing fixtures; these two were not.
#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// A page that invokes one form XObject. The form paints a 200×200 black
/// square at the origin and declares `bbox`; `matrix` is its `/Matrix`, and
/// `group` adds a transparency group.
fn page_with_form(bbox: &str, matrix: &str, group: bool) -> Vec<u8> {
    let form_content = b"0 0 0 rg 0 0 200 200 re f".to_vec();
    let group_entry = if group {
        "/Group << /S /Transparency /CS /DeviceRGB /I true >> "
    } else {
        ""
    };
    let form = format!(
        "<< /Type /XObject /Subtype /Form /BBox {bbox} /Matrix {matrix} {group_entry}\
         /Resources << >> /Length {} >>\nstream\n",
        form_content.len()
    );
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
           /Resources << /XObject << /Fm0 5 0 R >> >> >>"
            .to_vec(),
        {
            let c = b"/Fm0 Do".to_vec();
            [
                format!("<< /Length {} >>\nstream\n", c.len()).into_bytes(),
                c,
                b"\nendstream".to_vec(),
            ]
            .concat()
        },
        [form.into_bytes(), form_content, b"\nendstream".to_vec()].concat(),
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

/// Inked device bounding box, and the coverage, at 1 px per point.
fn ink(pdf: &[u8]) -> (u32, u32, u32, u32, f64) {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("fixture parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("renders");
    let px = image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgba8();
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
    let mut n = 0usize;
    for (x, y, p) in px.enumerate_pixels() {
        let lum = (u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])) / 3;
        if p[3] > 0 && lum < 250 {
            n += 1;
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
    }
    let total = px.pixels().len() as f64;
    if n == 0 {
        return (0, 0, 0, 0, 0.0);
    }
    (x0, y0, x1, y1, n as f64 / total)
}

/// The premise: with an identity `/Matrix` the box clips the 200×200 content
/// to its own 50×50, at the origin. Without this the placement assertions
/// below could agree about a blank page.
#[test]
fn test_identity_matrix_clips_to_the_box_at_the_origin() {
    let (x0, _y0, x1, y1, cov) = ink(&page_with_form("[0 0 50 50]", "[1 0 0 1 0 0]", false));
    assert!(cov > 0.05 && cov < 0.09, "expected ~50x50 of 200x200, got {cov:.4}");
    assert!(x0 <= 1, "the box starts at x=0, got {x0}");
    assert!(x1 <= 51, "and ends at x=50, got {x1}");
    // PDF y=0..50 is the BOTTOM of the page, so device rows 150..200.
    assert!(y1 >= 198, "the box is at the page bottom, got device y1={y1}");
}

/// **The case the issue names.** A translating `/Matrix` moves the box with
/// the content. Clipping before the matrix would leave the ink at the origin;
/// clipping after puts it where the form was placed.
#[test]
fn test_translating_matrix_moves_the_clip_with_the_content() {
    let (x0, y0, x1, y1, cov) = ink(&page_with_form("[0 0 50 50]", "[1 0 0 1 100 100]", false));
    assert!(cov > 0.05 && cov < 0.09, "still a 50x50 region, got {cov:.4}");
    assert!(
        x0 >= 99 && x1 <= 151,
        "the clip must travel with the form: device x {x0}..{x1}, expected ~100..150"
    );
    // PDF y 100..150 is device rows 50..100.
    assert!(y0 >= 49 && y1 <= 101, "device y {y0}..{y1}, expected ~50..100");
}

/// A scaling `/Matrix` scales the box too, so a 50×50 box at 2× covers
/// 100×100 — four times the area, not the same area moved.
#[test]
fn test_scaling_matrix_scales_the_clip_with_the_content() {
    let (_, _, x1, _, cov) = ink(&page_with_form("[0 0 50 50]", "[2 0 0 2 0 0]", false));
    assert!(
        cov > 0.22 && cov < 0.28,
        "a 50x50 box at 2x covers 100x100 of 200x200, got {cov:.4}"
    );
    assert!((98..=102).contains(&x1), "the scaled box ends at x=100, got {x1}");
}

/// The transparency-group variant, which takes a different path through the
/// renderer — the group is composited from its own pixmap — and must clip the
/// same way.
#[test]
fn test_transparency_group_clips_to_its_box_through_its_matrix() {
    let (x0, _, x1, _, cov) = ink(&page_with_form("[0 0 50 50]", "[1 0 0 1 100 100]", true));
    assert!(cov > 0.05 && cov < 0.09, "a grouped form clips to the same 50x50, got {cov:.4}");
    assert!(x0 >= 99 && x1 <= 151, "and to the same place: device x {x0}..{x1}");
}

/// The negative control for the whole file: with no `/BBox` clip to apply,
/// the same content covers the page. If this did not differ from the cases
/// above, none of them would be measuring the clip.
#[test]
fn test_box_larger_than_the_content_does_not_clip_it() {
    let (_, _, _, _, cov) = ink(&page_with_form("[0 0 200 200]", "[1 0 0 1 0 0]", false));
    assert!(cov > 0.9, "an enclosing box clips nothing, got {cov:.4}");
}
