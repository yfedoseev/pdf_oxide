//! Rendering a colour space or function that contains itself ends.
//!
//! Colour spaces and functions may be indirect objects, so one can name itself:
//! a `/Separation` whose alternate space is the separation itself, a shading
//! `/Function` array that holds itself, a stitching function among its own
//! `/Functions`. Each was followed by the renderer calling itself again, with
//! no depth limit, until the stack ran out. Nesting is now bounded, the step
//! that exceeds it is reported, and the page renders.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 200 × 200 page with `resources`, drawing `content`, plus `extra`
/// objects (numbered by the caller, from 4; 6 is the content stream).
fn page(extra: &[(usize, &str)], resources: &str, content: &str) -> Vec<u8> {
    let mut objects: Vec<(usize, String)> = vec![
        (1, "<< /Type /Catalog /Pages 2 0 R >>".into()),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into()),
        (
            3,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources {resources} \
                 /Contents 6 0 R >>"
            ),
        ),
        (6, format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())),
    ];
    objects.extend(extra.iter().map(|(id, body)| (*id, (*body).to_string())));
    let size = objects.iter().map(|(id, _)| id + 1).max().unwrap_or(1);
    let mut offsets = vec![None; size];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    for (id, body) in &objects {
        offsets[*id] = Some(pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets[1..] {
        match off {
            Some(off) => pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes()),
            None => pdf.extend_from_slice(b"0000000000 65535 f \n"),
        }
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn renders(pdf: Vec<u8>) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    render_page(&doc, 0, &RenderOptions::default()).expect("renders");
}

const TINT: (usize, &str) = (7, "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0] /C1 [1 1 1] /N 1 >>");

#[test]
fn test_a_separation_that_is_its_own_alternate_renders() {
    renders(page(
        &[(5, "[/Separation /Spot 5 0 R 7 0 R]"), TINT],
        "<< /ColorSpace << /CS1 5 0 R >> >>",
        "/CS1 cs 0.5 scn 0 0 100 100 re f",
    ));
}

#[test]
fn test_a_shading_function_array_that_holds_itself_renders() {
    renders(page(
        &[
            (
                4,
                "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 200] \
                 /Function 5 0 R /Extend [true true] >>",
            ),
            (5, "[5 0 R]"),
        ],
        "<< /Shading << /Sh1 4 0 R >> >>",
        "/Sh1 sh",
    ));
}

/// A luminosity soft mask whose group draws a grey square.
const GROUP: &str = "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] \
     /Group << /S /Transparency /CS /DeviceGray >> /Length 20 >>\nstream\n0.5 g 0 0 50 50 re f\nendstream";

#[test]
fn test_a_mask_transfer_function_among_its_own_subfunctions_renders() {
    renders(page(
        &[
            (7, GROUP),
            (
                8,
                "<< /FunctionType 3 /Domain [0 1] /Functions [8 0 R] /Bounds [] /Encode [0 1] >>",
            ),
            (9, "<< /Type /Mask /S /Luminosity /G 7 0 R /TR 8 0 R >>"),
            (10, "<< /Type /ExtGState /SMask 9 0 R >>"),
        ],
        "<< /ExtGState << /GS0 10 0 R >> >>",
        "/GS0 gs 1 0 0 rg 0 0 100 100 re f",
    ));
}

#[test]
fn test_a_mask_backdrop_tint_among_its_own_subfunctions_renders() {
    renders(page(
        &[
            (
                7,
                "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                 /Group << /S /Transparency /CS [/DeviceN [/A /B /C /D /E] /DeviceCMYK 11 0 R] >> \
                 /Length 20 >>\nstream\n0.5 g 0 0 50 50 re f\nendstream",
            ),
            (
                11,
                "<< /FunctionType 3 /Domain [0 1] /Functions [11 0 R] /Bounds [] /Encode [0 1] >>",
            ),
            (9, "<< /Type /Mask /S /Luminosity /G 7 0 R /BC [1 1 1 1 1] >>"),
            (10, "<< /Type /ExtGState /SMask 9 0 R >>"),
        ],
        "<< /ExtGState << /GS0 10 0 R >> >>",
        "/GS0 gs 1 0 0 rg 0 0 100 100 re f",
    ));
}

#[test]
fn test_a_mask_transfer_function_listing_itself_twice_renders() {
    // Each level doubles: bounding depth alone would leave 2^depth steps.
    renders(page(
        &[
            (7, GROUP),
            (
                8,
                "<< /FunctionType 3 /Domain [0 1] /Functions [8 0 R 8 0 R] /Bounds [0.5] \
                 /Encode [0 1 0 1] >>",
            ),
            (9, "<< /Type /Mask /S /Luminosity /G 7 0 R /TR 8 0 R >>"),
            (10, "<< /Type /ExtGState /SMask 9 0 R >>"),
        ],
        "<< /ExtGState << /GS0 10 0 R >> >>",
        "/GS0 gs 1 0 0 rg 0 0 100 100 re f",
    ));
}
