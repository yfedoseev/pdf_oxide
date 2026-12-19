//! A function's input is clipped to its domain and its output to its range.
//!
//! §7.10.1: "Input values passed to the function shall be clipped to the
//! domain, and output values ... shall be clipped to the range." The
//! exponential (Type 2) function evaluators read neither, so a tint transform
//! defined over `[0 0.5]` was extrapolated past it.

#![cfg(feature = "rendering")]

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A square filled at tint 1 in a spot colour whose tint transform maps
/// `[0 0.5]` linearly from black to white: clipped, tint 1 is 0.5, grey.
fn page() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 5];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
         /Resources << /ColorSpace << /CS0 [/Separation /Spot /DeviceGray \
         << /FunctionType 2 /Domain [0 0.5] /C0 [0] /C1 [1] /N 1 >>] >> >> \
         /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, b"/CS0 cs 1 scn 0 0 100 100 re f");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_tint_past_the_domain_is_clipped_to_it() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let centre = ((img.height / 2) * img.width + img.width / 2) as usize * 4;
    let grey = img.data[centre];
    assert!(
        (110..=145).contains(&grey),
        "tint 1 past a [0 0.5] domain painted {grey}, not the mid grey of 0.5"
    );
}
