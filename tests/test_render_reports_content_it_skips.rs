//! Content the renderer leaves out is reported, not only logged.
//!
//! An image that cannot be decoded, or a form XObject past the nesting limit
//! a self-referential file forces, is skipped so the rest of the page still
//! renders. That is the right recovery; doing it silently is not. The notice
//! went to `log::warn!`, which is off unless the host installs a logger —
//! none of this crate's own binaries does — so a caller got a page with a
//! hole in it and no way to know. It is now a structured warning on
//! the document that was rendered.

#![cfg(feature = "rendering")]

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::rendering::{PageRenderer, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page drawing an image whose DCT data is not a JPEG, and a form XObject
/// that draws itself.
fn page() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
         /Resources << /XObject << /Im0 5 0 R /Fm0 6 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, b"q 100 0 0 100 10 10 cm /Im0 Do Q /Fm0 Do");
    off[5] = buf.len();
    let junk = b"this is not a jpeg stream at all";
    buf.extend_from_slice(
        format!(
            "5 0 obj\n<< /Type /XObject /Subtype /Image /Width 16 /Height 16 \
             /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>\n\
             stream\n",
            junk.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(junk);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    off[6] = buf.len();
    let body = b"/Fm0 Do";
    buf.extend_from_slice(
        format!(
            "6 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 200 200] \
             /Resources << /XObject << /Fm0 6 0 R >> >> /Length {} >>\nstream\n",
            body.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(body);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    write_xref(&mut buf, &off);
    buf
}

fn skipped(doc: &PdfDocument) -> Vec<String> {
    doc.take_structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::ContentSkipped)
        .map(|w| w.message)
        .collect()
}

#[test]
fn test_an_undecodable_image_is_reported() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    PageRenderer::new(RenderOptions::default())
        .render_page(&doc, 0)
        .expect("the rest of the page still renders");
    let notes = skipped(&doc);
    assert!(
        notes.iter().any(|m| m.contains("Im0")),
        "no notice names the skipped image: {notes:?}"
    );
}

#[test]
fn test_a_self_drawing_form_is_reported() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    PageRenderer::new(RenderOptions::default())
        .render_page(&doc, 0)
        .expect("render");
    let notes = skipped(&doc);
    assert!(
        notes.iter().any(|m| m.to_lowercase().contains("form")),
        "no notice for the form cut off at the nesting limit: {notes:?}"
    );
}

/// A shading whose function has a `/FunctionType` §7.10.1 does not define
/// (only 0, 2, 3 and 4 exist). The shading still paints, from the raw
/// inputs, and that substitution is reported.
fn page_with_an_undefined_function_type() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 5];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
         /Resources << /Shading << /Sh0 << /ShadingType 2 /ColorSpace /DeviceRGB \
         /Coords [0 0 100 0] /Function << /FunctionType 7 /Domain [0 1] >> >> >> >> \
         /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, b"/Sh0 sh");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_an_undefined_function_type_is_reported() {
    let doc = PdfDocument::from_bytes(page_with_an_undefined_function_type()).expect("open");
    PageRenderer::new(RenderOptions::default())
        .render_page(&doc, 0)
        .expect("render");
    let notes = skipped(&doc);
    assert!(
        notes.iter().any(|m| m.contains("FunctionType")),
        "no notice for the undefined function type: {notes:?}"
    );
}

/// A fill in a colour space the specification does not define (§8.6.3 lists
/// the families). The renderer paints the first component as grey, and says
/// so.
fn page_with_an_undefined_colour_space() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 5];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
         /Resources << /ColorSpace << /CS0 [/Bogus 3] >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, b"/CS0 cs 0.5 scn 10 10 50 50 re f");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_an_undefined_colour_space_is_reported() {
    let doc = PdfDocument::from_bytes(page_with_an_undefined_colour_space()).expect("open");
    PageRenderer::new(RenderOptions::default())
        .render_page(&doc, 0)
        .expect("render");
    let notes = skipped(&doc);
    assert!(
        notes.iter().any(|m| m.contains("Bogus")),
        "no notice for the undefined colour space: {notes:?}"
    );
}
