//! Flattening a document re-renders each page onto a page of the same shape,
//! and carries nothing the render does not need.
//!
//! `flatten_to_images` rebuilt the document through the image-to-document
//! builder, which lays an image out on its own default page size inside its
//! margins, keeps a PNG alpha channel as a soft mask, and declares its standard
//! font set on every page. An A4 page came back as a Letter page with the
//! render shrunk into the middle, an `/SMask` (transparency, which PDF/A-1
//! forbids and which is exactly what flattening exists to remove), twelve
//! unembedded fonts, and no document information.
//!
//! A rendered page is the crop box (ISO 32000-1:2008 §14.11.2) turned by
//! `/Rotate` (§7.7.3.3), so the flattened page is that extent, unrotated, with
//! the render drawn over all of it (§8.9.4: an image fills the unit square the
//! CTM maps onto the page).

#![cfg(feature = "rendering")]

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::compliance::{convert_to_pdf_a, validate_pdf_a, ErrorCode, PdfALevel};
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

/// Page 1: A4, painted blue — in a transparency group when `group`. Page 2:
/// Letter turned by `/Rotate 90`. The document information carries a title.
fn two_pages_with(group: bool) -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 8];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R {} >>",
            if group {
                "/Group << /S /Transparency >>"
            } else {
                ""
            }
        ),
    );
    stream(&mut buf, &mut off, 4, b"0 0 1 rg 0 0 595 842 re f");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate 90 /Contents 6 0 R >>",
    );
    stream(&mut buf, &mut off, 6, b"1 0 0 rg 100 100 200 200 re f");
    obj(&mut buf, &mut off, 7, "<< /Title (Kept title) >>");
    write_xref(&mut buf, &off);
    // `write_xref` writes no /Info; the trailer follows every offset, so
    // adding it there moves nothing.
    let s = String::from_utf8_lossy(&buf).replace("/Root 1 0 R >>", "/Root 1 0 R /Info 7 0 R >>");
    s.into_bytes()
}

fn two_pages() -> Vec<u8> {
    two_pages_with(false)
}

fn number(o: &Object) -> f32 {
    match o {
        Object::Integer(i) => *i as f32,
        Object::Real(r) => *r as f32,
        _ => panic!("not a number: {o:?}"),
    }
}

fn media_box(doc: &PdfDocument, page: usize) -> [f32; 4] {
    let page = doc.get_page(page).expect("page");
    let b = page
        .as_dict()
        .unwrap()
        .get("MediaBox")
        .expect("/MediaBox")
        .clone();
    let b = b.as_array().expect("array");
    [number(&b[0]), number(&b[1]), number(&b[2]), number(&b[3])]
}

fn close(a: [f32; 4], b: [f32; 4]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 0.5)
}

#[test]
fn test_flattened_pages_keep_their_shape_and_are_filled_by_the_render() {
    let doc = PdfDocument::from_bytes(two_pages()).expect("open");
    let flat = pdf_oxide::rendering::flatten_to_images(&doc, 72).expect("flatten");
    let f = PdfDocument::from_bytes(flat.clone()).expect("reopen");
    assert_eq!(f.page_count().unwrap(), 2);

    assert!(close(media_box(&f, 0), [0.0, 0.0, 595.0, 842.0]), "{:?}", media_box(&f, 0));
    // The rotated page's render is landscape; the flattened page is too, and
    // carries no /Rotate of its own.
    assert!(close(media_box(&f, 1), [0.0, 0.0, 792.0, 612.0]), "{:?}", media_box(&f, 1));
    for p in 0..2 {
        let page = f.get_page(p).unwrap();
        let d = page.as_dict().unwrap();
        assert!(d.get("Rotate").is_none(), "page {p} kept a /Rotate");
        let images = f.extract_images(p).expect("images");
        assert_eq!(images.len(), 1, "page {p}");
        let b = *images[0].bbox().expect("placed");
        let [_, _, w, h] = media_box(&f, p);
        assert!(
            close([b.x, b.y, b.width, b.height], [0.0, 0.0, w, h]),
            "page {p}: the render does not fill the page: {b:?}"
        );
    }

    let text = String::from_utf8_lossy(&flat);
    assert!(!text.contains("/SMask"), "a page render is opaque; no soft mask");
    assert!(!text.contains("/Font"), "a flattened page draws no text and declares no font");
}

#[test]
fn test_flattening_keeps_the_document_information() {
    let doc = PdfDocument::from_bytes(two_pages()).expect("open");
    let flat = pdf_oxide::rendering::flatten_to_images(&doc, 72).expect("flatten");
    let f = PdfDocument::from_bytes(flat).expect("reopen");
    let info = match f.trailer().as_dict().and_then(|t| t.get("Info")).cloned() {
        Some(Object::Reference(r)) => f.load_object(r).expect("info"),
        other => other.expect("/Info"),
    };
    let title = info
        .as_dict()
        .and_then(|d| d.get("Title"))
        .and_then(|t| t.as_string().map(<[u8]>::to_vec));
    assert_eq!(title.as_deref(), Some(&b"Kept title"[..]));
}

/// PDF/A-1b forbids transparency, so conversion flattens — and what it
/// produces must pass the same validation, not trade one error for three.
#[test]
fn test_pdf_a1b_conversion_by_flattening_validates() {
    let mut doc = PdfDocument::from_bytes(two_pages_with(true)).expect("open");
    let pre = validate_pdf_a(&doc, PdfALevel::A1b).expect("validate");
    assert!(
        pre.errors
            .iter()
            .any(|e| e.code == ErrorCode::TransparencyNotAllowed),
        "premise: the page group is transparency"
    );
    convert_to_pdf_a(&mut doc, PdfALevel::A1b).expect("convert");
    let post = validate_pdf_a(&doc, PdfALevel::A1b).expect("validate");
    let codes: Vec<_> = post.errors.iter().map(|e| e.code).collect();
    for bad in [
        ErrorCode::TransparencyNotAllowed,
        ErrorCode::FontNotEmbedded,
        ErrorCode::MissingXmpMetadata,
    ] {
        assert!(!codes.contains(&bad), "{bad:?} after conversion: {:?}", post.errors);
    }
}
