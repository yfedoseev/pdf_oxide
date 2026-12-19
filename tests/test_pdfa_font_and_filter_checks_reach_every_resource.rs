//! PDF/A font, Unicode and filter checks reach every resource a page uses.
//!
//! A page draws from its `/Resources`, inherited when it has none (§7.7.3.4),
//! and from the resources of every Form XObject, Type 3 font and annotation
//! appearance inside it. The font check read only the page's own dictionary,
//! so a font used only inside a form, an appearance, or through inherited
//! resources passed unembedded. The Unicode requirement of the `u` levels
//! (ISO 19005-2 §6.2.11.7) and the filter restrictions — LZWDecode is not
//! permitted (§6.1.7.2), JPXDecode is not in PDF/A-1 (PDF 1.4) — were never
//! checked at all.

use pdf_oxide::compliance::{validate_pdf_a, ErrorCode, PdfALevel};
use pdf_oxide::PdfDocument;

const UNEMBEDDED: &str =
    "<< /Type /Font /Subtype /TrueType /BaseFont /Arial /Encoding /WinAnsiEncoding >>";

/// Objects numbered from 1: catalog, page tree, page, then `extra`.
fn pdf(pages_extra: &str, page_extra: &str, extra: &[String]) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!("<< /Type /Pages /Kids [3 0 R] /Count 1 {pages_extra} >>"),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {page_extra} >>"),
    ];
    objects.extend_from_slice(extra);
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

fn stream(dict: &str, data: &str) -> String {
    format!("<< {dict} /Length {} >>\nstream\n{data}\nendstream", data.len())
}

fn raises(bytes: Vec<u8>, level: PdfALevel, code: ErrorCode) -> bool {
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    validate_pdf_a(&doc, level)
        .unwrap()
        .errors
        .iter()
        .any(|e| e.code == code)
}

#[test]
fn test_an_unembedded_font_is_found_wherever_it_is_used() {
    let in_form = pdf(
        "",
        "/Resources << /XObject << /Fm1 4 0 R >> >>",
        &[
            stream("/Type /XObject /Subtype /Form /BBox [0 0 10 10] /Resources << /Font << /F1 5 0 R >> >>", "BT /F1 9 Tf (a) Tj ET"),
            UNEMBEDDED.to_string(),
        ],
    );
    let inherited = pdf("/Resources << /Font << /F1 4 0 R >> >>", "", &[UNEMBEDDED.to_string()]);
    let in_appearance = pdf(
        "",
        "/Resources << >> /Annots [4 0 R]",
        &[
            "<< /Type /Annot /Subtype /FreeText /Rect [0 0 10 10] /DA (/F1 9 Tf) /AP << /N 5 0 R >> >>".to_string(),
            stream("/Type /XObject /Subtype /Form /BBox [0 0 10 10] /Resources << /Font << /F1 6 0 R >> >>", "BT /F1 9 Tf (a) Tj ET"),
            UNEMBEDDED.to_string(),
        ],
    );
    let mut missed = Vec::new();
    for (name, bytes) in [
        ("form", in_form),
        ("inherited", inherited),
        ("appearance", in_appearance),
    ] {
        if !raises(bytes, PdfALevel::A2b, ErrorCode::FontNotEmbedded) {
            missed.push(name);
        }
    }
    assert!(missed.is_empty(), "unembedded font not reported: {missed:?}");
}

/// A composite font without `/ToUnicode` fails the `u` levels, not `b`.
#[test]
fn test_a_u_level_requires_unicode() {
    let bytes = || {
        pdf(
            "",
            "/Resources << /Font << /F1 4 0 R >> >>",
            &[
                "<< /Type /Font /Subtype /Type0 /BaseFont /X /Encoding /Identity-H /DescendantFonts [5 0 R] >>".to_string(),
                "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /X /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /FontDescriptor 6 0 R >>".to_string(),
                "<< /Type /FontDescriptor /FontName /X /Flags 4 /FontBBox [0 0 1 1] /ItalicAngle 0 /Ascent 1 /Descent 0 /CapHeight 1 /StemV 1 /FontFile2 7 0 R >>".to_string(),
                stream("", "x"),
            ],
        )
    };
    assert!(raises(bytes(), PdfALevel::A2u, ErrorCode::FontMissingToUnicode));
    assert!(!raises(bytes(), PdfALevel::A2b, ErrorCode::FontMissingToUnicode));
}

#[test]
fn test_lzw_and_jpx_filters() {
    let with_image = |filter: &str| {
        pdf(
            "",
            "/Resources << /XObject << /Im1 4 0 R >> >>",
            &[stream(
                &format!("/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /{filter}"),
                "x",
            )],
        )
    };
    assert!(raises(
        with_image("LZWDecode"),
        PdfALevel::A2b,
        ErrorCode::LzwCompressionNotAllowed
    ));
    assert!(raises(
        with_image("JPXDecode"),
        PdfALevel::A1b,
        ErrorCode::UnsupportedImageCompression
    ));
    assert!(!raises(
        with_image("JPXDecode"),
        PdfALevel::A2b,
        ErrorCode::UnsupportedImageCompression
    ));
}
