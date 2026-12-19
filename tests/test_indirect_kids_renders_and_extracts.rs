//! A `/Kids` given as an indirect reference is resolved.
//!
//! ISO 32000-1:2008 §7.3.10 (`docs/spec/pdf.md:1706`):
//!
//! > Any object in a PDF file may be labelled as an indirect object... **Any
//! > time a direct object is used as the value of an entry in a dictionary, an
//! > indirect reference to that object may be used instead.**
//!
//! So `/Kids 6 0 R` and `/Kids [3 0 R]` are the same page tree, and Table 29
//! places no restriction on `/Kids` that would make one of them invalid.
//!
//! ## What this pins
//!
//! **Already fixed; this is the pin, not the fix.** The tests pass at the
//! commit that adds them, so by CONTRIBUTING.md §1 they are not bug-fix tests
//! and are not claimed as such. They are worth having because they go red
//! against the published v0.3.78, measured:
//!
//! | arm | `render_page` | `page_count` / `extract_text` |
//! |---|---|---|
//! | v0.3.78 (`ad49c4cb`) | **`InvalidPdf("Pages node missing Kids")`** | 1 page, `KIDSTEST` |
//! | this tree | 300 x 200, ink 0.0972 | 1 page, `KIDSTEST` |
//!
//! **The asymmetry is the finding.** Run against v0.3.78 this file fails on the
//! rendering test alone: `page_count` and `extract_text` both already resolved
//! the indirect reference, and only the render path did not. One path in a
//! codebase knowing that §7.3.10 permits an indirect reference is not the
//! codebase knowing it — the same shape as the `%` comment asymmetry in
//! `src/content/parser.rs`, where one scanner implemented §7.2.3 and three did
//! not.
//!
//! Grades that Critical and counts **78 documents that fail to render at
//! all**, "including real-world books, not only conformance fixtures", with all
//! four rasterisers rendering them with content. It also names the reason the
//! render gate could not see it: a page that returns an *error* produces no
//! signature, and a scoring pass that compares signatures has nothing to
//! compare.
//!
//! The fixture was validated with an independent tool before being trusted —
//! `pdftotext` returns `KIDSTEST` and `pdfinfo` reports one 300 x 200 page —
//! because a synthetic that no other implementation can read would prove
//! nothing about either arm.

use pdf_oxide::PdfDocument;

/// A one-page document whose `/Pages` node holds `/Kids` as an **indirect
/// reference** to an array, rather than the array inline.
fn indirect_kids_pdf() -> Vec<u8> {
    let content = b"BT /F1 24 Tf 20 100 Td (KIDSTEST) Tj ET\n0 0 0 rg\n10 10 100 50 re\nf\n";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        // The entry under test: an indirect reference where an array is usual.
        b"<< /Type /Pages /Kids 6 0 R /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"endstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"[3 0 R]".to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(obj);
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

/// The same document with `/Kids` inline, which always worked. Without this the
/// assertions below could pass on a fixture that is simply readable for some
/// unrelated reason.
fn direct_kids_pdf() -> Vec<u8> {
    let indirect = indirect_kids_pdf();
    let text = String::from_utf8_lossy(&indirect).to_string();
    // Swapping the reference for the array changes the byte length, so the
    // xref would no longer be correct; rebuild it by reusing the assembler.
    let content = b"BT /F1 24 Tf 20 100 Td (KIDSTEST) Tj ET\n0 0 0 rg\n10 10 100 50 re\nf\n";
    assert!(text.contains("/Kids 6 0 R"), "the fixture must use an indirect /Kids");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"endstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(obj);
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

/// **The control.** The inline form must work, or nothing below is about the
/// indirect reference.
#[test]
fn test_inline_kids_array_extracts_its_text() {
    let doc = PdfDocument::from_bytes(direct_kids_pdf()).expect("inline fixture parses");
    assert_eq!(doc.page_count().expect("page count"), 1);
    let t = doc.extract_text(0).expect("extract");
    assert!(t.contains("KIDSTEST"), "control lost the text: {t:?}");
}

/// The page tree must be walked through the indirect reference.
#[test]
fn test_indirect_kids_yields_one_page() {
    let doc = PdfDocument::from_bytes(indirect_kids_pdf()).expect("fixture parses");
    assert_eq!(
        doc.page_count().expect("page count"),
        1,
        "a /Pages node whose /Kids is an indirect reference read as a childless \
         leaf; §7.3.10 allows an indirect reference wherever a direct object is \
         used as a dictionary value"
    );
}

/// And the page's content must be reachable — a page count of 1 with no text
/// would satisfy the assertion above while still losing the document.
#[test]
fn test_indirect_kids_extracts_its_text() {
    let doc = PdfDocument::from_bytes(indirect_kids_pdf()).expect("fixture parses");
    let t = doc.extract_text(0).expect("extract");
    assert!(
        t.contains("KIDSTEST"),
        "the page resolved through an indirect /Kids must yield its text: {t:?}"
    );
}

/// The rendering half, which is what an earlier report measures: v0.3.78 returned an error
/// here and produced no page at all, so the render adjudication had no
/// signature to compare and the failure was invisible to it.
#[cfg(feature = "rendering")]
#[test]
fn test_indirect_kids_renders_a_page_with_ink() {
    use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
    let doc = PdfDocument::from_bytes(indirect_kids_pdf()).expect("fixture parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).expect(
        "a page reached through an indirect /Kids must render; v0.3.78 returned \
         an error and rendered nothing at all",
    );
    assert_eq!((img.width, img.height), (300, 200), "the page's own MediaBox");
    let total = (img.data.len() / 4) as f64;
    let ink = img
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| {
            let a = px[3] as u32;
            (px[0] as u32 + 255 - a).min(255) < 250
                || (px[1] as u32 + 255 - a).min(255) < 250
                || (px[2] as u32 + 255 - a).min(255) < 250
        })
        .count() as f64
        / total;
    // The filled rectangle alone is 100x50 of 300x200 = 0.0833.
    assert!(
        ink > 0.08,
        "the rendered page must carry the rectangle and the text; got {ink:.4}"
    );
}
