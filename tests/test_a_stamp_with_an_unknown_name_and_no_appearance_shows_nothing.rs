//! A rubber stamp with no appearance stream whose `/Name` is not one of the
//! standard stamp names shows nothing, and its name is not page text.
//!
//! ISO 32000-1:2008 Table 181: a reader provides predefined appearances for
//! the standard names (`Approved` … `ForPublicRelease`); any other name is an
//! icon of the application that made it. With no `/AP` there is no glyph of
//! that icon to read, so writing the name out as a stamp put a word on the
//! page that the page never showed.

use pdf_oxide::PdfDocument;

/// A 400 × 500 page that reads one line, with `annot` as its one annotation.
fn page(annot: &str) -> Vec<u8> {
    page_with(annot, None)
}

/// The page, with `extra` as object 7 when given.
fn page_with(annot: &str, extra: Option<&str>) -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 400 Td (Body text of the page.) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 500] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        annot.to_string(),
    ];
    let objects: Vec<String> = objects
        .into_iter()
        .chain(extra.map(str::to_string))
        .collect();
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

const UNKNOWN: &str =
    "<< /Type /Annot /Subtype /Stamp /Name /viewerIcon /Contents () /Rect [100 100 260 160] >>";
const STANDARD: &str =
    "<< /Type /Annot /Subtype /Stamp /Name /Confidential /Rect [100 100 260 160] >>";

#[test]
fn test_an_unknown_stamp_name_is_not_page_text() {
    let doc = PdfDocument::from_bytes(page(UNKNOWN)).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        assert!(!out.contains("viewerIcon"), "{surface}: {out}");
        assert!(out.contains("Body text of the page."), "{surface}: {out}");
    }
}

#[test]
fn test_a_standard_stamp_name_is_still_read() {
    let text = PdfDocument::from_bytes(page(STANDARD))
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("CONFIDENTIAL"), "{text}");
}

#[cfg(feature = "rendering")]
#[test]
fn test_an_unknown_stamp_name_draws_nothing() {
    use pdf_oxide::rendering::{render_page, RenderOptions};
    let doc = PdfDocument::from_bytes(page(UNKNOWN)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let mut ink = 0;
    for y in 100..160 {
        for x in 100..260 {
            let i = ((h - 1 - y) * w + x) * 4;
            if img.data[i] < 240 || img.data[i + 1] < 240 || img.data[i + 2] < 240 {
                ink += 1;
            }
        }
    }
    assert_eq!(ink, 0, "the stamp drew a label for a name it has no appearance for");
}

/// With an appearance of its own, a stamp of an unknown name shows it, and
/// the appearance's text is read: §12.5.5, `/AP` takes precedence over
/// `/Name`.
#[test]
fn test_an_unknown_stamp_with_an_appearance_reads_its_appearance() {
    let ap = "BT /F1 12 Tf 10 20 Td (Reviewed) Tj ET";
    let form = format!(
        "<< /Type /XObject /Subtype /Form /BBox [0 0 160 60] \
         /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n{ap}\nendstream",
        ap.len()
    );
    let annot = "<< /Type /Annot /Subtype /Stamp /Name /viewerIcon /Rect [100 100 260 160] \
                 /AP << /N 7 0 R >> >>";
    let text = PdfDocument::from_bytes(page_with(annot, Some(&form)))
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("Reviewed"), "{text}");
    assert!(!text.contains("viewerIcon"), "{text}");
}
