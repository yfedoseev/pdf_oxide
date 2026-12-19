//! A required parameter that is missing is reported, not filled silently.
//!
//! ISO 32000-1 gives some parameters no default. Table 105: the font and its
//! size have no initial value, so text shown before any `Tf` has neither.
//! Table 144: a soft mask's /S is required. The code put a plausible value in
//! each place and said nothing; it now reports what it chose.

use pdf_oxide::PdfDocument;

/// A one-page document whose page has `content` and `resources`, plus `extra`
/// objects numbered from 5.
fn pdf(content: &str, resources: &str, extra: &[&str]) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << {resources} >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    objects.extend(extra.iter().map(|s| s.to_string()));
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

fn sections(doc: &PdfDocument) -> Vec<&'static str> {
    doc.structured_warnings()
        .iter()
        .filter_map(|w| w.spec_section)
        .collect()
}

#[test]
fn test_text_before_any_tf_is_reported() {
    let doc = PdfDocument::from_bytes(pdf("BT 10 50 Td (Hello) Tj ET", "", &[])).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Hello"), "the text is still extracted: {text}");
    assert!(sections(&doc).contains(&"9.3.1"), "{:?}", doc.structured_warnings());
}

/// **The control.** Text after a `Tf` raises nothing.
#[test]
fn test_text_after_tf_is_not_reported() {
    let doc = PdfDocument::from_bytes(pdf(
        "BT /F1 10 Tf 10 50 Td (Hello) Tj ET",
        "/Font << /F1 5 0 R >>",
        &["<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"],
    ))
    .unwrap();
    doc.extract_text(0).unwrap();
    assert!(!sections(&doc).contains(&"9.3.1"), "{:?}", doc.structured_warnings());
}

#[cfg(feature = "rendering")]
mod soft_mask {
    use super::*;
    use pdf_oxide::rendering::{render_page, RenderOptions};

    /// A red square under an ExtGState whose soft mask is `mask_entries`
    /// over a form that paints its left half.
    fn masked(mask_entries: &str) -> Vec<u8> {
        let form = "0 0 50 100 re f";
        pdf(
            "/M gs 1 0 0 rg 0 0 100 100 re f",
            &format!("/ExtGState << /M << /SMask << {mask_entries} /G 5 0 R >> >> >>"),
            &[&format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                 /Group << /S /Transparency >> /Length {} >>\nstream\n{form}\nendstream",
                form.len()
            )],
        )
    }

    #[test]
    fn test_soft_mask_without_s_is_reported_and_drawn_as_alpha() {
        let doc = PdfDocument::from_bytes(masked("/Type /Mask")).unwrap();
        let without = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
        assert!(sections(&doc).contains(&"11.6.5.2"), "{:?}", doc.structured_warnings());
        let alpha = PdfDocument::from_bytes(masked("/Type /Mask /S /Alpha")).unwrap();
        let with = render_page(&alpha, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
        assert_eq!(without.data, with.data);
        assert!(!sections(&alpha).contains(&"11.6.5.2"));
    }
}
