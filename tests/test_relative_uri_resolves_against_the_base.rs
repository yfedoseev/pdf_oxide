//! A relative link URI resolves against the document's URI base.
//!
//! ISO 32000-1 §12.6.4.7, Table 207: the catalog's `/URI /Base` "shall be
//! used to resolve relative URI references" in URI actions. The base was
//! read and never used, and a relative URI, having no scheme, failed the
//! safe-link check, so the link vanished from markdown and HTML.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn pdf(uri: &str, base: &str) -> Vec<u8> {
    let content = "BT /F1 12 Tf 20 100 Td (Chapter) Tj ET";
    let base_entry = if base.is_empty() {
        String::new()
    } else {
        format!("/URI << /Base ({base}) >>")
    };
    let objects = [
        format!("<< /Type /Catalog /Pages 2 0 R {base_entry} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        format!(
            "<< /Type /Annot /Subtype /Link /Rect [18 95 80 115] /A << /S /URI /URI ({uri}) >> >>"
        ),
    ];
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

fn markdown(uri: &str, base: &str) -> String {
    PdfDocument::from_bytes(pdf(uri, base))
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap()
}

#[test]
fn test_relative_uri_joins_the_base() {
    let md = markdown("chapter.html", "https://example.com/docs/");
    assert!(md.contains("[Chapter](https://example.com/docs/chapter.html)"), "{md}");
}

#[test]
fn test_root_relative_and_dot_segments() {
    let md = markdown("../img/a.html", "https://example.com/docs/guide/index.html");
    assert!(md.contains("(https://example.com/docs/img/a.html)"), "{md}");
    let md = markdown("/top.html", "https://example.com/docs/");
    assert!(md.contains("(https://example.com/top.html)"), "{md}");
}

/// **The controls.** An absolute URI is unchanged, and a relative one with
/// no base stays out of the output (the document's location is unknown).
#[test]
fn test_absolute_uri_and_no_base() {
    let md = markdown("https://other.org/x", "https://example.com/docs/");
    assert!(md.contains("(https://other.org/x)"), "{md}");
    let md = markdown("chapter.html", "");
    assert!(!md.contains("]("), "{md}");
}
