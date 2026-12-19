//! A marked-content `/Alt` property is the alt text of the image it encloses.
//!
//! ISO 32000-1:2008 §14.9.3: besides a structure element, a marked-content
//! sequence's property list may carry `/Alt`, the alternate description of
//! what the sequence draws. An untagged page's `/Span << /Alt (...) >> BDC`
//! around an image was not read, so Markdown and HTML wrote the synthetic
//! `Image N from page M`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// An untagged page drawing one 40x40 image inside a `/Span` sequence whose
/// property list is `/Alt (alt)`.
fn pdf(alt: &str) -> Vec<u8> {
    pdf_with(&format!("/Span << /Alt ({alt}) >> BDC q 40 0 0 40 50 50 cm /Im0 Do Q EMC"), "")
}

/// The same page with `content` and extra `/Resources` entries.
fn pdf_with(content: &str, resources: &str) -> Vec<u8> {
    let pixels = vec![0x80u8; 40 * 40];
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
             /Resources << /XObject << /Im0 5 0 R >> {resources} >> >>"
        )
        .into_bytes(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        {
            let mut s = format!(
                "<< /Type /XObject /Subtype /Image /Width 40 /Height 40 /ColorSpace /DeviceGray \
                 /BitsPerComponent 8 /Length {} >>\nstream\n",
                pixels.len()
            )
            .into_bytes();
            s.extend_from_slice(&pixels);
            s.extend_from_slice(b"\nendstream");
            s
        },
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter_mut().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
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

fn options() -> ConversionOptions {
    ConversionOptions {
        include_images: true,
        embed_images: true,
        ..Default::default()
    }
}

#[test]
fn test_a_marked_content_alt_is_the_alt_text_of_its_image() {
    let doc = PdfDocument::from_bytes(pdf("A bar chart")).unwrap();
    let md = doc.to_markdown(0, &options()).unwrap();
    assert!(md.contains("![A bar chart]("), "{md}");
    let html = doc.to_html(0, &options()).unwrap();
    assert!(html.contains("alt=\"A bar chart\""), "{html}");
}

#[test]
fn test_a_marked_content_alt_in_a_named_properties_resource_is_the_alt_text() {
    let bytes = pdf_with(
        "/Span /MC0 BDC q 40 0 0 40 50 50 cm /Im0 Do Q EMC",
        "/Properties << /MC0 << /Alt (A pie chart) >> >>",
    );
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let md = doc.to_markdown(0, &options()).unwrap();
    assert!(md.contains("![A pie chart]("), "{md}");
}
