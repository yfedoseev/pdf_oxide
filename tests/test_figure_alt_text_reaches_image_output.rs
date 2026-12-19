//! A tagged figure's alternate description is the image's alt text.
//!
//! ISO 32000-1 §14.9.3, Table 323: a structure element's `/Alt` is the
//! alternate description of the content it encloses, such as a `Figure`'s
//! image. Markdown and HTML always wrote a synthetic `Image N from page M`,
//! so the description the document provides was lost.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A tagged page drawing one 40×40 image inside marked content `MCID 0`,
/// which a `Figure` with `/Alt (alt)` owns; `alt` empty for no `/Alt`.
fn pdf(alt: &str) -> Vec<u8> {
    let content = "/Figure << /MCID 0 >> BDC q 40 0 0 40 50 50 cm /Im0 Do Q EMC";
    let pixels = vec![0x80u8; 40 * 40];
    let alt_entry = if alt.is_empty() {
        String::new()
    } else {
        format!("/Alt ({alt})")
    };
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R /MarkInfo << /Marked true >> >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
           /Resources << /XObject << /Im0 5 0 R >> >> /StructParents 0 >>"
            .to_vec(),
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
        b"<< /Type /StructTreeRoot /K 7 0 R /ParentTree 8 0 R >>".to_vec(),
        format!("<< /Type /StructElem /S /Figure /P 6 0 R /Pg 3 0 R /K 0 {alt_entry} >>")
            .into_bytes(),
        b"<< /Nums [0 [7 0 R]] >>".to_vec(),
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
fn test_markdown_image_takes_the_figure_alt() {
    let doc = PdfDocument::from_bytes(pdf("A bar chart")).unwrap();
    let md = doc.to_markdown(0, &options()).unwrap();
    assert!(md.contains("![A bar chart]("), "{md}");
}

#[test]
fn test_html_image_takes_the_figure_alt() {
    let doc = PdfDocument::from_bytes(pdf("A bar chart")).unwrap();
    let html = doc.to_html(0, &options()).unwrap();
    assert!(html.contains("alt=\"A bar chart\""), "{html}");
}

/// **The control.** Without `/Alt` the synthetic label stays.
#[test]
fn test_image_without_alt_keeps_its_label() {
    let doc = PdfDocument::from_bytes(pdf("")).unwrap();
    let md = doc.to_markdown(0, &options()).unwrap();
    assert!(md.contains("![Image 1 from page 1]("), "{md}");
}
