//! Auto-OCR reads the fine print on a full-page scan.
//!
//! The auto path built its engine with the default detector resize, which
//! scales a page scan *down* until its longest side is 960 px. A 300 dpi
//! A4 scan (2480 x 3508) shrank to about 679 x 960, and text a few points
//! high — footnotes, fine print — fell below what the detector resolves.
//! The document-scan sizing keeps an image at its own pixel size instead
//! (only the longest side is capped, at 4000 px), which leaves such a scan
//! at full resolution.
//!
//! Model-gated like the other auto-OCR tests: runs with the `ocr-model-tests`
//! feature, and then fails, rather than skips, when the models are not
//! provisioned. Needs the renderer to rasterise the scan.
#![cfg(all(feature = "ocr", feature = "rendering"))]

use pdf_oxide::extractors::auto::{AutoExtractor, ExtractSource};
use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

fn models_present() -> bool {
    let d = AutoExtractor::model_cache_dir();
    d.join("det.onnx").is_file() && d.join("rec.onnx").is_file() && d.join("en_dict.txt").is_file()
}

fn pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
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

/// An A4 page of 4 pt text (legal fine print), as a vector page.
fn fine_print_page() -> Vec<u8> {
    let mut content = String::from("BT /F1 4 Tf 6 TL 60 780 Td\n");
    for _ in 0..8 {
        content.push_str("(SEE NOTE 12 ON PAGE 40 FOR THE TOTAL) Tj T*\n");
    }
    content.push_str("ET\n");
    pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ])
}

/// The same page as a 300 dpi scan: one image, no text layer.
fn scanned(vector: Vec<u8>) -> Vec<u8> {
    let doc = PdfDocument::from_bytes(vector).expect("parse");
    let mut opts = RenderOptions::default();
    opts.dpi = 300;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).expect("render");
    let rgb: Vec<u8> = img
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    let content = b"q 595 0 0 842 0 0 cm /Im1 Do Q\n";
    let mut image = format!(
        "<< /Type /XObject /Subtype /Image /Width {} /Height {} /ColorSpace /DeviceRGB \
         /BitsPerComponent 8 /Length {} >>\nstream\n",
        img.width,
        img.height,
        rgb.len()
    )
    .into_bytes();
    image.extend_from_slice(&rgb);
    image.extend_from_slice(b"\nendstream");
    let mut page_content = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    page_content.extend_from_slice(content);
    page_content.extend_from_slice(b"endstream");
    pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R \
           /Resources << /XObject << /Im1 5 0 R >> >> >>"
            .to_vec(),
        page_content,
        image,
    ])
}

#[test]
#[cfg_attr(not(feature = "ocr-model-tests"), ignore)]
fn test_auto_ocr_reads_four_point_text_on_a_300_dpi_scan() {
    assert!(
        models_present(),
        "OCR models absent at {} — run scripts/setup_ocr_models.sh or set PDF_OXIDE_MODEL_DIR",
        AutoExtractor::model_cache_dir().display()
    );
    let doc = PdfDocument::from_bytes(scanned(fine_print_page())).expect("parse scan");
    let pe = AutoExtractor::new().extract_page(&doc, 0).expect("extract");
    assert_eq!(pe.regions[0].source, ExtractSource::Ocr, "{:?}", pe.text);
    let up = pe.text.to_uppercase();
    let lines = up.matches("NOTE").count();
    assert!(lines >= 6, "fine print is read: {lines} of 8 lines found in {:?}", pe.text);
}
