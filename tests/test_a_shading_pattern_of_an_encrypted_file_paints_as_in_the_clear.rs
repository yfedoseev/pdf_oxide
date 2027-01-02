//! The data of a mesh shading and of a sampled function are streams, which an encrypted file
//! holds encrypted (ISO 32000-1:2008 §7.6.1). A shading pattern (§8.7.4.1) reads both in the
//! clear: it paints what it does in the same file without encryption.
#![cfg(all(feature = "rendering", feature = "signatures"))]

mod common;

use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page of 20 by 20 filled with a pattern: of a mesh of one triangle with a grey level at
/// each corner, or, `with_function`, with values that a sampled function makes a grey.
fn page(with_function: bool) -> Vec<u8> {
    let triangle = [0, 0, 0, 0, 0, 255, 0, 128, 0, 0, 255, 255];
    let function = if with_function { "/Function 7 0 R" } else { "" };
    let mesh = format!(
        "/ShadingType 4 /ColorSpace /DeviceGray /BitsPerCoordinate 8 /BitsPerComponent 8 \
         /BitsPerFlag 8 /Decode [0 20 0 20 0 1] {function}"
    );
    let sampled = "/FunctionType 0 /Domain [0 1] /Range [0 1] /Size [3] /BitsPerSample 8";
    common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Contents 4 0 R /Resources << \
              /Pattern << /P1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", b"/Pattern cs /P1 scn 0 0 20 20 re f")),
        (5, 0, b"<< /PatternType 2 /Shading 6 0 R >>".to_vec()),
        (6, 0, common::stream_body(&mesh, &triangle)),
        (7, 0, common::stream_body(sampled, &[200, 20, 120])),
    ])
}

fn pixels(document: &PdfDocument) -> Vec<u8> {
    let options = RenderOptions::with_dpi(72).as_raw();
    render_page(document, 0, &options).unwrap().data
}

#[test]
fn test_a_shading_pattern_of_an_encrypted_file_paints_as_in_the_clear() {
    for with_function in [false, true] {
        let plain = page(with_function);
        let expected = pixels(&PdfDocument::from_bytes(plain.clone()).unwrap());
        assert_ne!(expected, vec![255; 20 * 20 * 4], "{with_function}");
        let config =
            EncryptionConfig::new("user", "owner").with_algorithm(EncryptionAlgorithm::Aes256);
        let encrypted = DocumentEditor::from_bytes(plain)
            .unwrap()
            .save_to_bytes_with_options(SaveOptions::with_encryption(config))
            .unwrap();
        let document = PdfDocument::from_bytes(encrypted).unwrap();
        assert!(document.authenticate(b"user").unwrap());
        assert_eq!(pixels(&document), expected, "{with_function}");
    }
}
