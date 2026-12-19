//! A colour space the page defines converts by its own definition (ISO 32000-1
//! §8.6.5, §8.6.6): a resource that is merely *named* `Lab` or `Separation`
//! does not make its colours Lab or a plain tint.

use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

fn page_with_space(resource: &str, space: &str, components: &str) -> Vec<u8> {
    let content =
        format!("/{resource} cs {components} sc BT /F1 12 Tf 72 700 Td (Coloured) Tj ET\n");
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 5 0 R >> /ColorSpace << /{resource} {space} >> >> \
             /Contents 4 0 R >>"
        )
        .into_bytes(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

fn colour_of(pdf: Vec<u8>) -> (f32, f32, f32) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let c = spans
        .iter()
        .find(|s| s.text.contains("Coloured"))
        .expect("span")
        .color;
    (c.r, c.g, c.b)
}

#[test]
fn test_a_lab_space_named_lab_keeps_its_a_and_b() {
    // L* 50, a* 80, b* 60: a strong red, not the grey L* alone would give.
    let (r, g, b) = colour_of(page_with_space(
        "Lab",
        "[/Lab << /WhitePoint [0.9505 1.0 1.089] /Range [-128 127 -128 127] >>]",
        "50 80 60",
    ));
    assert!(r > g + 0.2 && r > b + 0.2, "red, not grey: ({r}, {g}, {b})");
}

#[test]
fn test_a_separation_named_separation_converts_through_its_tint_transform() {
    // Tint 1 maps to red by the transform; "1 - tint" would give black.
    let (r, g, b) = colour_of(page_with_space(
        "Separation",
        "[/Separation /Spot /DeviceRGB << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [1 0 0] /N 1 >>]",
        "1",
    ));
    assert!(r > 0.8 && g < 0.2 && b < 0.2, "red ink: ({r}, {g}, {b})");
}

#[test]
fn test_a_device_space_still_uses_its_components() {
    let (r, g, b) = colour_of(page_with_space("CS0", "/DeviceRGB", "0.2 0.4 0.6"));
    assert!(
        (r - 0.2).abs() < 0.01 && (g - 0.4).abs() < 0.01 && (b - 0.6).abs() < 0.01,
        "({r}, {g}, {b})"
    );
}
