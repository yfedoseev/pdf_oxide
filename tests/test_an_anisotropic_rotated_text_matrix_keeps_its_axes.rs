//! A rotated text matrix that scales its two axes differently keeps the
//! writing-axis scale on the advance and the across-axis scale on the size.
//!
//! A drawing tool sets its labels with `Tm [0 10.62 -17.4 0 x y]`: glyphs
//! advance up the page at 10.62 units per text-space unit and stand 17.4
//! tall. ISO 32000-1:2008 §9.4.4 transforms the displacement `(tx, 0)` by
//! the text matrix, so a run's length on the page is `tx · hypot(a, b)`;
//! the glyph's height is the across-axis image, `|ad − bc| / hypot(a, b)`.
//! The extractor took the x-components of both axes for the advance scale
//! (`hypot(a, c)` = 17.4) and the y-components for the size (`hypot(b, d)`
//! = 10.62) — right for an upright matrix, swapped for a rotated one — so
//! every label was 1.64× too long and its font size 0.61× too small; two
//! abutting runs of one label overlapped by 45 pt and were spaced as
//! separate words.

use pdf_oxide::PdfDocument;

/// Helvetica advances (AFM) for "Hello": H 722, e 556, l 222, l 222, o 556.
const HELLO_EM: f32 = 2.278;

fn page(tm: &str) -> Vec<u8> {
    build_page(&format!("BT /F1 1 Tf {tm} 300 300 Tm (Hello) Tj ET\n"))
}

fn build_page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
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

/// The one span of the page: (length along the writing axis, font size).
fn measure(tm: &str) -> (f32, f32) {
    let doc = PdfDocument::from_bytes(page(tm)).expect("opens");
    let spans = doc.extract_spans(0).expect("spans");
    let s = spans
        .iter()
        .find(|s| s.text.trim() == "Hello")
        .unwrap_or_else(|| panic!("no Hello span in {spans:?}"));
    // A rotated run's stored box is text-local: its length as `width`.
    (s.bbox.width, s.font_size)
}

fn assert_close(what: &str, got: f32, want: f32) {
    assert!((got - want).abs() <= 0.02 * want, "{what}: got {got}, want {want}");
}

#[test]
fn test_a_run_rotated_90_degrees_advances_by_the_writing_axis_scale() {
    let (len, size) = measure("0 10.62 -17.4 0");
    assert_close("length of a 90° run", len, HELLO_EM * 10.62);
    assert_close("size of a 90° run", size, 17.4);
}

#[test]
fn test_a_run_rotated_270_degrees_advances_by_the_writing_axis_scale() {
    let (len, size) = measure("0 -10.62 17.4 0");
    assert_close("length of a 270° run", len, HELLO_EM * 10.62);
    assert_close("size of a 270° run", size, 17.4);
}

#[test]
fn test_an_upright_anisotropic_run_is_unchanged() {
    let (len, size) = measure("10.62 0 0 17.4");
    assert_close("length of an upright run", len, HELLO_EM * 10.62);
    assert_close("size of an upright run", size, 17.4);
}

#[test]
fn test_an_obliqued_run_advances_by_its_x_scale() {
    // A synthetic italic: a shear of 0.3 on the across axis. The advance
    // is `a · tx`, untouched by the shear; the height is `d`.
    let (len, size) = measure("10 0 3 10");
    assert_close("length of an obliqued run", len, HELLO_EM * 10.0);
    assert_close("size of an obliqued run", size, 10.0);
}
