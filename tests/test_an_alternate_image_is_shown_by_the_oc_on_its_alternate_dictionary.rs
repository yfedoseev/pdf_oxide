//! An image hidden by optional content shows the alternate whose alternate
//! dictionary carries a visible `/OC`.
//!
//! Page: 100 x 100 pt. Image 5 (blue, 1 x 1) fills the page and belongs to the
//! optional content group 8, which the default configuration turns OFF. Its
//! `/Alternates` is `[<< /Image 6 0 R /OC 9 0 R >>]`: the `/OC` is on the
//! alternate image dictionary, naming group 9, which is ON. Image 6 is red and
//! has no `/OC` of its own. The centre pixel is red (255, 0, 0).
//!
//! ISO 32000-1:2008 §8.9.5.4: "the first alternate containing an OC entry
//! specifying that its content should be visible shall be shown"; Table 91
//! defines `/OC` as an entry of the alternate image dictionary.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const TOL: i32 = 12;

fn build(objects: &[String]) -> Vec<u8> {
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

fn image(rgb: &str, extra: &str) -> String {
    format!(
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB \
         /BitsPerComponent 8 {extra} /Filter /ASCIIHexDecode /Length 7 >>\nstream\n{rgb}>\nendstream"
    )
}

fn alternate_page() -> Vec<u8> {
    let content = "q 100 0 0 100 0 0 cm /Im0 Do Q";
    build(&[
        "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [8 0 R 9 0 R] \
         /D << /OFF [8 0 R] >> >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        image("0000FF", "/OC 8 0 R /Alternates [ << /Image 6 0 R /OC 9 0 R >> ]"),
        image("FF0000", ""),
        "<< /Type /OCG /Name (Unused) >>".to_string(),
        "<< /Type /OCG /Name (Hidden) >>".to_string(),
        "<< /Type /OCG /Name (Shown) >>".to_string(),
    ])
}

#[test]
fn test_an_alternate_marked_visible_on_its_dictionary_replaces_the_hidden_image() {
    let doc = PdfDocument::from_bytes(alternate_page()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let i = (50 * img.width as usize + 50) * 4;
    let got = [
        i32::from(img.data[i]),
        i32::from(img.data[i + 1]),
        i32::from(img.data[i + 2]),
    ];
    let want = [255, 0, 0];
    assert!(
        got.iter().zip(want).all(|(g, w)| (g - w).abs() <= TOL),
        "the alternate whose dictionary /OC is ON must be shown; got {got:?}, \
         expected {want:?} (±{TOL})"
    );
}
