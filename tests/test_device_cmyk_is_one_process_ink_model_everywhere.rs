//! A DeviceCMYK colour without a colour profile is drawn by one process-ink
//! model, the same for a fill and an image.
//!
//! ISO 32000-1:2008 §10.3.5 gives `red = 1.0 − min(1.0, cyan + black)` for
//! converting between device spaces, which draws 100% cyan as `#00FFFF` and
//! 100% black as `#000000`. Displaying readers convert through a model of
//! press inks instead (pdf.js, pdfium and MuPDF each do), and so does this
//! crate: 100% cyan is `#00ADEF` and 100% black `#231F20`. The departure is
//! deliberate, and these tests pin it so a colour reads the same whichever
//! operator draws it.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 300 × 100 page: a cyan fill on the left third, a 2 × 1 cyan/black
/// image in the middle third, and a black fill on the right third.
fn page() -> Vec<u8> {
    let content = "1 0 0 0 k 0 0 100 100 re f \
                   q 100 0 0 100 100 0 cm /Im0 Do Q \
                   0 0 0 1 k 200 0 100 100 re f";
    let image = [255u8, 0, 0, 0, 0, 0, 0, 255];
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] /Contents 4 0 R \
          /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_vec(),
    ];
    let stream = |dict: &str, body: &[u8]| {
        let mut s = format!("<< {dict} /Length {} >>\nstream\n", body.len()).into_bytes();
        s.extend_from_slice(body);
        s.extend_from_slice(b"\nendstream");
        s
    };
    objects.push(stream("", content.as_bytes()));
    objects.push(stream(
        "/Type /XObject /Subtype /Image /Width 2 /Height 1 /ColorSpace /DeviceCMYK \
         /BitsPerComponent 8",
        &image,
    ));
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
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

fn pixels() -> impl Fn(usize, usize) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    move |x, y| {
        let i = (y * img.width as usize + x) * 4;
        [img.data[i], img.data[i + 1], img.data[i + 2]]
    }
}

fn near(px: [u8; 3], want: [u8; 3]) -> bool {
    px.iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 2)
}

const CYAN: [u8; 3] = [0x00, 0xAD, 0xEF];
const BLACK: [u8; 3] = [0x23, 0x1F, 0x20];

#[test]
fn test_full_cyan_is_the_process_ink_in_a_fill_and_an_image() {
    let at = pixels();
    assert!(near(at(50, 50), CYAN), "fill {:?}", at(50, 50));
    assert!(near(at(125, 50), CYAN), "image {:?}", at(125, 50));
}

#[test]
fn test_full_black_is_the_process_ink_in_a_fill_and_an_image() {
    let at = pixels();
    assert!(near(at(250, 50), BLACK), "fill {:?}", at(250, 50));
    assert!(near(at(175, 50), BLACK), "image {:?}", at(175, 50));
}
