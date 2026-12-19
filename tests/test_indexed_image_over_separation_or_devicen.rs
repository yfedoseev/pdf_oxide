//! An Indexed image over a Separation or DeviceN base reads its palette as
//! ink tints and paints them through the base's tint transform.
//!
//! ISO 32000-1:2008 §8.6.6.3: an Indexed palette entry is a colour in the
//! base space, `m` bytes for an `m`-component base. A Separation base has
//! one component and a DeviceN base one per colorant, and their colours are
//! the tint transform's output (§8.6.6.4-5). The palette was read as grey or
//! as four-byte CMYK and painted without the transform.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 10x10 page filled by a 1x1 Indexed image, hival 0, over `base`, with
/// palette `lookup` (hex). Object 6 is a Type 4 function taking two tints
/// (a, b) to RGB (1 - b, 1 - a, 1 - a): (1, 0) is red, (0, 1) is cyan.
fn page(base: &str, lookup: &str) -> Vec<u8> {
    let content = b"q 10 0 0 10 0 0 cm /Im Do Q";
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    let mut obj = |pdf: &mut Vec<u8>, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    obj(&mut pdf, b"<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut pdf, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut pdf,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /Contents 4 0 R \
          /Resources << /XObject << /Im 5 0 R >> >> >>",
    );
    let mut s = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    s.extend_from_slice(content);
    s.extend_from_slice(b"\nendstream");
    obj(&mut pdf, &s);
    let mut s = format!(
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
         /ColorSpace [/Indexed {base} 0 <{lookup}>] /Length 1 >>\nstream\n"
    )
    .into_bytes();
    s.push(0);
    s.extend_from_slice(b"\nendstream");
    obj(&mut pdf, &s);
    let program = "{ 1 exch sub exch 1 exch sub dup }";
    obj(
        &mut pdf,
        format!(
            "<< /FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1 0 1] /Length {} >>\nstream\n{program}\nendstream",
            program.len()
        )
        .as_bytes(),
    );
    let xref = pdf.len();
    let n = offsets.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn centre(pdf: Vec<u8>) -> (u8, u8, u8) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let i = (5 * img.width as usize + 5) * 4;
    (img.data[i], img.data[i + 1], img.data[i + 2])
}

#[test]
fn test_separation_base_runs_its_tint_transform() {
    // Tint 1 (byte FF) maps to RGB red; tint 0 to white.
    let base = "[/Separation /Spot /DeviceRGB << /FunctionType 2 /Domain [0 1] \
                /C0 [1 1 1] /C1 [1 0 0] /N 1 >>]";
    let (r, g, b) = centre(page(base, "FF"));
    assert!(r > 200 && g < 60 && b < 60, "red: {:?}", (r, g, b));
}

#[test]
fn test_devicen_base_reads_one_byte_per_colorant() {
    let base = "[/DeviceN [/InkA /InkB] /DeviceRGB 6 0 R]";
    let (r, g, b) = centre(page(base, "FF00"));
    assert!(r > 200 && g < 60 && b < 60, "red: {:?}", (r, g, b));
    let (r, g, b) = centre(page(base, "00FF"));
    assert!(r < 60 && g > 200 && b > 200, "cyan: {:?}", (r, g, b));
}
