//! A 16×16 one-bit image in `[/Indexed /DeviceGray 1 <00FF>]`, coded with
//! Group 4 (`/K -1`) fax, its left half black, is extracted and drawn with its
//! left half black; under `/BlackIs1 true` the halves change places.
//!
//! ISO 32000-1 §7.4.6, Table 11: under `/BlackIs1 false` a 0 sample is black,
//! under `true` a 1 sample is; §8.6.6.3: the samples index the lookup table,
//! here black (00) then white (FF). The coded bytes are shorter than the
//! image's samples: read as indices they fell short, and the image was
//! dropped from extraction and drawing.

use pdf_oxide::PdfDocument;

/// The Group 4 (ITU-T T.6) coding of 16 rows of black 8, white 8: the first
/// row against an imaginary white line, horizontal mode `001`, white 0
/// `00110101`, black 8 `000101`, then V0 `1` at the row's end; each later
/// row V0 three times; then the end-of-block code twice.
fn fax() -> Vec<u8> {
    let mut bits = String::from("001001101010001011");
    bits.push_str(&"111".repeat(15));
    bits.push_str(&"000000000001".repeat(2));
    while bits.len() % 8 != 0 {
        bits.push('0');
    }
    (0..bits.len())
        .step_by(8)
        .map(|i| u8::from_str_radix(&bits[i..i + 8], 2).unwrap())
        .collect()
}

fn pdf(black_is_1: bool) -> Vec<u8> {
    let fax = fax();
    let content = "q 100 0 0 100 0 0 cm /Im0 Do Q";
    let black = if black_is_1 { " /BlackIs1 true" } else { "" };
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        {
            let mut s = format!(
                "<< /Type /XObject /Subtype /Image /Width 16 /Height 16 /BitsPerComponent 1 \
                 /ColorSpace [/Indexed /DeviceGray 1 <00FF>] /Filter /CCITTFaxDecode \
                 /DecodeParms << /K -1 /Columns 16 /Rows 16{black} >> /Length {} >>\nstream\n",
                fax.len()
            )
            .into_bytes();
            s.extend_from_slice(&fax);
            s.extend_from_slice(b"\nendstream");
            s
        },
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter_mut().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(o);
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

/// Whether the extracted image's left half is black and its right half white
/// (`left_black`), or the other way round.
fn assert_halves(black_is_1: bool, left_black: bool) {
    let doc = PdfDocument::from_bytes(pdf(black_is_1)).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(images.len(), 1, "the image is extracted");
    let rgb = images[0].to_dynamic_image().expect("pixels").to_rgb8();
    assert_eq!(rgb.dimensions(), (16, 16));
    for y in 0..16 {
        for x in 0..16 {
            let black = (x < 8) == left_black;
            let v = rgb.get_pixel(x, y).0[0];
            assert_eq!(v < 128, black, "pixel ({x}, {y}) is {v}");
        }
    }
}

#[test]
fn test_a_group4_indexed_gray_fax_image_is_extracted_left_half_black() {
    assert_halves(false, true);
}

#[test]
fn test_a_group4_indexed_gray_fax_image_under_black_is_1_is_extracted_right_half_black() {
    assert_halves(true, false);
}

#[cfg(feature = "rendering")]
#[test]
fn test_a_group4_indexed_gray_fax_image_is_drawn_left_half_black() {
    use pdf_oxide::rendering::{render_page, RenderOptions};
    let doc = PdfDocument::from_bytes(pdf(false)).unwrap();
    let page = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("render");
    let (w, h) = (page.width as usize, page.height as usize);
    let at = |x: usize, y: usize| page.data[(y * w + x) * 4];
    for y in [h / 4, h / 2, 3 * h / 4] {
        assert!(at(w / 4, y) < 64, "the left half is black at row {y}");
        assert!(at(3 * w / 4, y) > 192, "the right half is white at row {y}");
    }
}
