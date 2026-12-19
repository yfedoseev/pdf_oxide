//! A one-bit image in an `/Indexed` colour space, coded with
//! `/CCITTFaxDecode`, is extracted with its pixels (its drawing is tested with
//! the Group 4 case, whose coded bytes are too few to pass as samples).
//!
//! ISO 32000-1 §8.6.6.3: an Indexed image's samples are indices into its
//! lookup table, here two entries (black, white) at one bit per sample; §7.4.6
//! decodes the fax stream to those samples whatever the colour space. The same
//! image in `/DeviceGray` was extracted and drawn; in `/Indexed` it was
//! dropped from both.
//!
//! The page: an 8×8 image whose rows are each white 2, black 3, white 3,
//! Group 3 1-D coded, its lookup table black then white, drawn over the page.

use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    // Per row: white 2 = 0111, black 3 = 10, white 3 = 1000 (ITU-T T.4),
    // ten bits; eight rows fill ten bytes exactly. Under the default
    // `/BlackIs1 false` a white run decodes to 1 samples and a black run to 0
    // (§7.4.6, Table 11): index 1 is white and index 0 black, as in DeviceGray.
    let fax = [0x7Au8, 0x1E, 0x87, 0xA1, 0xE8, 0x7A, 0x1E, 0x87, 0xA1, 0xE8];
    let content = "q 80 0 0 80 10 10 cm /Im0 Do Q";
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        {
            let mut s = format!(
                "<< /Type /XObject /Subtype /Image /Width 8 /Height 8 \
                 /ColorSpace [/Indexed /DeviceRGB 1 <000000FFFFFF>] /BitsPerComponent 1 \
                 /Filter /CCITTFaxDecode /Length {} >>\nstream\n",
                fax.len()
            )
            .into_bytes();
            s.extend_from_slice(&fax);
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

#[test]
fn test_an_indexed_fax_image_is_extracted() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(images.len(), 1, "the image is extracted");
    assert_eq!((images[0].width(), images[0].height()), (8, 8));
    // Each row: white 2, black 3, white 3, as coded.
    let rgb = images[0].to_dynamic_image().expect("pixels").to_rgb8();
    for y in 0..8 {
        for x in 0..8 {
            let black = (2..5).contains(&x);
            let v = rgb.get_pixel(x, y).0[0];
            assert_eq!(v < 128, black, "pixel ({x}, {y}) is {v}");
        }
    }
}
