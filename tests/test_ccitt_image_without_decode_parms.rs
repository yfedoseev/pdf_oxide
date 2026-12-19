//! A CCITT fax image with no `/DecodeParms` is decoded with Table 11's
//! defaults.
//!
//! ISO 32000-1 §7.4.6, Table 11: every CCITTFaxDecode parameter is optional
//! (`/K 0`, `/EndOfLine false`, `/EncodedByteAlign false`, `/BlackIs1
//! false`, …), so an image without `/DecodeParms` is Group 3 1-D with the
//! defaults; `/Columns` is the image width. Image extraction decoded only
//! when parameters were given, and otherwise kept the compressed bytes as
//! if they were pixels.

use pdf_oxide::PdfDocument;

/// A page drawing an 8×8 image whose rows are each white 2, black 3,
/// white 3, Group 3 1-D coded with no parameters.
fn pdf() -> Vec<u8> {
    // Per row: white 2 = 0111, black 3 = 10, white 3 = 1000 (ITU-T T.4),
    // ten bits; eight rows fill ten bytes exactly.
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
                "<< /Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceGray \
                 /BitsPerComponent 1 /Filter /CCITTFaxDecode /Length {} >>\nstream\n",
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
fn test_fax_image_without_parameters_is_decoded() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(images.len(), 1);
    let img = images[0].to_dynamic_image().unwrap().to_luma8();
    assert_eq!((img.width(), img.height()), (8, 8));
    for y in 0..8 {
        let row: Vec<bool> = (0..8).map(|x| img.get_pixel(x, y)[0] < 128).collect();
        assert_eq!(
            row,
            vec![false, false, true, true, true, false, false, false],
            "row {y}: dark pixels"
        );
    }
}
