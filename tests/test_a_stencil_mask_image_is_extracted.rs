//! An image XObject that is a stencil mask (`/ImageMask true`) is extracted.
//!
//! ISO 32000-1 §8.9.6.2: a stencil mask is an image XObject of one bit per
//! sample and no colour space, painted with the current fill colour where its
//! samples say so. It is an image of the page: it was drawn but not listed by
//! `extract_images`.
//!
//! The page: an 8×8 uncompressed stencil mask whose left half paints, filled
//! black, drawn over the page.

use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    pdf_decoded("")
}

/// The page, the mask's dictionary carrying `decode` as well.
fn pdf_decoded(decode: &str) -> Vec<u8> {
    // Each row: four 0 samples then four 1 samples. Under the default
    // /Decode [0 1] a 0 sample paints (§8.9.6.2); under [1 0] a 1 sample does.
    let mask = [0x0Fu8; 8];
    let content = "q 0 g 80 0 0 80 10 10 cm /Im0 Do Q";
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        {
            let mut s = format!(
                "<< /Type /XObject /Subtype /Image /Width 8 /Height 8 /ImageMask true \
                 /BitsPerComponent 1 {decode} /Length {} >>\nstream\n",
                mask.len()
            )
            .into_bytes();
            s.extend_from_slice(&mask);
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
fn test_a_stencil_mask_image_is_extracted() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(images.len(), 1, "the stencil mask is extracted");
    assert_eq!((images[0].width(), images[0].height()), (8, 8));
}

/// The columns a stencil paints, read black in the extracted image.
fn painted_columns(decode: &str) -> Vec<u32> {
    let doc = PdfDocument::from_bytes(pdf_decoded(decode)).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(images.len(), 1);
    let gray = images[0].to_dynamic_image().expect("pixels").to_luma8();
    (0..8)
        .filter(|&x| {
            let black = gray.get_pixel(x, 0).0[0] < 128;
            for y in 0..8 {
                assert_eq!(gray.get_pixel(x, y).0[0] < 128, black, "column {x} is one tone");
            }
            black
        })
        .collect()
}

#[test]
fn test_a_stencil_mask_is_extracted_black_where_it_paints() {
    assert_eq!(painted_columns(""), [0, 1, 2, 3]);
}

#[test]
fn test_a_stencil_mask_under_a_reversed_decode_is_extracted_black_where_it_paints() {
    assert_eq!(painted_columns("/Decode [1 0]"), [4, 5, 6, 7]);
}

/// An inline image that is a stencil mask (`BI /IM true … ID … EI`, §8.9.7,
/// Table 93) is extracted as an XObject stencil is: black where it paints.
#[test]
fn test_an_inline_stencil_mask_is_extracted_black_where_it_paints() {
    let mut content = b"q 0 g 80 0 0 80 10 10 cm BI /W 8 /H 8 /IM true /BPC 1 ID ".to_vec();
    content.extend_from_slice(&[0x0Fu8; 8]);
    content.extend_from_slice(b" EI Q");
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(&content);
    stream.extend_from_slice(b"\nendstream");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
        stream,
    ];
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
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(images.len(), 1, "the inline stencil is extracted");
    let gray = images[0].to_dynamic_image().expect("pixels").to_luma8();
    let painted: Vec<u32> = (0..8)
        .filter(|&x| gray.get_pixel(x, 3).0[0] < 128)
        .collect();
    assert_eq!(painted, [0, 1, 2, 3]);
}
