//! The decode ceiling (256 MiB of samples) bounds what is inflated into a raw
//! sample buffer. A `/DCTDecode` image is not inflated into one on extraction: its
//! compressed bytes are returned as they are, so a large scan that is a JPEG of a few
//! hundred kilobytes must not be refused for what its dictionary says it would
//! occupy once decoded. (A Flate image of the same declared size is refused; see
//! `test_an_image_declared_over_the_decode_limit_is_refused_not_decoded.rs`.)

use pdf_oxide::PdfDocument;

fn jpeg() -> Vec<u8> {
    let img = image::GrayImage::from_fn(8, 8, |x, _| image::Luma([(x * 30) as u8]));
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90)
        .encode_image(&img)
        .expect("encode");
    out
}

/// One image whose dictionary declares `side` x `side` DeviceGray samples.
fn page(jpeg: &[u8], side: u32) -> Vec<u8> {
    let content = b"q 100 0 0 100 0 0 cm /Im1 Do Q\n";
    let mut pdf: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut off = [0usize; 6];
    let mut obj = |pdf: &mut Vec<u8>, id: usize, dict: &str, data: Option<&[u8]>| {
        off[id] = pdf.len();
        match data {
            None => pdf.extend_from_slice(format!("{id} 0 obj\n{dict}\nendobj\n").as_bytes()),
            Some(d) => {
                pdf.extend_from_slice(
                    format!("{id} 0 obj\n<< {dict} /Length {} >>\nstream\n", d.len()).as_bytes(),
                );
                pdf.extend_from_slice(d);
                pdf.extend_from_slice(b"\nendstream\nendobj\n");
            },
        }
    };
    obj(&mut pdf, 1, "<< /Type /Catalog /Pages 2 0 R >>", None);
    obj(&mut pdf, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>", None);
    obj(
        &mut pdf,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /XObject << /Im1 5 0 R >> >> >>",
        None,
    );
    obj(&mut pdf, 4, "", Some(content));
    obj(
        &mut pdf,
        5,
        &format!(
            "/Type /XObject /Subtype /Image /Width {side} /Height {side} \
             /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode"
        ),
        Some(jpeg),
    );
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for o in &off[1..] {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_jpeg_declared_over_the_decode_limit_is_still_extracted() {
    // 20,000 x 20,000 gray samples = 400 MB declared, over the ceiling.
    let doc = PdfDocument::from_bytes(page(&jpeg(), 20_000)).unwrap();
    let images = doc
        .extract_images(0)
        .expect("a JPEG is not refused for its declared size");
    assert_eq!(images.len(), 1, "the JPEG is returned");
}
