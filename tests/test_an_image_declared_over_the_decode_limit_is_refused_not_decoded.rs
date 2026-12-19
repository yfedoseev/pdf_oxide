//! An image whose declared size needs more samples than the decode ceiling
//! (256 MiB, `limits::MAX_SAMPLE_BUFFER_BYTES`) is refused by name, or reported as
//! skipped content naming the limit, whatever its filter: never a silent gap and
//! never an image. A Flate stream of zeros is a few hundred kilobytes however many
//! samples it expands to, so the stream's size says nothing about what decoding it
//! would take.
//!
//! That the refusal comes before the stream is inflated is pinned, by peak
//! allocation, in `test_an_oversized_image_is_refused_before_it_is_inflated.rs`;
//! these tests pin that the refusal is loud, in extraction and in rendering.

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;
use std::io::Write;

/// A page showing one `side` x `side` DeviceGray 8-bit Flate image of zeros.
/// The sample data is written through a compressor in chunks, so the test
/// itself never holds more than a megabyte of it.
fn document(side: u32) -> Vec<u8> {
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    let zeros = vec![0u8; 1 << 20];
    let mut remaining = u64::from(side) * u64::from(side);
    while remaining > 0 {
        let n = remaining.min(zeros.len() as u64) as usize;
        enc.write_all(&zeros[..n]).unwrap();
        remaining -= n as u64;
    }
    let data = enc.finish().unwrap();
    let content = b"q 200 0 0 200 20 20 cm /Im0 Do Q";
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let mut obj = |out: &mut Vec<u8>, body: &[u8]| {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    };
    obj(&mut out, b"<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut out, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut out,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 240 240] /Contents 4 0 R \
          /Resources << /XObject << /Im0 5 0 R >> >> >>",
    );
    let mut s = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    s.extend_from_slice(content);
    s.extend_from_slice(b"\nendstream");
    obj(&mut out, &s);
    let mut img = format!(
        "<< /Type /XObject /Subtype /Image /Width {side} /Height {side} /ColorSpace /DeviceGray \
         /BitsPerComponent 8 /Filter /FlateDecode /Length {} >>\nstream\n",
        data.len()
    )
    .into_bytes();
    img.extend_from_slice(&data);
    img.extend_from_slice(b"\nendstream");
    obj(&mut out, &img);
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len() + 1).as_bytes(),
    );
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len() + 1
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_an_image_over_the_decode_limit_is_refused_or_reported_by_name() {
    // 20000 x 20000 gray = 400 MB of samples, over the 256 MiB ceiling.
    let doc = PdfDocument::from_bytes(document(20_000)).unwrap();
    let outcome = doc.extract_images(0);
    // Refused by name, or left out and reported as skipped content that names
    // the image and the limit: never a silent gap, never an image.
    match outcome {
        Err(e) => assert!(e.to_string().contains("limit"), "{e}"),
        Ok(images) => {
            assert!(images.is_empty(), "{} image(s) came back", images.len());
            let reported: Vec<String> = doc
                .structured_warnings()
                .into_iter()
                .filter(|w| w.category == WarningCategory::ContentSkipped)
                .map(|w| w.message)
                .collect();
            assert!(
                reported
                    .iter()
                    .any(|m| m.contains("5 0 R") && m.contains("limit")),
                "the left-out image is reported with the limit: {reported:?}"
            );
        },
    }
}

#[test]
fn test_an_image_under_the_limit_still_decodes() {
    // Guard: 2000 x 2000 gray is 4 MB.
    let doc = PdfDocument::from_bytes(document(2_000)).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(images.len(), 1);
    assert_eq!((images[0].width(), images[0].height()), (2_000, 2_000));
}

/// The page renderer reads the same image through its own path: it must not
/// expand it either, and the page still renders (the rest of it is unaffected).
#[cfg(feature = "rendering")]
#[test]
fn test_rendering_a_page_with_an_image_over_the_decode_limit_reports_the_picture_it_leaves_out() {
    use pdf_oxide::rendering::{render_page, RenderOptions};
    let doc = PdfDocument::from_bytes(document(20_000)).unwrap();
    let rendered = render_page(&doc, 0, &RenderOptions::default());
    assert!(rendered.is_ok(), "the page still renders: {:?}", rendered.err());
    // And the picture that is missing from the page is reported, not silent.
    let reported: Vec<String> = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::ContentSkipped)
        .map(|w| w.message)
        .collect();
    assert!(
        reported.iter().any(|m| m.contains("limit")),
        "the skipped image is reported with the limit: {reported:?}"
    );
}
