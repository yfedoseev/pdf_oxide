use super::*;
use crate::extractors::{ColorSpace, ImageData, PdfImage, PixelFormat};

/// A page that draws a form holding one 16 x 16 image: large enough for
/// `extract_images`, too small for the embedding filter (32 x 32).
fn page_with_a_form_holding_a_small_image() -> PdfDocument {
    let form = "q 16 0 0 16 0 0 cm /Im0 Do Q";
    let draw = "q 1 0 0 1 0 0 cm /Fm0 Do Q";
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let bodies: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 50 50] \
              /Resources << /XObject << /Fm0 4 0 R >> >> /Contents 6 0 R >>"
            .to_vec(),
        [
            format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 50 50] \
                     /Resources << /XObject << /Im0 5 0 R >> >> /Length {} >>\nstream\n",
                form.len()
            )
            .into_bytes(),
            form.as_bytes().to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        [
            b"<< /Type /XObject /Subtype /Image /Width 16 /Height 16 \
                  /ColorSpace /DeviceGray /BitsPerComponent 8 /Length 256 >>\nstream\n"
                .to_vec(),
            vec![200u8; 256],
            b"\nendstream".to_vec(),
        ]
        .concat(),
        [
            format!("<< /Length {} >>\nstream\n", draw.len()).into_bytes(),
            draw.as_bytes().to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];
    for body in bodies {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        pdf.extend_from_slice(&body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len() + 1).as_bytes(),
    );
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len() + 1
        )
        .as_bytes(),
    );
    PdfDocument::from_bytes(pdf).expect("open")
}

/// The images cached from a form are those of the filter that read them:
/// a list read under the embedding filter, which leaves out small images,
/// is not handed to `extract_images`, nor `extract_images`' list to the
/// embedding filter, in either order.
#[test]
fn test_a_forms_cached_images_are_read_again_under_another_filter() {
    let doc = page_with_a_form_holding_a_small_image();
    let embed = ImageExtractFilter::markdown(None);
    assert_eq!(doc.extract_images_filtered(0, &embed).unwrap().len(), 0);
    assert_eq!(doc.extract_images(0).unwrap().len(), 1, "the small image is extracted");

    let doc = page_with_a_form_holding_a_small_image();
    assert_eq!(doc.extract_images(0).unwrap().len(), 1);
    assert_eq!(
        doc.extract_images_filtered(0, &embed).unwrap().len(),
        0,
        "the embedding filter leaves the small image out"
    );
}

/// The images cached from form XObjects are held within a byte budget:
/// decoded pixels of many large images are not kept without bound.
#[test]
fn test_cached_form_images_stay_within_a_byte_budget() {
    let mut cache = form_images_cache();
    let side = 1024u32;
    for id in 0..40u32 {
        let pixels = vec![0u8; (side * side * 3) as usize];
        let image = PdfImage::new(
            side,
            side,
            ColorSpace::DeviceRGB,
            8,
            ImageData::Raw {
                pixels,
                format: PixelFormat::RGB,
            },
        );
        cache.insert(
            FormImagesKey::of(ObjectRef::new(id + 1, 0), &ImageExtractFilter::default()),
            vec![image],
        );
    }
    let held: usize = (1..=40u32)
        .filter_map(|id| {
            cache
                .get(&FormImagesKey::of(ObjectRef::new(id, 0), &ImageExtractFilter::default()))
                .cloned()
        })
        .flatten()
        .map(|img| match img.data() {
            ImageData::Jpeg(b) => b.len(),
            ImageData::Raw { pixels, .. } => pixels.len(),
        })
        .sum();
    assert!(held <= FORM_IMAGES_CACHE_MAX_BYTES, "the cache holds {held} bytes of pixels");
    assert!(cache.len() >= 1, "the most recent form's images are kept");
}
