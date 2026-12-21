use super::*;

/// A page drawing an image directly and a form that draws a second
/// image and an inline one; each image stream holds `payload` bytes.
fn page_of_images(payload: usize) -> Vec<u8> {
    page_of_images_with(payload, "")
}

/// [`page_of_images`], the first image's dictionary carrying `extra`.
fn page_of_images_with(payload: usize, extra: &str) -> Vec<u8> {
    let data = vec![b'7'; payload];
    let data = String::from_utf8(data).unwrap();
    let page = "q 200 0 0 100 50 600 cm /Im0 Do Q\n\
                    0 0 m 612 792 l S BT /F1 9 Tf (Im0 Do) Tj ET\n\
                    q 1 0 0 1 10 20 cm /Fm0 Do Q";
    let form = "q 30 0 0 40 5 5 cm /Im1 Do Q \
                    q 8 0 0 6 100 100 cm BI /W 1 /H 1 /BPC 8 /CS /G /F /AHx ID 7F> EI Q";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /XObject << /Im0 5 0 R /Fm0 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{page}\nendstream", page.len()),
        format!(
            "<< /Type /XObject {extra} /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
                 /ColorSpace /DeviceGray /Filter /DCTDecode /Length {payload} >>\nstream\n{data}\nendstream"
        ),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] \
                 /Resources << /XObject << /Im1 7 0 R >> >> /Length {} >>\nstream\n{form}\nendstream",
            form.len()
        ),
        format!(
            "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
                 /ColorSpace /DeviceGray /Filter [/FlateDecode /DCTDecode] /Length {payload} >>\nstream\n{data}\nendstream"
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (n, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", n + 1).as_bytes());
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

/// Where a page's images are painted, and with which filters, is read
/// from the image dictionaries alone: no image stream is loaded to read
/// them. The placements are the unit square under each image's matrix,
/// a form's matrix and the inline image's included.
#[test]
fn test_image_placements_read_no_image_stream() {
    let doc = PdfDocument::from_bytes(page_of_images(4096)).unwrap();
    let placed = doc.image_placements(0);
    let found: Vec<(f32, f32, f32, f32, Vec<String>)> = placed
        .iter()
        .map(|p| (p.rect.x, p.rect.y, p.rect.width, p.rect.height, p.filters.clone()))
        .collect();
    let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert_eq!(
        found,
        vec![
            (50.0, 600.0, 200.0, 100.0, names(&["DCTDecode"])),
            (15.0, 25.0, 30.0, 40.0, names(&["FlateDecode", "DCTDecode"])),
            (110.0, 120.0, 8.0, 6.0, names(&["AHx"])),
        ]
    );
    let cache = doc.object_cache.lock_or_recover();
    for image in [ObjectRef::new(5, 0), ObjectRef::new(7, 0)] {
        assert!(cache.get(&image).is_none(), "image {image:?} was loaded");
    }
}

/// An image whose dictionary is longer than the bytes read for it is
/// loaded to read it, and placed as any other.
#[test]
fn test_an_image_with_a_long_dictionary_is_still_placed() {
    let long = format!("/Note ({})", "n".repeat(6000));
    let doc = PdfDocument::from_bytes(page_of_images_with(16, &long)).unwrap();
    let placed = doc.image_placements(0);
    assert_eq!(placed.len(), 3);
    assert_eq!(placed[0].filters, vec!["DCTDecode".to_string()]);
    assert!((placed[0].rect.width - 200.0).abs() < 1e-3, "{:?}", placed[0].rect);
}
