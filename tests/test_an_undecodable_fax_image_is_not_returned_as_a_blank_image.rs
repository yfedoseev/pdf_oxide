//! A fax image whose data does not decode is an error, not a blank bitmap.
//!
//! ISO 32000-1:2008 §7.4.6, Table 11: CCITTFaxDecode data is coded per ITU-T
//! T.4/T.6 under the given parameters. Data that does not decode under them is
//! an error in the stream. Converting such an image returned `Ok` and an
//! all-white bitmap of the declared size, which a caller cannot tell from a
//! blank scan.

mod common;

use common::{obj, write_xref};
use pdf_oxide::PdfDocument;

/// One page drawing a 16 x 16, 1-bit DeviceGray Group 4 image whose data is
/// `data`.
fn page_with_fax_image(data: &[u8]) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
         /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>",
    );
    let content = b"q 64 0 0 64 20 20 cm /Im0 Do Q";
    off[4] = buf.len();
    buf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    buf.extend_from_slice(content);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    off[5] = buf.len();
    buf.extend_from_slice(
        format!(
            "5 0 obj\n<< /Type /XObject /Subtype /Image /Width 16 /Height 16 \
             /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /CCITTFaxDecode \
             /DecodeParms << /K -1 /Columns 16 /Rows 16 >> /Length {} >>\nstream\n",
            data.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(data);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_an_undecodable_fax_image_is_not_returned_as_a_blank_image() {
    // The first code is the extension code, which no coded row starts with.
    let doc = PdfDocument::from_bytes(page_with_fax_image(&[0x02, 0x02])).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(images.len(), 1, "the image is listed; its pixels are what fail");
    let image = &images[0];
    assert!(image.ccitt_params().is_some());
    match image.to_dynamic_image() {
        Ok(img) => panic!(
            "a fax image that did not decode came back as a {}x{} bitmap",
            img.width(),
            img.height()
        ),
        Err(e) => assert!(e.to_string().contains("could not be decoded"), "{e}"),
    }
    assert!(image.to_png_bytes().is_err(), "the PNG of an undecodable image was written");
    let path = std::env::temp_dir().join(format!("undecodable_fax_{}.png", std::process::id()));
    let saved = image.save_as_png(&path);
    let _ = std::fs::remove_file(&path);
    assert!(saved.is_err(), "an undecodable image was saved as a PNG");
}

/// **The control.** All-white rows that do decode still give an image: every
/// bit a vertical-0 code, one per row of the all-white line above.
#[test]
fn test_a_decodable_fax_image_still_converts() {
    let doc = PdfDocument::from_bytes(page_with_fax_image(&[0xFF, 0xFF])).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(images.len(), 1);
    let img = images[0].to_dynamic_image().unwrap().to_luma8();
    assert_eq!((img.width(), img.height()), (16, 16));
    assert!(img.pixels().all(|p| p.0[0] == 0xFF), "all-white rows decode to white");
    let path = std::env::temp_dir().join(format!("decodable_fax_{}.png", std::process::id()));
    let saved = images[0].save_as_png(&path);
    let reread = image::open(&path).map(|i| (i.width(), i.height()));
    let _ = std::fs::remove_file(&path);
    saved.unwrap();
    assert_eq!(reread.unwrap(), (16, 16), "the saved PNG holds the decoded image");
}
