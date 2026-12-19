//! An image mask declaring `/BitsPerComponent 257` is rejected by the
//! separation renderer, not accepted as 1 because 257 wraps to 1 in a byte.
//!
//! ISO 32000-1:2008 §8.9.5 Table 89 (`docs/spec/pdf.md:14507`): "If
//! **ImageMask** is **true**, this entry is optional, but if specified, its
//! value shall be 1." The plate painter checks exactly that — `bpc != 1` is
//! skipped with a warning — but it narrowed the integer with `as u8` before
//! the comparison, so 257 became 1, 513 became 1, and 256 became 0. A mask
//! the specification calls malformed sailed through the gate written to stop
//! it, and its stream was expanded as a 1-bit stencil.
//!
//! The fixture is a 4x4 all-zero stencil (every sample paints under the
//! default `/Decode [0 1]`) drawn over the whole page in a Separation colour
//! at full tint. With `/BitsPerComponent 1` the plate carries the ink; with
//! 257 the mask is out of spec and the plate must stay empty.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::render_separation;

/// A 100x100 page painting a 4x4 image mask over the whole page in the
/// `/Spot` separation at tint 1, with `/BitsPerComponent` as given.
fn page_with_image_mask_bpc(bpc: &str) -> Vec<u8> {
    let content: &[u8] = b"/CS1 cs 1 scn q 100 0 0 100 0 0 cm /IM1 Do Q";
    // Four rows of four 1-bit samples, all 0: every pixel paints.
    let stencil: &[u8] = &[0x00, 0x00, 0x00, 0x00];

    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
          /Resources << /ColorSpace << /CS1 [/Separation /Spot /DeviceGray 5 0 R] >> \
          /XObject << /IM1 6 0 R >> >> >>"
            .to_vec(),
    ];
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(content);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);
    objs.push(b"<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [1] /C1 [0] >>".to_vec());
    let mut o6 = format!(
        "<< /Type /XObject /Subtype /Image /Width 4 /Height 4 /ImageMask true \
         /BitsPerComponent {bpc} /Length {} >>\nstream\n",
        stencil.len()
    )
    .into_bytes();
    o6.extend_from_slice(stencil);
    o6.extend_from_slice(b"\nendstream");
    objs.push(o6);

    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

fn spot_plate_centre(bpc: &str) -> u8 {
    let doc = PdfDocument::from_bytes(page_with_image_mask_bpc(bpc)).expect("open synthetic pdf");
    let plate = render_separation(&doc, 0, "Spot", 72).expect("render the Spot plate");
    let off = ((plate.height / 2) * plate.width + plate.width / 2) as usize;
    plate.data[off]
}

#[test]
fn test_a_bpc_of_257_is_not_read_as_1() {
    assert_eq!(
        spot_plate_centre("257"),
        0,
        "Table 89 allows only 1 for an image mask's /BitsPerComponent; 257 must be \
         rejected, and a plate that carries ink shows it was narrowed to 1 first"
    );
}

#[test]
fn test_a_bpc_of_513_is_not_read_as_1_either() {
    // 513 is 1 modulo 256 as well; the narrowing bug is not specific to 257.
    assert_eq!(spot_plate_centre("513"), 0);
}

#[test]
fn test_a_bpc_of_1_paints_the_plate() {
    // Control: the same stencil with the one legal value carries the ink, so
    // the empty plates above are the gate firing and not a fixture that never
    // reached it.
    assert_eq!(spot_plate_centre("1"), 255);
}
