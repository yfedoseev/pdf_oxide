//! Classifying a page does not depend on its images being decodable.
//!
//! `gather_page_signals` — the "cheap per-page … preflight (— no OCR, no
//! rasterisation)" behind `classify_page` — calls `extract_images(page)`, which
//! **fully decodes every image on the page**. The loop that consumes them uses
//! only three things:
//!
//! ```ignore
//! if let Some(b) = im.bbox() { img_area += Self::rect_isect_area(b, …); }
//! let c = if im.ccitt_params().is_some() { Ccitt }
//!         else { match im.data() { ImageData::Jpeg(_) => Dct, _ => Other } };
//! ```
//!
//! `bbox()`, `ccitt_params()`, and a JPEG-vs-other test. All three are
//! metadata, available from the XObject dictionary and the CTM. The decode buys
//! nothing — and it cost ~160 ms on `bug1721218_reduced.pdf`, a single page
//! that produces no text at all, which is what an earlier report measures.
//!
//! ## Why this is a behavioural test and not a timing one
//!
//! A wall-clock assertion would be flaky and would not say *what* was wrong.
//! But a page whose image cannot be decoded exposes the same defect as a fact
//! about the answer: with the decode in the path, `extract_images` yields
//! nothing for it, `img_area` stays 0, and the page classifies as **`Empty`**.
//! Read from the dictionary instead and the area is known regardless, and the
//! page classifies as image-bearing — which is what it is.
//!
//! That is not a contrived case. A truncated or corrupt image stream is
//! ordinary damaged input, and "this page is a scan" is exactly the verdict a
//! caller needs for it — it is the page most likely to need OCR. Classifying it
//! `Empty` tells the caller there is nothing there.

use pdf_oxide::extractors::auto::PageKind;
use pdf_oxide::PdfDocument;

/// A one-page document covered by a single large image.
///
/// `decodable` chooses whether the image's stream is valid Flate or corrupt.
/// Everything else — `/Width`, `/Height`, `/Filter`, the `cm` that places it —
/// is identical, so the two differ only in whether the samples can be decoded.
fn image_page(decodable: bool) -> Vec<u8> {
    let raw: Vec<u8> = (0..(64u32 * 64 * 3)).map(|i| (i % 251) as u8).collect();
    let data = if decodable {
        // A minimal stored-mode zlib stream, so no compressor is needed.
        let mut z = vec![0x78u8, 0x01];
        for chunk in raw.chunks(65535) {
            let last = if chunk.len() < 65535 { 1u8 } else { 0 };
            z.push(last);
            z.extend((chunk.len() as u16).to_le_bytes());
            z.extend((!(chunk.len() as u16)).to_le_bytes());
            z.extend_from_slice(chunk);
        }
        let (mut a, mut b) = (1u32, 0u32);
        for &x in &raw {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        z.extend(((b << 16) | a).to_be_bytes());
        z
    } else {
        // Valid zlib header, then noise: inflate fails a few bytes in.
        let mut z = vec![0x78u8, 0x01];
        z.extend((0..400).map(|i| (i * 37 % 256) as u8));
        z
    };

    let content = b"q 500 0 0 500 50 50 cm /Im0 Do Q".to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 600] /Contents 4 0 R \
           /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        [
            format!(
                "<< /Type /XObject /Subtype /Image /Width 64 /Height 64 \
                 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode \
                 /Length {} >>\nstream\n",
                data.len()
            )
            .into_bytes(),
            data,
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(obj);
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

fn kind(decodable: bool) -> PageKind {
    let doc = PdfDocument::from_bytes(image_page(decodable)).expect("fixture parses");
    doc.classify_page(0).expect("classify").kind
}

/// **The premise.** The decodable page must classify as image-bearing, or the
/// assertion below is comparing two wrong answers.
#[test]
fn test_a_decodable_image_page_is_not_empty() {
    let k = kind(true);
    assert!(
        !matches!(k, PageKind::Empty),
        "a page covered by a decodable image classified as {k:?}; the fixture \
         is not exercising the image signals at all"
    );
}

/// The defect: the verdict must not change because the samples are corrupt.
#[test]
fn test_an_undecodable_image_page_classifies_the_same() {
    let good = kind(true);
    let bad = kind(false);
    assert_eq!(
        format!("{good:?}"),
        format!("{bad:?}"),
        "the same page classified {good:?} with decodable samples and {bad:?} \
         with corrupt ones. Its /Width, /Height, /Filter and placement are \
         identical — only the bytes differ. `gather_page_signals` decodes every \
         image to obtain an area it could read from the dictionary, so a page \
         whose image will not decode reports no image at all and is called \
         Empty. That is the page most likely to need OCR"
    );
}
