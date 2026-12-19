//! Inline images that never reach an `EI` are read in time proportional to
//! the content stream, not once per `BI` over the rest of it.
//!
//! Input: one page whose content shows a line of text and then repeats
//! `BI /W 1 /H 1 /BPC 8 /CS /G ID x ` many times, with no `EI` anywhere after
//! it. The one sample byte of each image is followed by the next `BI`, not by
//! the `EI` the dictionary's size calls for, so each image's end has to be
//! searched for.
//!
//! Expected: once the end of the stream has been reached without finding an
//! `EI`, no later `BI` searches the same bytes again (taking the rest of the
//! stream as the image data, as other readers do, or remembering that no `EI`
//! follows), so both text and image extraction finish in time proportional
//! to the stream. Searching the whole tail again from every `BI` is quadratic:
//! tens of seconds in the default test profile for a few hundred kilobytes.
//!
//! ISO 32000-1:2008 §8.9.7: an inline image is `BI`, its parameters, `ID`, its
//! data, and `EI`; nothing requires a reader to search the stream more than
//! once for the `EI`. Annex C.1: past an implementation limit is an error,
//! not unbounded work.

mod common;

use pdf_oxide::PdfDocument;
use std::time::Duration;

const IMAGE: &str = "BI /W 1 /H 1 /BPC 8 /CS /G ID x ";

fn pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

/// A page showing "head text", then `images` inline images with no `EI`.
fn page(images: usize) -> Vec<u8> {
    let mut content = String::from("BT /F1 12 Tf 72 700 Td (head text) Tj ET\n");
    content.push_str(&IMAGE.repeat(images));
    content.push('\n');
    pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

#[test]
fn test_inline_images_with_no_end_marker_are_read_once() {
    // About 430 KB of content. A single pass is tens of milliseconds;
    // searching the tail from every `BI` is about 3·10⁹ byte comparisons.
    let images = 14_000;
    let doc = PdfDocument::from_bytes(page(images)).expect("open");
    let start = common::cost::thread_cpu();
    let _ = doc.extract_images(0);
    let took = common::cost::thread_cpu().saturating_sub(start);
    assert!(
        took < Duration::from_secs(2),
        "{images} inline images with no EI took {took:?} to extract"
    );
}

#[test]
fn test_inline_images_with_no_end_marker_leave_text_extraction_fast() {
    // Kept under 256 KB, the size at which text extraction first looks for
    // its text objects and reads only those.
    let images = 8_000;
    let doc = PdfDocument::from_bytes(page(images)).expect("open");
    let start = common::cost::thread_cpu();
    let text = doc.extract_text(0).expect("extract");
    let took = common::cost::thread_cpu().saturating_sub(start);
    assert!(
        took < Duration::from_secs(2),
        "{images} inline images with no EI took {took:?} to read for text"
    );
    assert!(text.contains("head text"), "{text:?}");
}
