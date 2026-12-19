//! Two pages whose `/Font` resources are direct dictionaries, naming a font
//! `/F1` each but defining it differently, each read through their own font.
//!
//! Input: two pages. Each page's `/Resources /Font` is a direct dictionary
//! holding a direct font dictionary under `/F1`: Helvetica with
//! `/Differences [65 /B]` on page 1 and `/Differences [65 /C]` on page 2.
//! Both pages show `(A) Tj`.
//!
//! Expected: page 1 reads `B`, page 2 reads `C`. ISO 32000-1:2008 §7.8.3:
//! a resource dictionary maps resource names to the objects themselves, and
//! nothing requires a font dictionary to be indirect; §9.6.6.1: the
//! `/Differences` array decides which glyph a code selects. A resource name
//! is local to its resource dictionary, so a cache keyed by the name alone
//! serves page 2 with page 1's font.

mod common;

use pdf_oxide::PdfDocument;

fn two_pages() -> Vec<u8> {
    let font = |glyph: &str| {
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
             /Encoding << /Type /Encoding /Differences [65 /{glyph}] >> >>"
        )
    };
    let mut buf = Vec::new();
    let mut off = vec![0usize; 7];
    buf.extend_from_slice(b"%PDF-1.4\n");
    common::obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 {} >> >> /Contents 4 0 R >>",
            font("B")
        ),
    );
    common::stream(&mut buf, &mut off, 4, b"BT /F1 24 Tf 72 700 Td (A) Tj ET\n");
    common::obj(
        &mut buf,
        &mut off,
        5,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 {} >> >> /Contents 6 0 R >>",
            font("C")
        ),
    );
    common::stream(&mut buf, &mut off, 6, b"BT /F1 24 Tf 72 700 Td (A) Tj ET\n");
    common::write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_each_page_reads_its_own_inline_font() {
    let doc = PdfDocument::from_bytes(two_pages()).expect("parse");
    let first = doc.extract_text(0).expect("page 1");
    let second = doc.extract_text(1).expect("page 2");
    assert_eq!(first.trim(), "B", "page 1's /F1 maps code 65 to /B; got {first:?}");
    assert_eq!(
        second.trim(),
        "C",
        "page 2's /F1 is a different direct font dictionary mapping code 65 to /C; \
         reading `B` means page 1's font was served for the same resource name. \
         Got {second:?}"
    );
}
