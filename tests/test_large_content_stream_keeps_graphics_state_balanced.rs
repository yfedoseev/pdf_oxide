//! A form XObject cannot leave the page's graphics state changed.
//!
//! Over 256 KB, extraction runs only the regions of a content stream around
//! each `BT`, each starting at the nearest unmatched `q` before it and ending
//! at the matching `ET`. A figure that opens one `q` around everything and
//! closes it at the end of the stream has its `Q` outside every region, so the
//! state that `q` pushed was never popped. Drawn as a form, that stream handed
//! the leftover state back to the page, and the page's own `Q` then popped the
//! wrong level: every word the page drew afterwards kept the transform the page
//! had already closed. §8.10.1: a form is painted as if bracketed by `q`/`Q`,
//! so nothing it does to the graphics state outlives it.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

/// Graphics-only filler that pushes a stream past the pre-scan threshold.
fn filler() -> String {
    "0 0 m 1 1 l S\n".repeat(300 * 1024 / 14)
}

fn page_with(content: &[u8], form: Option<&[u8]>) -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] \
         /Resources << /Font << /F1 5 0 R >> /XObject << /Fm0 6 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, content);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    let form = form.unwrap_or(b"");
    off[6] = buf.len();
    buf.extend_from_slice(
        format!(
            "6 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 600 800] \
             /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n",
            form.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(form);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    write_xref(&mut buf, &off);
    buf
}

fn position_of(doc: &PdfDocument, word: &str) -> (f32, f32) {
    let spans = doc.extract_spans(0).expect("spans");
    let s = spans
        .iter()
        .find(|s| s.text.contains(word))
        .unwrap_or_else(|| panic!("{word} not extracted: {spans:?}"));
    (s.bbox.x, s.bbox.y)
}

fn near(got: (f32, f32), want: (f32, f32)) -> bool {
    (got.0 - want.0).abs() < 1.0 && (got.1 - want.1).abs() < 15.0
}

#[test]
fn test_page_text_after_a_large_form_keeps_its_position() {
    // The shape a plotting library writes: one `q` around the whole figure,
    // its tick labels first and hundreds of kilobytes of plot lines after, so
    // every text region lies in the first few kilobytes and the closing `Q`
    // at the very end lies outside all of them.
    let form = format!(
        "q\n0 0 0 RG\nq 1 0 0 -1 0 216 cm\n1 1 m 2 2 l S Q\n\
         0 0 0 rg BT /F1 8 Tf 20 50 Td (Tick) Tj ET\n{}Q\n",
        filler()
    );
    // The page scales the form inside its own `q`/`Q`, then draws the
    // footer at full size once that `Q` has closed.
    let content = b"q 0.5 0 0 0.5 0 0 cm /Fm0 Do Q\nBT /F1 12 Tf 100 100 Td (Footer) Tj ET\n";
    let doc = PdfDocument::from_bytes(page_with(content, Some(form.as_bytes()))).expect("open");
    let footer = position_of(&doc, "Footer");
    assert!(near(footer, (100.0, 100.0)), "Footer at {footer:?}");
}
