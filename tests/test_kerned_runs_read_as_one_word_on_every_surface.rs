//! A word drawn as several kerned runs reads as one word on every surface.
//!
//! Chrome/Skia emits a line as consecutive `Tj` runs advanced by relative `Td`
//! moves, and a kerned pair makes the next run start a fraction of a point
//! inside the previous one's advance. ISO 32000-1:2008 §9.4.3 leaves how
//! strings are grouped to the producer; the word is what the glyph positions
//! say. `plain` and `words` join such seams; `lines` built its words span by
//! span with no step across a seam, and `structured` joined its spans with an
//! unconditional space and judged each fragment's role alone, so the last
//! digit of `811` became a separate `MarginalLabel` region.
//!
//! The fixture is the reported construct: Helvetica with explicit `/Widths`
//! at 9 pt, `TOTAL VALUE 811` as `(TOT)`, `(AL V)`, `(ALUE 81)`, `(1)`, each
//! `Td` 0.65 pt short of the previous run's advance.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const HELVETICA_WIDTHS: &str = "278 500 500 500 556 889 500 500 333 333 500 500 278 333 278 278 \
    556 556 556 556 556 556 556 556 556 556 278 500 500 500 500 500 500 667 667 667 722 667 556 \
    778 722 278 500 500 556 833 722 778 556 500 722 667 611 722 667 500 500 500 500 500 500 500 \
    500 500 500 556 556 500 556 556 278 556 556 222 222 500 222 833 556 556 556 500 333 500 278 \
    556 500 722 500 500 500";

fn kerned_runs() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        4,
        &format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 32 /LastChar 122 \
             /Widths [{HELVETICA_WIDTHS}] >>"
        ),
    );
    stream(
        &mut buf,
        &mut off,
        5,
        b"BT /F1 9 Tf 72 700 Td (TOT) Tj 17.35 0 Td (AL V) Tj 18.862 0 Td (ALUE 81) Tj \
          35.368 0 Td (1) Tj ET",
    );
    write_xref(&mut buf, &off);
    buf
}

fn words(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// **The premise.** The surfaces that already join the seams do.
#[test]
fn test_plain_and_words_read_the_kerned_line_whole() {
    let doc = PdfDocument::from_bytes(kerned_runs()).expect("open");
    assert_eq!(words(&doc.extract_text(0).expect("text")), "TOTAL VALUE 811");
    let w: Vec<String> = doc
        .extract_words(0)
        .expect("words")
        .into_iter()
        .map(|w| w.text)
        .collect();
    assert_eq!(w.join(" "), "TOTAL VALUE 811");
}

#[test]
fn test_lines_read_the_kerned_line_whole() {
    let doc = PdfDocument::from_bytes(kerned_runs()).expect("open");
    let lines: Vec<String> = doc
        .extract_text_lines(0)
        .expect("lines")
        .into_iter()
        .map(|l| words(&l.text))
        .collect();
    assert_eq!(lines, ["TOTAL VALUE 811"]);
}

#[test]
fn test_structured_reads_the_kerned_line_as_one_region() {
    let doc = PdfDocument::from_bytes(kerned_runs()).expect("open");
    let page = doc.extract_structured(0).expect("structured");
    let regions: Vec<(String, String)> = page
        .regions
        .iter()
        .map(|r| (format!("{:?}", r.kind), words(&r.text)))
        .collect();
    assert_eq!(regions, [("BodyBlock".to_string(), "TOTAL VALUE 811".to_string())]);
}
