//! A coloured citation number at the end of a prose line, drawn as runs of
//! its own with the rest of its line after it, is read on its line. A page
//! with no table read the runs at the right margin as a table's stub label
//! and promoted them lines early.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] = b"BT /F1 9.96 Tf \
1 0 0 1 72 700.00 Tm (the orchard pebble bridge window ladder river lantern willow valley basket garden meadow harbour candle season) Tj \
1 0 0 1 72 687.45 Tm (the orchard pebble bridge window ladder river lantern willow valley basket garden meadow harbour candle season) Tj \
1 0 0 1 72 674.90 Tm (the orchard pebble bridge window ladder river lantern willow valley basket garden meadow harbour candle season) Tj \
1 0 0 1 72 662.35 Tm (the orchard pebble bridge window ladder river lantern willow valley basket garden meadow harbour candle season) Tj \
1 0 0 1 72 649.80 Tm (the orchard pebble bridge window ladder river lantern willow valley basket garden meadow harbour candle season) Tj \
1 0 0 1 72 637.25 Tm (the orchard pebble bridge window ladder river lantern willow valley basket garden meadow harbour candle season) Tj \
1 0 0 1 72 624.70 Tm (the orchard pebble bridge window ladder river lantern willow valley basket garden meadow harbour candle season) Tj \
1 0 0 1 72 612.15 Tm (the orchard pebble bridge window ladder river lantern willow valley basket garden meadow harbour candle season) Tj \
1 0 0 1 72 599.60 Tm (Of the five plots, one was a walled garden study [) Tj \
0 0 0.6 rg 1 0 0 1 269.78 599.60 Tm (4) Tj 0 g \
1 0 0 1 274.76 599.60 Tm (] and the rest were) Tj \
1 0 0 1 72 587.05 Tm (the orchard pebble bridge window ladder river lantern willow valley basket garden meadow harbour candle season) Tj \
1 0 0 1 72 574.50 Tm (the orchard pebble bridge window ladder river lantern willow valley basket garden meadow harbour candle season) Tj \
1 0 0 1 72 561.95 Tm (the orchard pebble bridge window ladder river lantern willow valley basket garden meadow harbour candle season) Tj \
1 0 0 1 72 549.40 Tm (the orchard pebble bridge window ladder river lantern willow valley basket garden meadow harbour candle season) Tj \
1 0 0 1 72 536.85 Tm (the orchard pebble bridge window ladder river lantern willow valley basket garden meadow harbour candle season) Tj \
1 0 0 1 72 524.30 Tm (the orchard pebble bridge window ladder river lantern willow valley basket garden meadow harbour candle season) Tj \
1 0 0 1 72 511.75 Tm (the orchard pebble bridge window ladder river lantern willow valley basket garden meadow harbour candle season) Tj \
ET";

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 6];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, CONTENT);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_coloured_citation_at_a_line_end_stays_on_its_line() {
    let text = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert!(
        text.contains("walled garden study [4] and the rest were"),
        "the citation and the rest of its line stay on their line: {text}"
    );
}
