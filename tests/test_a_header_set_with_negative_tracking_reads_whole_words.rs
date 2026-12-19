//! A table's header cells set the way a word processor writes condensed
//! type: a negative character spacing (`Tc`) pulls every glyph back, and the
//! `TJ` numbers between the glyphs give most of it back. A number of -130
//! under a `Tc` of -0.065 em opens a gap of 0.07 em between two letters of
//! one word (ISO 32000-1:2008 §9.4.4 adds the spacing to the number's move),
//! no word space: each cell reads as its words, not letter groups split by
//! spaces. A body line tracked by half a hundredth of an em keeps the word
//! gap a number of -121 sets between two sentences, and a heading tracked
//! eight hundredths of an em keeps its -170. Invented text; the geometry and
//! operators are a real header row's.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const CONTENT: &str = "\
BT /F1 1 Tf -0.031 Tc 0.031 Tw 8.2333 0 0 8.2265 62.3756 694.3642 Tm [(QA)-36.2 (S)] TJ \
-0.011 Tc 0.011 Tw 8.2333 0 0 8.2265 63.124 683.1462 Tm [(S)-36.4 (ite)] TJ ET\n\
BT /F1 1 Tf -0.086 Tc 0.086 Tw 8.2333 0 0 8.2265 110.2781 688.3813 Tm [(Un)-75.4 (i)-116.6 (t)] TJ ET\n\
BT /F1 1 Tf 0.026 Tc -0.026 Tw 8.2333 0 0 8.2265 152.9413 694.3642 Tm [(P)0.6 (r)31.3 (o)-54.4 (b)-54.3 (e)] TJ \
8.2333 0 0 8.2265 157.4322 683.1463 Tm [(K)0.6 (i)36.6 (n)0.6 (d)] TJ ET\n\
BT /F1 1 Tf -0.086 Tc 0.086 Tw 8.2333 0 0 8.2265 197.85 694.3641 Tm [(Mo)-75.4 (d)-111.4 (e)] TJ \
8.2333 0 0 8.2265 196.353 683.1462 Tm [(\\()-116.6 (k)-162.1 (VA)-131.4 (\\))] TJ ET\n\
BT /F1 1 Tf -0.065 Tc 0.065 Tw 8.2333 0 0 8.2265 242.0101 694.3641 Tm [(G)0.6 (a)-130.6 (i)-145.4 (n)-90.3 (.)] TJ \
-0.086 Tc 0.086 Tw 8.2333 0 0 8.2265 240.5132 683.1462 Tm [(\\()-116.6 (k)-162.1 (VA)-131.4 (\\))] TJ ET\n\
BT /F2 9 Tf 1 0 0 1 62 660 Tm (The rows below list each unit with its mode and gain.) Tj ET\n\
BT /F1 1 Tf -0.053 Tc 8.9904 0 0 8.9904 62 630 Tm [(MARGARET)-155.4 (HOLLOWAY)] TJ ET\n\
BT /F2 1 Tf -0.0052 Tc 10.5 0 0 10.5 62 600 Tm [(the cart could roll)85 (.)-121 (The road was dry.)] TJ ET\n\
BT /F1 1 Tf -0.08 Tc 9 0 0 9 62 570 Tm [(NORTHERN)-170 (QUARTER)] TJ ET\n";

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 7];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, CONTENT.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_header_set_with_negative_tracking_reads_whole_words() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let markdown = doc.to_markdown(0, &Default::default()).expect("markdown");
    for (surface, out) in [("text", &text), ("markdown", &markdown)] {
        for word in ["Gain.", "(kVA)", "Unit", "Mode", "Probe", "Kind"] {
            assert!(out.contains(word), "{surface}: {word} was split: {out:?}");
        }
        assert!(
            out.contains("MARGARET HOLLOWAY"),
            "{surface}: a tracked heading's word gap was lost: {out:?}"
        );
        assert!(
            out.contains("NORTHERN QUARTER"),
            "{surface}: a heavily tracked heading's word gap was lost: {out:?}"
        );
        assert!(
            out.contains("roll. The road"),
            "{surface}: a lightly tracked line's word gap was lost: {out:?}"
        );
    }
}
