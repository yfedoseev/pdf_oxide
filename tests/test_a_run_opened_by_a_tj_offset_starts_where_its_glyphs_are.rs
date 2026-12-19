//! A `TJ` array that opens with a number places its run where the number
//! moves the point, and the run's span starts there.
//!
//! Word writes a table row as one `TJ` per cell, each opening with a
//! positive adjustment that walks the point back from where the previous
//! cell's word space left it — `[3617(41 )]TJ` draws `41` 28.9 pt left of
//! the current point at 7.98 pt. The glyphs landed there (the character
//! positions agree with MuPDF to the hundredth), but the span did not: its
//! start was captured before the opening adjustment moved the point, and
//! the adjustment was folded into no glyph because there was none yet, so
//! the span's box began 28.9 pt right of its first glyph and ran on into
//! the next cell. Every span of the row overlapped the one after it, the
//! table detector put `41` and `293` in one cell, and the row read
//! `Female 173 59 120 293 41 100` where six engines read `… 120 41 293 100`.
//! A well-formed number in the wrong column, with nothing to say so.
//!
//! §9.4.3: the number in a `TJ` array adjusts the text position before the
//! next string is shown; a run that begins after it begins at the adjusted
//! point.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    // The word space is what carries the point past the next cell, as the
    // producer sets it; the opening adjustment brings it back.
    // Each cell is its own marked-content sequence, as the producer writes
    // them, so the cells stay separate runs.
    let content = "BT /F1 1 Tf 7.98 0 0 7.98 200 500 Tm 7.363 Tw \
                   /P <</MCID 1>> BDC (173 ) Tj EMC \
                   /P <</MCID 2>> BDC [3353(59 )] TJ EMC \
                   /P <</MCID 3>> BDC [3902(120 )] TJ EMC ET\n";
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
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

#[test]
fn test_the_span_starts_at_its_first_glyph() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let chars = doc.extract_chars(0).expect("chars");
    let spans = doc.extract_spans(0).expect("spans");
    for word in ["59", "120"] {
        let first = chars
            .iter()
            .find(|c| c.char == word.chars().next().unwrap() && c.bbox.x > 220.0)
            .unwrap_or_else(|| panic!("glyph {word:?}"));
        let span = spans
            .iter()
            .find(|s| s.text.trim() == word)
            .unwrap_or_else(|| panic!("a span for {word:?}, got {spans:?}"));
        assert!(
            (span.bbox.x - first.bbox.x).abs() < 0.5,
            "the span of {word:?} starts at x={:.2}, its first glyph at x={:.2}",
            span.bbox.x,
            first.bbox.x
        );
    }
}

#[test]
fn test_the_cells_read_in_their_order() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let text = doc.extract_text(0).expect("text");
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(flat.contains("173 59 120"), "row order: {text:?}");
}
