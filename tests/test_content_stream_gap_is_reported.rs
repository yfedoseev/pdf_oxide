//! A `/Contents` array element that will not decode leaves a reported gap.
//!
//! ISO 32000-1:2008 §7.8.2 (`docs/spec/pdf.md`:5539): when `/Contents` is an
//! array, "the divisions between the streams occur only at lexical token
//! boundaries". The array is **one** content stream stored in pieces, not a
//! list of independent drawings.
//!
//! So skipping an undecodable element does not lose a self-contained chunk of
//! the page. It excises an arbitrary span from the middle of a single
//! instruction sequence, and everything after the gap executes in a graphics
//! state that never existed — a `q` whose `Q` is gone, a `cm` without its
//! partner, a font selected in the missing piece and used in the next.
//!
//! The page still renders, still extracts, and still reports success. The
//! output is not obviously broken, it is *arbitrary*, which is harder to notice
//! than a blank page. Both sites logged and continued.

use pdf_oxide::document::PdfDocument;

/// A page whose `/Contents` is a three-element array. The middle element
/// declares `/Filter /FlateDecode` over bytes that are not zlib data, so it
/// cannot be decoded; the first and third are ordinary text.
fn contents_array_with_a_bad_element() -> Vec<u8> {
    let first = b"BT /F1 12 Tf 40 700 Td (BEFORE the gap) Tj ET\n".to_vec();
    let third = b"BT /F1 12 Tf 40 660 Td (AFTER the gap) Tj ET\n".to_vec();
    // Not zlib: no valid header, so inflate fails.
    let bad = b"\xDE\xAD\xBE\xEF not deflate data at all".to_vec();

    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 760] \
          /Contents [4 0 R 5 0 R 6 0 R] /Resources << /Font << /F1 7 0 R >> >> >>"
            .to_vec(),
    ];
    for (body, filtered) in [(first, false), (bad, true), (third, false)] {
        let head = if filtered {
            format!("<< /Length {} /Filter /FlateDecode >>\nstream\n", body.len())
        } else {
            format!("<< /Length {} >>\nstream\n", body.len())
        };
        let mut o = head.into_bytes();
        o.extend_from_slice(&body);
        o.extend_from_slice(b"\nendstream");
        objs.push(o);
    }
    objs.push(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    );
    assemble(objs)
}

/// The same page with all three elements decodable.
fn healthy_contents_array() -> Vec<u8> {
    let parts: [&[u8]; 3] = [
        b"BT /F1 12 Tf 40 700 Td (BEFORE the gap) Tj ET\n",
        b"BT /F1 12 Tf 40 680 Td (MIDDLE piece) Tj ET\n",
        b"BT /F1 12 Tf 40 660 Td (AFTER the gap) Tj ET\n",
    ];
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 760] \
          /Contents [4 0 R 5 0 R 6 0 R] /Resources << /Font << /F1 7 0 R >> >> >>"
            .to_vec(),
    ];
    for body in parts {
        let mut o = format!("<< /Length {} >>\nstream\n", body.len()).into_bytes();
        o.extend_from_slice(body);
        o.extend_from_slice(b"\nendstream");
        objs.push(o);
    }
    objs.push(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    );
    assemble(objs)
}

fn assemble(objs: Vec<Vec<u8>>) -> Vec<u8> {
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

fn text_and_gaps(pdf: Vec<u8>) -> (String, Vec<String>) {
    let doc = PdfDocument::from_bytes(pdf).expect("open fixture");
    let text = doc.extract_text(0).unwrap_or_default();
    let gaps = doc
        .structured_warnings()
        .iter()
        .filter(|w| w.message.contains("/Contents array element"))
        .map(|w| w.message.clone())
        .collect();
    (text, gaps)
}

#[test]
fn test_undecodable_element_is_reported() {
    let (text, gaps) = text_and_gaps(contents_array_with_a_bad_element());
    // Premise: the surviving elements must still be read, or this fixture is
    // testing a total parse failure rather than a gap in the middle.
    assert!(
        text.contains("BEFORE the gap") && text.contains("AFTER the gap"),
        "premise: the decodable elements must survive.\nGot: {text:?}"
    );
    assert!(
        !gaps.is_empty(),
        "a span of the page's instruction sequence is missing and nothing said so; \
         the page extracts successfully and the caller cannot tell.\nGot text: {text:?}"
    );
}

#[test]
fn test_report_names_the_page() {
    // A gap in an unnamed page is not actionable in a multi-page document.
    let (_, gaps) = text_and_gaps(contents_array_with_a_bad_element());
    assert!(
        gaps.iter().any(|m| m.contains("page 1")),
        "the report must name the page it happened on.\nGot: {gaps:?}"
    );
}

#[test]
fn test_healthy_contents_array_reports_nothing() {
    // The counter-case, on the same code path: three elements, all decodable.
    // Without it, "report whenever /Contents is an array" would pass above.
    let (text, gaps) = text_and_gaps(healthy_contents_array());
    assert!(text.contains("MIDDLE piece"), "all three pieces must be read.\nGot: {text:?}");
    assert!(gaps.is_empty(), "nothing was lost, so nothing may be reported.\nGot: {gaps:?}");
}
