//! A negative `Tf` size does not put the run off the page.
//!
//! `BT /F1 -24 Tf 20 100 Td (EDGECASE) Tj ET` extracted `""`.
//!
//! **The file is not malformed.** Table 105 (`pdf.md:16933`) defines the
//! operator as: "**Tf** … Set the text font … and the text font size, *Tfs*, to
//! *size*. … ***size* shall be a number representing a scale factor.**" A number
//! representing a scale factor carries no positivity constraint, so a negative
//! scale is a legal vertical flip. Dropping the run is the reader inventing a
//! constraint the standard does not contain.
//!
//! **Where it was lost, by measurement rather than assumption.** The span
//! survives the whole extractor pipeline — instrumenting each stage gives
//! `after-flush: 1` through `after-merge: 1` — and is discarded afterwards, in
//! `drop_offpage_spans`. A negative scale reaches it as a bbox with **negative
//! width and height**:
//!
//! ```text
//! keep=false bbox=(20, 100, -133.368 x -24)  page=(-2, 614, -2, 794)
//! ```
//!
//! `x + width` is `-113`, which is not `> -2`, so the X interval fails first —
//! the height never even gets a say. Comparing raw corners inverts every
//! interval; normalising them first is the whole fix.
//!
//! **The issue's own bisection note is wrong and worth correcting**: it reports
//! that a span dump "printed nothing for any of them, including
//! `pos_size.pdf`", and calls that a third surface disagreement. It is not —
//! `extract_spans` returns 1 span for `pos_size.pdf` on this tree. That was a
//! probe artefact.

use pdf_oxide::document::PdfDocument;

fn page(resources: &[u8], content: &[u8]) -> Vec<u8> {
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        [
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources ".as_ref(),
            resources,
            b" /Contents 4 0 R >>".as_ref(),
        ]
        .concat(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(),
            content,
            b"endstream".as_ref(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];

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

const FONT_RES: &[u8] = b"<< /Font << /F1 5 0 R >> >>";

fn text_of(resources: &[u8], content: &[u8]) -> String {
    let doc = PdfDocument::from_bytes(page(resources, content)).expect("open");
    doc.extract_text(0).unwrap_or_default()
}

#[test]
fn test_negative_font_size_still_extracts_its_run() {
    let text = text_of(FONT_RES, b"BT /F1 -24 Tf 20 100 Td (EDGECASE) Tj ET\n");
    assert!(
        text.contains("EDGECASE"),
        "a negative Tf size is a legal scale factor (Table 105) and the run is \
         on the page; dropping it invents a constraint the spec does not \
         contain.\nGot: {text:?}"
    );
}

#[test]
fn test_positive_font_size_is_unaffected() {
    // The control. A fix that stopped dropping anything at all would satisfy
    // the test above on its own.
    let text = text_of(FONT_RES, b"BT /F1 24 Tf 20 100 Td (EDGECASE) Tj ET\n");
    assert!(text.contains("EDGECASE"), "Got: {text:?}");
}

#[test]
fn test_genuinely_offpage_run_is_still_dropped() {
    // The other control, and the one that matters: `drop_offpage_spans` has a
    // job. Normalising the rectangle must not turn it off. This run is drawn
    // far to the left of the media box in both directions.
    let text = text_of(FONT_RES, b"BT /F1 24 Tf -9000 -9000 Td (OFFPAGE) Tj ET\n");
    assert!(
        !text.contains("OFFPAGE"),
        "a run drawn at (-9000, -9000) is off the 612x792 page and must still \
         be dropped.\nGot: {text:?}"
    );
}

#[test]
fn test_negative_size_run_that_is_offpage_is_still_dropped() {
    // The two interact: normalisation must not become an escape hatch that
    // readmits off-page content whenever the scale happens to be negative.
    let text = text_of(FONT_RES, b"BT /F1 -24 Tf -9000 -9000 Td (OFFPAGE) Tj ET\n");
    assert!(
        !text.contains("OFFPAGE"),
        "negative scale and off-page are independent; the first must not \
         excuse the second.\nGot: {text:?}"
    );
}
