//! Marked content that no structure element references is ordered with one
//! sort key built for each run of it.
//!
//! Marked content whose MCIDs the page's parent tree does not list (ISO
//! 32000-1:2008 §14.7.4.4) is appended after the tagged content by the
//! structure-order text, ordered by MCID and then by the stream it came from:
//! the page's own content and each form with /StructParents number their
//! MCIDs apart (§14.7.4.2), so one id can come from several streams. Where streams share an id, the
//! stream's name was formatted twice for every comparison that reached it.
//! The work is counted, not timed: the names formatted.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

const TAGGED: usize = 20;

/// A tagged page of `TAGGED` lines the structure tree references, then
/// `unreferenced` marked lines the parent tree does not list, drawn by the
/// page and by three forms with /StructParents keys the parent tree lacks, all
/// with the same MCIDs: each such id has a run in four streams.
fn page_with_a_form_of(unreferenced: usize) -> Vec<u8> {
    let mut content = String::new();
    for l in 0..TAGGED {
        content.push_str(&format!(
            "/P <</MCID {l}>> BDC BT /F1 6 Tf 40 {} Td (tagged line {l}) Tj ET EMC\n",
            780 - 8 * l
        ));
    }
    for l in 0..unreferenced {
        content.push_str(&format!(
            "/P <</MCID {}>> BDC BT /F1 1 Tf 200 {} Td (page line {l}) Tj ET EMC\n",
            TAGGED + l,
            780.0 - 1.5 * l as f64
        ));
    }
    content.push_str("/Fm1 Do /Fm2 Do /Fm3 Do\n");
    let mut form = String::new();
    for l in 0..unreferenced {
        form.push_str(&format!(
            "/P <</MCID {}>> BDC BT /F1 1 Tf 300 {} Td (form line {l}) Tj ET EMC\n",
            TAGGED + l,
            780.0 - 1.5 * l as f64
        ));
    }
    let kids: String = (0..TAGGED).map(|l| format!("{l} ")).collect();
    let parents: String = (0..TAGGED).map(|_| "7 0 R ").collect();
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (
            1,
            0,
            b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
                .to_vec(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /StructParents 0 \
              /Resources << /Font << /F1 5 0 R >> /XObject << /Fm1 9 0 R /Fm2 10 0 R /Fm3 11 0 R >> >> \
              /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (6, 0, b"<< /Type /StructTreeRoot /K 7 0 R /ParentTree 8 0 R >>".to_vec()),
        (
            7,
            0,
            format!("<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [{kids}] >>").into_bytes(),
        ),
        (8, 0, format!("<< /Nums [0 [{parents}]] >>").into_bytes()),
        (
            9,
            0,
            common::stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 612 792] /StructParents 1 \
                 /Resources << /Font << /F1 5 0 R >> >>",
                form.as_bytes(),
            ),
        ),
        (
            10,
            0,
            common::stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 612 792] /StructParents 2 \
                 /Resources << /Font << /F1 5 0 R >> >>",
                form.as_bytes(),
            ),
        ),
        (
            11,
            0,
            common::stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 612 792] /StructParents 3 \
                 /Resources << /Font << /F1 5 0 R >> >>",
                form.as_bytes(),
            ),
        ),
    ];
    common::build_pdf_from_objects(&objects)
}

fn keys_built(unreferenced: usize, read: &str) -> usize {
    let doc = PdfDocument::from_bytes(page_with_a_form_of(unreferenced)).expect("open");
    pdf_oxide::work::reset();
    let text = match read {
        "text" => doc.extract_text(0),
        _ => doc.to_markdown(0, &pdf_oxide::converters::ConversionOptions::default()),
    }
    .expect("read");
    assert!(text.contains("tagged line 19"), "the tagged lines are read: {text:.200}");
    assert!(
        text.contains(&format!("form line {}", unreferenced - 1)),
        "the form's lines are read: {text:.200}"
    );
    pdf_oxide::work::count(pdf_oxide::work::Work::McidSortKeys)
}

#[test]
fn test_unreferenced_marked_content_builds_one_sort_key_for_each_run() {
    // Text alone: both sites of this sort are the text paths' (the
    // structure order and its cached form); Markdown orders by the tree's
    // own content instead.
    for (unreferenced, read) in [(50, "text"), (400, "text")] {
        let built = keys_built(unreferenced, read);
        assert!(built > 0, "{read}: the unreferenced runs are ordered by the counted sort");
        assert!(
            built <= 4 * unreferenced,
            "{read}: {built} stream names formatted for {} unreferenced runs",
            4 * unreferenced
        );
    }
}
