//! An untagged document — no /StructTreeRoot in its catalog, and no
//! /MarkInfo saying it is marked (ISO 32000-1:2008 §14.7.1, §14.7.2) — has no
//! structure tree to read: its text, Markdown and HTML are read without
//! parsing one. Tables, reading order and annotations each ask whether the
//! document is tagged before they look for a tree.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

/// One page of plain text; `mark_info` goes in the catalog as written.
fn untagged_page(mark_info: &str) -> Vec<u8> {
    let content = b"BT /F1 12 Tf 72 700 Td (A line of plain text on an untagged page.) Tj ET\n\
        BT /F1 12 Tf 72 680 Td (A second line of the same paragraph.) Tj ET\n";
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, format!("<< /Type /Catalog /Pages 2 0 R {mark_info} >>").into_bytes()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, {
            let mut s = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
            s.extend_from_slice(content);
            s.extend_from_slice(b"\nendstream");
            s
        }),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ];
    common::build_pdf_from_objects(&objects)
}

#[test]
fn test_an_untagged_page_is_read_without_parsing_a_structure_tree() {
    let options = pdf_oxide::converters::ConversionOptions::default();
    for mark_info in ["", "/MarkInfo << /Marked false >>"] {
        for read in ["text", "markdown", "html"] {
            // A fresh document for each read, so none is answered from
            // another's caches.
            let doc = PdfDocument::from_bytes(untagged_page(mark_info)).expect("open");
            pdf_oxide::work::reset();
            let out = match read {
                "text" => doc.extract_text(0),
                "markdown" => doc.to_markdown(0, &options),
                _ => doc.to_html(0, &options),
            }
            .expect("read");
            assert!(out.contains("second line"), "{read} [{mark_info}]: the page is read: {out:?}");
            assert_eq!(
                pdf_oxide::work::count(pdf_oxide::work::Work::StructureTreeParses),
                0,
                "{read} [{mark_info}]: structure trees parsed for an untagged page"
            );
        }
    }
}
