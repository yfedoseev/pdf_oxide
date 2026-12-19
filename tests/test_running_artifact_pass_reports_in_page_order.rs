//! The running header/footer pass reads every page of a document, on several
//! threads when the document is long. Diagnostics it raises reach the caller,
//! in page order, whichever thread read the page.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const BAD_FLATE: &[u8] = b"\x78\x9c this is not deflate data at all";
const PAGES: usize = 32;
const UNREADABLE: [usize; 4] = [5, 11, 19, 30];

/// `PAGES` pages of body text and a footer; the pages in `UNREADABLE` carry a
/// content stream that is not the Flate it claims.
fn document() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 4 + 2 * PAGES];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    let kids: Vec<String> = (0..PAGES).map(|i| format!("{} 0 R", 4 + 2 * i)).collect();
    obj(
        &mut buf,
        &mut off,
        2,
        &format!("<< /Type /Pages /Kids [{}] /Count {PAGES} >>", kids.join(" ")),
    );
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    for i in 0..PAGES {
        let (page, content) = (4 + 2 * i, 5 + 2 * i);
        obj(
            &mut buf,
            &mut off,
            page,
            &format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 3 0 R >> >> /Contents {content} 0 R >>"
            ),
        );
        if UNREADABLE.contains(&i) {
            off[content] = buf.len();
            buf.extend_from_slice(
                format!(
                    "{content} 0 obj\n<< /Filter /FlateDecode /Length {} >>\nstream\n",
                    BAD_FLATE.len()
                )
                .as_bytes(),
            );
            buf.extend_from_slice(BAD_FLATE);
            buf.extend_from_slice(b"\nendstream\nendobj\n");
        } else {
            let text = format!(
                "BT /F1 12 Tf 72 400 Td (Body of page {i}) Tj ET \
                 BT /F1 9 Tf 72 30 Td (Footer {}) Tj ET",
                i + 1
            );
            stream(&mut buf, &mut off, content, text.as_bytes());
        }
    }
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_running_artifact_pass_reports_every_unreadable_page_in_page_order() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let text = doc.extract_text(0).expect("page 1 reads");
    assert!(text.contains("Body of page 0"), "{text:?}");
    let pages: Vec<usize> = doc
        .take_structured_warnings()
        .into_iter()
        .filter(|w| w.message.contains("content stream could not be decoded"))
        .filter_map(|w| w.page)
        .collect();
    assert_eq!(pages, UNREADABLE.to_vec(), "unreadable pages, as reported");
}

#[test]
fn test_running_artifact_pass_report_order_is_stable_across_reads() {
    let first: Vec<String> = {
        let doc = PdfDocument::from_bytes(document()).expect("open");
        let _ = doc.extract_text(0);
        doc.take_structured_warnings()
            .into_iter()
            .map(|w| w.message)
            .collect()
    };
    for _ in 0..20 {
        let doc = PdfDocument::from_bytes(document()).expect("open");
        let _ = doc.extract_text(0);
        let again: Vec<String> = doc
            .take_structured_warnings()
            .into_iter()
            .map(|w| w.message)
            .collect();
        assert_eq!(again, first);
    }
}
