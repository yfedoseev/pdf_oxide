//! Saving a document whose object numbers are sparse does not take time in
//! proportion to its highest object number, let alone to that number squared.
//!
//! The writer keeps a source document's object numbers, so a document whose
//! objects are numbered 1 to 4 and 200,000 is saved with a cross-reference
//! table of 200,001 entries, almost all of them free. Each free entry names
//! the next free one (§7.5.4), and finding it by searching the free list from
//! the start made the table quadratic: this file of under a kilobyte took
//! minutes to save. A file chooses its own object numbers, so the cost was
//! the file's to set. A table nearly all gap now lists only the objects there
//! are, and the file identifier (§14.4) is made from those alone.

mod common;

use std::sync::mpsc;
use std::time::Duration;

use common::cost::{least_costs, thread_cpu};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// A one-page document whose `/Info` dictionary is object `info`.
fn document_with_info_object(info: u32) -> Vec<u8> {
    let objects: Vec<(u32, &[u8])> = vec![
        (1, b"<< /Type /Catalog /Pages 2 0 R >>"),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (3, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>"),
        (info, b"<< /Title (Sparse) >>"),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (number, body) in &objects {
        offsets.push((*number, out.len()));
        out.extend_from_slice(format!("{number} 0 obj\n").as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for (_, offset) in &offsets[..3] {
        out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(format!("{info} 1\n{:010} 00000 n \n", offsets[3].1).as_bytes());
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R /Info {info} 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            info + 1
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_a_document_with_one_high_object_number_saves_in_linear_time() {
    let info = 200_000;
    let bytes = document_with_info_object(info);
    let (done, finished) = mpsc::channel();
    std::thread::spawn(move || {
        let saved = DocumentEditor::from_bytes(bytes).and_then(|mut e| e.save_to_bytes());
        let _ = done.send(saved);
    });
    let saved = finished
        .recv_timeout(Duration::from_secs(60))
        .expect("the save finishes within a minute")
        .expect("saves");

    let reread = PdfDocument::from_bytes(saved).expect("the saved file opens");
    assert_eq!(reread.page_count().expect("has a page count"), 1);
    assert_eq!(reread.document_info().expect("has info").title.as_deref(), Some("Sparse"));
}

#[test]
fn test_the_highest_object_number_does_not_set_the_cost_of_a_save() {
    let save = |bytes: &[u8]| {
        let mut editor = DocumentEditor::from_bytes(bytes.to_vec()).expect("opens");
        let start = thread_cpu();
        editor.save_to_bytes().expect("saves");
        thread_cpu() - start
    };
    // Both tables are nearly all gap, so both list the same few objects; looking each
    // number up made the second save some sixty times the first.
    let (low, high) = (document_with_info_object(130_000), document_with_info_object(8_000_000));
    let (small, large) = least_costs(|| save(&low), || save(&high));
    let ratio = large.as_secs_f64() / small.as_secs_f64().max(1e-6);
    assert!(ratio < 8.0, "{ratio:.1} times as long ({small:?}, then {large:?})");
}
