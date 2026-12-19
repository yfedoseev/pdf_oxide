//! A document's erase regions reach the editor, so removals persist.
//!
//! `remove_footers` reported spans erased, the text surfaces agreed, and the
//! saved file still carried the footer.
//!
//! `PdfDocument::erase_region` — which `remove_header`, `remove_footer` and
//! `remove_artifacts` populate — writes into `PdfDocument::erase_regions`.
//! `DocumentEditor::from_document` initialised its own map empty, so those
//! regions were dropped on the floor. The editor's map *is* consumed correctly
//! at save time, so the far side of the plumbing was always fine: the two maps
//! were simply never connected.
//!
//! **No PDF clause governs this.** ISO 32000-1 defines neither header/footer
//! removal nor a save-time persistence contract; §14.8.2.2.2 defines what a
//! pagination artifact *is* and says nothing about persisting its removal. This
//! is a crate-internal contract, and the analysis is right to refuse to attach
//! a clause to it.
//!
//! **Why this could look fixed:** `python.rs`'s `sync_editor_erasures` copies
//! the regions across by hand, so the Python surface has worked since
//! `3ee1892c` while the Rust one did not. Any status claim has to say which
//! surface it means.
//!
//! **A correction to the issue's test table.** It proposes asserting that the
//! "reopened bytes do not contain the footer". They do, and correctly:
//! `generate_erase_overlay` paints a **white rectangle** over the region — it
//! masks, it does not redact. The glyphs stay in the content stream, so
//! `extract_text` on the reopened file still finds them. Measured:
//!
//! ```text
//! no erase   saved 628 bytes,  contains "1 1 1 rg": false
//! erased     saved 766 bytes,  contains "1 1 1 rg": true
//! ```
//!
//! So the assertion that distinguishes fixed from unfixed is whether the
//! overlay **reaches the saved file at all**, which is what an earlier report is about.
//! Whether masking should also remove the text is a different question, and it
//! is an earlier report's.

use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::geometry::Rect;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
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

/// A page with body text high up and a footer near the bottom edge.
fn page_with_a_footer() -> Vec<u8> {
    let content = "BT /F1 12 Tf 1 0 0 1 60 700 Tm (BODYTEXT) Tj ET\n\
                   BT /F1 10 Tf 1 0 0 1 60 40 Tm (FOOTERTEXT) Tj ET\n";
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ])
}

/// Erase the footer band on the document, then save through the editor.
fn erase_then_save(erase: impl Fn(&PdfDocument)) -> Vec<u8> {
    let doc = PdfDocument::from_bytes(page_with_a_footer()).expect("open");
    erase(&doc);
    let mut editor = DocumentEditor::from_document(doc).expect("editor");
    editor.save_to_bytes().expect("save")
}

fn saved_bytes(erase: bool) -> Vec<u8> {
    erase_then_save(move |doc| {
        if erase {
            doc.erase_region(0, Rect::new(0.0, 0.0, 612.0, 100.0))
                .expect("erase");
        }
    })
}

/// The white-rectangle fill `generate_erase_overlay` emits.
fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn test_erase_region_reaches_the_saved_file() {
    let saved = saved_bytes(true);
    assert!(
        contains(&saved, b"1 1 1 rg"),
        "the region was recorded on the PdfDocument and dropped by \
         DocumentEditor::from_document, so no overlay was written"
    );
}

#[test]
fn test_document_with_no_erase_region_writes_no_overlay() {
    // The guard against over-fixing: an editor built from a document with no
    // regions must not start painting rectangles.
    let saved = saved_bytes(false);
    assert!(
        !contains(&saved, b"1 1 1 rg"),
        "no erase region was requested, so no overlay may be written"
    );
}

#[test]
fn test_two_saves_differ_only_because_of_the_erasure() {
    // The differential: it names no expected byte count, only that requesting
    // an erasure changes the output. On the unfixed tree the two were
    // identical, which is the whole report.
    let plain = saved_bytes(false);
    let erased = saved_bytes(true);
    assert_ne!(
        plain, erased,
        "erasing a region must change the saved bytes; identical output is the \
         defect"
    );
    assert!(
        erased.len() > plain.len(),
        "the overlay adds content: {} vs {}",
        erased.len(),
        plain.len()
    );
}

#[test]
fn test_erase_footer_also_reaches_the_saved_file() {
    // The reporter's own path rather than a hand-placed rectangle.
    let saved = erase_then_save(|doc| {
        let _ = doc.erase_footer(0);
    });
    assert!(contains(&saved, b"1 1 1 rg"), "erase_footer must reach the editor too");
}

#[test]
fn test_masked_text_is_still_present_in_the_saved_file() {
    // Stated as a property rather than left as a surprise: the overlay is
    // paint, so the glyphs remain and `extract_text` still finds them. Anyone
    // expecting erasure to redact should read an earlier report, not file this again.
    let doc = PdfDocument::from_bytes(saved_bytes(true)).expect("reopen");
    let got = doc.extract_text(0).unwrap_or_default();
    assert!(
        got.contains("FOOTERTEXT"),
        "a white-rectangle overlay does not remove text; if this ever stops \
         being true, the erase path has become a redaction and its documentation should be \
         revisited.\nGot: {got:?}"
    );
}

// The analysis notes that the empty initialisation at the *other* two
// constructors is correct — they do not start from a `PdfDocument` that could
// carry regions. There is no test for that here: `DocumentEditor::new` is not
// public, and the only assertion reachable from an integration test would have
// been vacuous. Stating the gap is better than writing an assertion that
// passes on every possible implementation.
