#![no_main]

mod provider;

use libfuzzer_sys::fuzz_target;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// Pages compared per input; `/Count` is attacker-controlled.
const MAX_PAGES: usize = 8;

// Parse, write, parse again, compare.
//
// The other targets only read. The writer is reached here with the object
// graph a hostile file leaves after the reader has repaired what it could —
// cycles, dangling references, streams whose `/Length` was recovered, objects
// from a reconstructed cross-reference table — and must serialise it into a
// file this crate reads back.
//
// The oracle is stronger than determinism. A file the reader opened and the
// writer saved must open again (the writer produced something only it calls
// a PDF otherwise), and every page the reader could read must be read again,
// in the same order, with the same text: a save that drops a content stream,
// a font or a page passes every panic check and is caught here. A page whose
// text could not be read the first time is not compared, since the writer
// cannot be asked to keep what the reader never had, but it must not read
// after the save either. The page count may fall by exactly such pages,
// because the save drops a slot the page tree counts but holds no page for
// (a stale `/Count`); the readable pages are then compared as a sequence, so
// one missing, reordered, changed or newly readable still fails.
fuzz_target!(init: provider::install(), |data: &[u8]| {
    let Ok(original) = PdfDocument::from_bytes(data.to_vec()) else {
        return;
    };
    let Ok(pages) = original.page_count() else {
        return;
    };
    let Ok(mut editor) = DocumentEditor::from_bytes(data.to_vec()) else {
        return;
    };
    let Ok(saved) = editor.save_to_bytes() else {
        return;
    };

    let reread = PdfDocument::from_bytes(saved)
        .unwrap_or_else(|e| panic!("a saved document does not open again: {e}"));
    let reread_pages = reread
        .page_count()
        .unwrap_or_else(|e| panic!("a saved document has no page count: {e}"));
    assert!(
        reread_pages <= pages,
        "saving added pages: {pages} before, {reread_pages} after"
    );

    if reread_pages == pages {
        for page in 0..pages.min(MAX_PAGES) {
            let Ok(before) = original.extract_text(page) else {
                // A page the reader could not read must not read after the
                // save either: the writer would have put something there
                // the source never had.
                assert!(
                    reread.extract_text(page).is_err(),
                    "page {page} reads after saving and did not before"
                );
                continue;
            };
            let after = reread
                .extract_text(page)
                .unwrap_or_else(|e| panic!("page {page} read before saving and not after: {e}"));
            assert!(
                before == after,
                "saving changed the text of page {page}:\n{before:?}\n{after:?}"
            );
        }
    } else {
        // Slots were dropped: what was readable is compared as a sequence,
        // the first `MAX_PAGES` readable pages of each, looking at no more
        // than `MAX_SLOTS` slots. A readable page missing, moved or changed
        // makes the prefixes differ; one side having fewer readable pages
        // after looking at every slot it has means a page was lost (or, the
        // other way round, a page became readable).
        let before = readable(&original, pages);
        let after = readable(&reread, reread_pages);
        let n = before.pages.len().min(after.pages.len());
        assert!(
            before.pages[..n] == after.pages[..n],
            "saving dropped {} page slot(s) and changed what reads:\n{:?}\n{:?}",
            pages - reread_pages,
            before.pages,
            after.pages
        );
        assert!(
            !(after.complete && after.pages.len() < before.pages.len()),
            "saving lost a readable page: {} read before, {} after",
            before.pages.len(),
            after.pages.len()
        );
        assert!(
            !(before.complete && before.pages.len() < after.pages.len()),
            "saving made a page readable: {} read before, {} after",
            before.pages.len(),
            after.pages.len()
        );
    }
});

/// Slots looked at when comparing readable pages as a sequence.
const MAX_SLOTS: usize = 64;

/// The first `MAX_PAGES` readable pages of a document, and whether every
/// slot was looked at to find them.
struct Readable {
    pages: Vec<String>,
    complete: bool,
}

fn readable(doc: &PdfDocument, count: usize) -> Readable {
    let mut pages = Vec::new();
    for page in 0..count.min(MAX_SLOTS) {
        if pages.len() == MAX_PAGES {
            return Readable {
                pages,
                complete: false,
            };
        }
        if let Ok(text) = doc.extract_text(page) {
            pages.push(text);
        }
    }
    Readable {
        pages,
        complete: count <= MAX_SLOTS,
    }
}
