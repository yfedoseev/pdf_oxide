//! A running foot at the outer margin is removed on both sides of the book.
//!
//! The reporter's file kept `84 - ACM`, `85`, `86 - ACM`, `87`, `88 - ACM`
//! through `remove_artifacts`, and named the pattern exactly: odd/even
//! alternation, and short elements. Three separate mechanisms produced it.
//!
//! ## No clause, and that has to be said
//!
//! The spec-compliant path — `/Artifact` with `/Subtype /Header` or `/Footer`
//! — is honoured first and returns early when any tagged artifact is found.
//! The reporter's file is untagged, so everything here is heuristic, and ISO
//! 32000-1 does not govern a heuristic. §14.8.2.5's own discussion of word
//! identification says a conforming reader may reasonably differ; citing a
//! clause for a guess would be inventing authority for it, which is the
//! defect an earlier audit corrected elsewhere in this crate.
//!
//! ## The three mechanisms
//!
//! **A detected page number was never erased.** `annotate_running_artifacts`
//! tags a digit standing alone on its line in the chrome band as
//! `Pagination(PageNumber)` and everything else it recognises as
//! `Pagination(Other)`; `remove_repeated_text`'s erasure arm matched only
//! `Other`. So a page number was detected, labelled, and then left on the
//! page by the call whose job is to remove it. That is the bare `85` and
//! `87`.
//!
//! **Only the largest position cluster survived.** A book sets its running
//! foot at the OUTER margin, so on facing pages it alternates between two x
//! positions and its occurrences form two clusters.
//! `ensure_position_consistency` kept the larger and discarded the other —
//! recorded in its own doc comment as a simplification.
//!
//! **Each side was judged against the whole document.** Where the two sides
//! carry different text they are two *signatures*, each seen on half the
//! pages, and neither can clear a 50%-of-all-pages bar. A signature confined
//! to one parity is now judged against the pages of that parity.
//!
//! Each mechanism was isolated by measurement: removing any one of the three
//! changes turns exactly one fixture below red and leaves the others green.
//!
//! ## What is deliberately not changed
//!
//! A running line that stands at its place on the first page it appears on
//! is chrome there too, so it is removed from every page of its side. Only a
//! first appearance set apart from that place (a cover title the later pages
//! repeat as their running head) is kept as content; that case is pinned by
//! the title-page fixture of the running-head tests.

mod common;

use common::build_pdf_with_page_extras;
use pdf_oxide::PdfDocument;

const PAGES: usize = 11;

fn foot(x: f32, text: &str) -> String {
    format!("BT /F1 10 Tf 1 0 0 1 {x} 30 Tm ({text}) Tj ET\n")
}

fn folio(i: usize) -> usize {
    84 + i
}

/// The pages (of `0..PAGES`) whose footer text still survives removal.
fn survivors(bytes: Vec<u8>) -> Vec<usize> {
    let doc = PdfDocument::from_bytes(bytes).expect("fixture opens");
    doc.remove_footers(0.5).expect("remove_footers");
    (0..PAGES)
        .filter(|&p| {
            doc.extract_text(p)
                .expect("extract")
                .contains(&folio(p).to_string())
        })
        .collect()
}

/// The reporter's own shape: a branded footer on the recto, a bare page
/// number on the verso, each at its own outer margin.
fn reporter_shape() -> Vec<u8> {
    build_pdf_with_page_extras(PAGES, |i| {
        if i % 2 == 0 {
            foot(72.0, &format!("{} - ACM", folio(i)))
        } else {
            foot(430.0, &format!("{}", folio(i)))
        }
    })
}

/// **The control.** Removal must not take the body with it, on every fixture
/// in this file. Without it each assertion below is satisfied by a build that
/// erased the page.
#[test]
fn test_the_body_survives_every_removal() {
    for (name, bytes) in [
        ("reporter", reporter_shape()),
        (
            "one text, two positions",
            build_pdf_with_page_extras(PAGES, |i| {
                foot(if i % 2 == 0 { 72.0 } else { 430.0 }, &format!("{} - ACM", folio(i)))
            }),
        ),
    ] {
        let doc = PdfDocument::from_bytes(bytes).expect("opens");
        doc.remove_footers(0.5).expect("remove");
        for p in 0..PAGES {
            let text = doc.extract_text(p).expect("extract");
            assert!(
                text.contains("Body text placeholder"),
                "{name}, page {p}: the body was removed with the footer:\n{text:?}"
            );
        }
    }
}

/// The bare page number half. `85` and `87` are detected and labelled and
/// were then left on the page.
#[test]
fn test_a_bare_page_number_in_the_footer_is_removed() {
    let left = survivors(reporter_shape());
    let still_there: Vec<usize> = left.iter().copied().filter(|p| p % 2 == 1).collect();
    assert!(
        still_there.is_empty(),
        "the verso pages' bare page numbers survived remove_footers: {still_there:?}. \
         `annotate_running_artifacts` tags them Pagination(PageNumber) and the \
         erasure arm matched only Pagination(Other), so they were detected, \
         labelled and kept"
    );
}

/// One footer text at two positions: the second cluster was discarded.
#[test]
fn test_a_recto_verso_footer_is_removed_on_both_sides() {
    let left = survivors(build_pdf_with_page_extras(PAGES, |i| {
        foot(if i % 2 == 0 { 72.0 } else { 430.0 }, &format!("{} - ACM", folio(i)))
    }));
    assert_eq!(
        left,
        Vec::<usize>::new(),
        "no page may keep it; a footer alternating between \
         two outer margins forms two position clusters and only the larger was \
         kept"
    );
}

/// Two side-specific running feet: each is its own signature, each on half
/// the document, and neither could clear a bar set against all of it.
#[test]
fn test_a_side_specific_running_foot_is_removed_on_both_sides() {
    let left = survivors(build_pdf_with_page_extras(PAGES, |i| {
        if i % 2 == 0 {
            foot(72.0, &format!("A History of Type {}", folio(i)))
        } else {
            foot(430.0, &format!("Chapter Three {}", folio(i)))
        }
    }));
    assert_eq!(
        left,
        Vec::<usize>::new(),
        "no page of either side may keep it; a signature \
         confined to one parity must be judged against the pages of that parity \
        "
    );
}

/// **The over-collection guard.** The halved bar is still a bar.
///
/// A label confined to one parity but appearing on only two of that parity's
/// five pages is not a running foot, and the parity relaxation must not admit
/// it. Without this the change would erase any recurring text that happened to
/// land on one side twice.
#[test]
fn test_a_label_on_too_few_pages_of_its_side_is_kept() {
    let doc = PdfDocument::from_bytes(build_pdf_with_page_extras(PAGES, |i| {
        if i == 1 || i == 3 {
            foot(430.0, &format!("See note {}", folio(i)))
        } else {
            String::new()
        }
    }))
    .expect("opens");
    doc.remove_footers(0.5).expect("remove");
    for p in [1usize, 3] {
        let text = doc.extract_text(p).expect("extract");
        assert!(
            text.contains("See note"),
            "page {p}: a label on 2 of the 5 odd pages was erased as a running \
             foot; the parity relaxation halves the bar, it does not remove it \
            :\n{text:?}"
        );
    }
}

/// **The over-collection guard for the position half.** A label whose
/// position drifts from page to page is not chrome, however often it recurs.
///
/// The comment above the positional test names the real cases it was written
/// for — "Check if:", "(see instructions)", "Name(s) shown on return" on a
/// multi-page tax form. Keeping every qualifying cluster instead of only the
/// largest must not weaken that.
#[test]
fn test_a_drifting_label_is_kept() {
    let doc = PdfDocument::from_bytes(build_pdf_with_page_extras(PAGES, |i| {
        // 44 pt of drift per page: past the 40 pt position tolerance, so no
        // two occurrences can share a cluster, while the last page's label
        // still lands at x = 500 and stays on a 612 pt page. (At 60 pt a
        // step the eleventh ran off the sheet, and a label that is not on
        // the page is not evidence about removal.)
        foot(60.0 + i as f32 * 44.0, &format!("See instructions {}", folio(i)))
    }))
    .expect("opens");
    doc.remove_footers(0.5).expect("remove");
    let erased: Vec<usize> = (0..PAGES)
        .filter(|&p| {
            !doc.extract_text(p)
                .expect("extract")
                .contains("See instructions")
        })
        .collect();
    assert!(
        erased.is_empty(),
        "a label that drifts 60 pt per page was erased on {erased:?}; drifting \
         text recurs because it is the same real label, not because it is \
         chrome"
    );
}

/// A running foot at its place is removed from the first page too: the
/// first page it appears on is no exception when it stands where it stands
/// on every other page.
#[test]
fn test_a_running_foot_at_its_place_is_removed_from_the_first_page_too() {
    let doc = PdfDocument::from_bytes(reporter_shape()).expect("opens");
    doc.remove_footers(0.5).expect("remove");
    let text = doc.extract_text(0).expect("extract");
    assert!(!text.contains("84 - ACM"), "the first page kept its running foot:\n{text:?}");
    assert!(text.contains("Body text placeholder"), "the body is kept:\n{text:?}");
}
