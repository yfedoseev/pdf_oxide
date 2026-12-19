//! `page_count()` and `extract_text(n)` must not disagree about which pages
//! exist.
//!
//! The reported shape is a structurally damaged document where
//! `page_count()` returns **0** while `extract_text(0)` returns all 680 of the
//! page's characters. The damage is the trigger; the defect is the
//! disagreement, because it is what an ordinary caller's loop is built on:
//!
//! ```ignore
//! for i in 0..doc.page_count()? { out.push(doc.extract_text(i)?); }
//! ```
//!
//! A count of 0 turns a readable document into no output at all, with no
//! error to tell the caller anything went wrong. That is silent total loss,
//! and it does not need the original mutants to gate — the invariant is
//! checkable on any document, and an untrue one is a defect whatever produced
//! it. ISO 32000-1 Annex C.1 makes exceeding an implementation limit an
//! *error*; nothing licenses reporting a smaller document instead.
//!
//! The mutants themselves were never shareable: the pdfium seed keeps its page
//! tree in an object stream, so "truncate an array" does not name a byte. The
//! corruptions here are built in code and aimed at the same machinery — the
//! cross-reference recovery path — rather than at one file's byte offsets.

mod common;

use pdf_oxide::PdfDocument;

/// Three pages, each drawing a word, with a correct xref.
fn healthy() -> Vec<u8> {
    common::build_pdf_with_page_extras(3, |i| {
        format!("BT /F1 24 Tf 72 640 Td (PAGEWORD{i}) Tj ET\n")
    })
}

/// Which pages this document will actually give text for, probed the way a
/// caller would if it did not trust the count.
fn pages_that_extract(doc: &PdfDocument) -> usize {
    let mut n = 0;
    // Bounded well above the fixtures' three pages; a runaway is a failure in
    // itself and the assertion below reports it.
    while n < 64 {
        match doc.extract_text(n) {
            Ok(_) => n += 1,
            Err(_) => break,
        }
    }
    n
}

/// The invariant, asserted on whatever the damaged document manages to open
/// as. A document that refuses to open at all is a legitimate answer — the
/// defect is opening it, reading it, and *then* saying it has no pages.
fn assert_count_agrees(label: &str, bytes: Vec<u8>) {
    let Ok(doc) = PdfDocument::from_bytes(bytes) else {
        // Failing closed is allowed. It is not silent.
        eprintln!("{label}: refused to open (allowed)");
        return;
    };
    let reachable = pages_that_extract(&doc);
    let counted = doc.page_count().unwrap_or(0);
    eprintln!("{label}: page_count={counted} reachable={reachable}");
    // The premise. A fixture that reads nothing proves nothing, and this
    // assertion is what stops the three damage cases below from passing
    // vacuously — which is the way a corruption fixture usually goes wrong.
    assert!(
        reachable > 0,
        "{label}: the damaged fixture extracts no page at all, so it cannot \
         demonstrate the disagreement this file is about. Rebuild it so the \
         document still reads."
    );
    assert!(
        counted >= reachable,
        "{label}: extract_text reaches {reachable} page(s) but page_count() says \
         {counted}. `for i in 0..page_count()` is the idiomatic loop, so this is \
         silent total content loss on a document that reads"
    );
}

#[test]
fn test_a_healthy_document_counts_the_pages_it_extracts() {
    // The control. Without it the three assertions below can pass by the
    // fixtures being unreadable rather than by the invariant holding.
    let doc = PdfDocument::from_bytes(healthy()).expect("the healthy fixture must open");
    assert_eq!(doc.page_count().unwrap(), 3);
    assert_eq!(pages_that_extract(&doc), 3);
    assert!(doc.extract_text(0).unwrap().contains("PAGEWORD0"));
}

#[test]
fn test_a_startxref_pointing_at_nothing_still_counts_its_pages() {
    let mut pdf = healthy();
    let at = find(&pdf, b"startxref").expect("startxref");
    // Point the trailer at an offset inside the file that is not an xref, so
    // the reader must recover the object map by scanning.
    let line_end = at + pdf[at..].iter().position(|&c| c == b'\n').unwrap() + 1;
    let num_end = line_end + pdf[line_end..].iter().position(|&c| c == b'\n').unwrap();
    pdf.splice(line_end..num_end, b"9".to_vec());
    assert_count_agrees("startxref -> 9", pdf);
}

#[test]
fn test_a_truncated_xref_table_still_counts_its_pages() {
    let mut pdf = healthy();
    let at = find(&pdf, b"xref\n0 ").expect("xref header");
    // `/Size` and the subsection header claim more entries than follow.
    let after_header = at + 5;
    let nl = after_header
        + pdf[after_header..]
            .iter()
            .position(|&c| c == b'\n')
            .unwrap();
    pdf.splice(after_header..nl, b"0 99".to_vec());
    assert_count_agrees("xref subsection claims 99 entries", pdf);
}

#[test]
fn test_shifted_xref_offsets_still_count_their_pages() {
    let mut pdf = healthy();
    // Every 10-digit offset in the xref table moved by one byte: each entry
    // now points just past the start of its object, the classic shape that
    // sends a reader into reconstruction.
    let at = find(&pdf, b"xref\n").expect("xref");
    let tail = pdf.split_off(at);
    let mut fixed = Vec::with_capacity(tail.len());
    let mut i = 0;
    while i < tail.len() {
        if i + 10 <= tail.len() && tail[i..i + 10].iter().all(u8::is_ascii_digit) {
            let v: u64 = std::str::from_utf8(&tail[i..i + 10])
                .unwrap()
                .parse()
                .unwrap();
            fixed.extend_from_slice(format!("{:010}", v + 1).as_bytes());
            i += 10;
        } else {
            fixed.push(tail[i]);
            i += 1;
        }
    }
    pdf.extend_from_slice(&fixed);
    assert_count_agrees("every xref offset off by one", pdf);
}

/// Item 1 of the report: recovery is ~300x a clean open, and *"whatever the
/// recovery scan does, it is not bounded relative to the document"*.
///
/// A ratio is the wrong gate — a 2.7 ms clean open makes any fixed overhead
/// look like a multiple, and on a 2 KB fixture the ratio is dominated by
/// process noise. What matters is that recovery is bounded at all, so this
/// asserts a wall-clock ceiling generous enough never to fire on a healthy
/// machine and tight enough to catch an unbounded scan.
#[test]
fn test_recovery_from_a_damaged_xref_is_bounded() {
    let mut pdf = healthy();
    let at = find(&pdf, b"startxref").expect("startxref");
    let line_end = at + pdf[at..].iter().position(|&c| c == b'\n').unwrap() + 1;
    let num_end = line_end + pdf[line_end..].iter().position(|&c| c == b'\n').unwrap();
    pdf.splice(line_end..num_end, b"9".to_vec());

    let started = common::cost::thread_cpu();
    if let Ok(doc) = PdfDocument::from_bytes(pdf) {
        let _ = doc.page_count();
        let _ = doc.extract_text(0);
    }
    let took = common::cost::thread_cpu().saturating_sub(started);
    assert!(
        took.as_secs() < 10,
        "recovering a three-page, two-kilobyte document took {took:?}. \
         Annex C.1 makes exceeding an implementation limit an error, not an \
         unbounded computation"
    );
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}
