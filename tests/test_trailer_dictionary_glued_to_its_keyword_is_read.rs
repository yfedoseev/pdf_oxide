//! A trailer whose dictionary follows the `trailer` keyword with no byte
//! between them is read, so an incrementally updated file reports the pages
//! of its last revision.
//!
//! ISO 32000-1:2008 §7.5.5: the trailer is "the keyword trailer followed by
//! a dictionary"; nothing requires a line break between the two, and a
//! writer that emits `trailer<</Size 6/Root 1 0 R/Prev 1234>>` on one line
//! is conforming. The classic xref parser broke its subsection loop on the
//! keyword and then read the dictionary from the *following* lines, so a
//! same-line dictionary — with its `/Prev` — was dropped whole. On a file
//! of three revisions whose last cross-reference section lists only the
//! catalog (the shape a linearizing writer leaves), losing that `/Prev`
//! means the replaced page-tree root is never seen: a three-page document
//! reported one page, and the two added pages were unreachable.
//!
//! Two fixtures that differ only in the byte between `trailer` and `<<`.

use pdf_oxide::PdfDocument;

const PAGE: &[u8] = b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]>>";

/// Three revisions: a one-page document; an update that replaces the page
/// tree root with a three-page one; and a final section listing only the
/// catalog, reaching everything else through `/Prev`.
fn three_revisions(separator: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut offset = std::collections::HashMap::new();
    let obj = |out: &mut Vec<u8>,
               offset: &mut std::collections::HashMap<u32, usize>,
               num: u32,
               body: &[u8]| {
        offset.insert(num, out.len());
        out.extend_from_slice(format!("{num} 0 obj\n").as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    };
    let entry = |offset: &std::collections::HashMap<u32, usize>, num: u32| -> Vec<u8> {
        format!("{:010} 00000 n \n", offset[&num]).into_bytes()
    };
    let trailer = |out: &mut Vec<u8>, body: &[u8], start: usize| {
        out.extend_from_slice(b"trailer");
        out.extend_from_slice(separator);
        out.extend_from_slice(body);
        out.extend_from_slice(format!("\nstartxref\n{start}\n%%EOF\n").as_bytes());
    };

    // revision 1 — one page
    obj(&mut out, &mut offset, 1, b"<</Type/Catalog/Pages 2 0 R>>");
    obj(&mut out, &mut offset, 2, b"<</Type/Pages/Kids[3 0 R]/Count 1>>");
    obj(&mut out, &mut offset, 3, PAGE);
    let rev1 = out.len();
    out.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for n in 1..=3 {
        out.extend_from_slice(&entry(&offset, n));
    }
    trailer(&mut out, b"<</Size 4/Root 1 0 R>>", rev1);

    // revision 2 — the page tree root is replaced, two pages are added
    obj(&mut out, &mut offset, 2, b"<</Type/Pages/Kids[3 0 R 4 0 R 5 0 R]/Count 3>>");
    obj(&mut out, &mut offset, 4, PAGE);
    obj(&mut out, &mut offset, 5, PAGE);
    let rev2 = out.len();
    out.extend_from_slice(b"xref\n2 1\n");
    out.extend_from_slice(&entry(&offset, 2));
    out.extend_from_slice(b"4 2\n");
    out.extend_from_slice(&entry(&offset, 4));
    out.extend_from_slice(&entry(&offset, 5));
    trailer(&mut out, format!("<</Size 6/Root 1 0 R/Prev {rev1}>>").as_bytes(), rev2);

    // revision 3 — lists the catalog only; everything else is behind /Prev
    let rev3 = out.len();
    out.extend_from_slice(b"xref\n1 1\n");
    out.extend_from_slice(&entry(&offset, 1));
    trailer(&mut out, format!("<</Size 6/Root 1 0 R/Prev {rev2}>>").as_bytes(), rev3);
    out
}

fn pages_of(pdf: Vec<u8>) -> (usize, Vec<bool>) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let n = doc.page_count().expect("page_count");
    let reachable = (0..3).map(|i| doc.get_page(i).is_ok()).collect();
    (n, reachable)
}

#[test]
fn test_trailer_glued_to_its_keyword_reaches_the_last_revision() {
    let (n, reachable) = pages_of(three_revisions(b""));
    assert_eq!(n, 3, "the last revision's page tree has three pages");
    assert_eq!(reachable, vec![true, true, true], "every page is reachable");
}

#[test]
fn test_trailer_on_its_own_line_reads_the_same() {
    // The control: the shape every parser already read.
    let (n, reachable) = pages_of(three_revisions(b"\n"));
    assert_eq!(n, 3);
    assert_eq!(reachable, vec![true, true, true]);
}

#[test]
fn test_the_two_files_differ_only_in_that_byte() {
    let glued = three_revisions(b"");
    let spaced = three_revisions(b"\n");
    // Three trailers, so three bytes of difference — and offsets shift by
    // one per trailer, which is the whole difference between the files.
    let glued_trailers = glued.windows(9).filter(|w| w == b"trailer<<").count();
    let spaced_trailers = spaced.windows(9).filter(|w| w == b"trailer\n<").count();
    assert_eq!((glued_trailers, spaced_trailers), (3, 3));
}
