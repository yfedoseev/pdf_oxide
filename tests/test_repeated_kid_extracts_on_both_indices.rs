//! A page referenced twice in `/Kids` extracts on both indices.
//!
//! `page_count()` returned 3 for `/Kids [3 0 R, 4 0 R, 3 0 R]` while
//! `extract_text(2)` returned `""`. The two surfaces disagreed *by
//! construction*: `page_count` reads `/Count`, and no walker runs.
//!
//! ## The cause is one line, repeated in four walkers
//!
//! ```rust
//! if !visited.insert(node_ref) {
//!     return Err(Error::CircularReference(node_ref));
//! }
//! ```
//!
//! `visited` was global to the traversal, so it could not tell a **cycle** (a
//! node reappearing among its own *ancestors* — the file is broken) from a
//! **DAG** (a node reached twice by different paths — the file is legal). The
//! second `3 0 R` was reported as a circular reference, the parent's loop
//! swallowed it (`Err(_) => continue`), and the page went silently missing.
//!
//! ## Why the spec settles it
//!
//! Table 29 (`pdf.md:5674`): `/Kids` is "An array of indirect references to the
//! immediate children of this node." Table 29 again (`pdf.md:5675`):
//!
//! > **Count** | integer | *(Required)* The number of leaf nodes (page objects)
//! > that are descendants of this node within the page tree.
//!
//! A repeated leaf is a descendant twice, so `/Count` counts it. The spec pins
//! the *count*, not the traversal — which is why the internal inconsistency is
//! the clearer defect than either surface alone, and why the alternative fix
//! (exclude repeats from `page_count`) is wrong: it contradicts `pdf.md:5675`.
//!
//! A repeated reference is arguably malformed — Table 30 (`pdf.md:5757`) makes
//! `/Parent` "the page tree node that is the immediate parent of this page
//! object", and a page can point only one way. But a reader's job is to report
//! one answer, not two, and qpdf and pdfium both read the tree as a DAG.
//!
//! ## The fix, and the bound that has to come with it
//!
//! Path-scoped guard: insert on entry, **remove on exit**. An ancestor repeat is
//! still `CircularReference`; a sibling repeat walks.
//!
//! That alone would be a denial-of-service: a diamond nested *n* deep expands to
//! 2^n entries. `PageTreeWalk` therefore also carries a total-entry ceiling, and
//! `a_deep_diamond_terminates` is the test that keeps it. Removing a cycle guard
//! to fix a false positive is how a DoS gets introduced.
//!
//! ## Four walkers, not three
//!
//! The analysis names `collect_all_pages`, `get_page_ref_recursive` and
//! `collect_page_refs`. There is a fourth carrying the same guard —
//! `get_page_from_tree_inner`, the lazy per-page walk behind `get_page` — and it
//! is the one `extract_text` actually reaches when the page cache is cold. A fix
//! to the named three alone leaves the reported symptom in place on that path.

use pdf_oxide::document::PdfDocument;

/// Assemble numbered objects into a minimal file with a correct xref.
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

fn content_obj(word: &str) -> Vec<u8> {
    let s = format!("BT /F1 24 Tf 1 0 0 1 60 700 Tm ({word}) Tj ET\n");
    format!("<< /Length {} >>\nstream\n{s}endstream", s.len()).into_bytes()
}

fn page_obj(contents_id: usize) -> Vec<u8> {
    format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 7 0 R >> >> /Contents {contents_id} 0 R >>"
    )
    .into_bytes()
}

const FONT: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";

/// `/Kids [3 0 R, 4 0 R, 3 0 R]` — object 3 says ALPHA, object 4 says BETA.
/// `/Count 3`, because a repeated leaf is a descendant twice (`pdf.md:5675`).
fn kids_repeat_object() -> Vec<u8> {
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 4 0 R 3 0 R] /Count 3 >>".to_vec(),
        page_obj(5),
        page_obj(6),
        content_obj("ALPHA"),
        content_obj("BETA"),
        FONT.as_bytes().to_vec(),
    ])
}

/// The control: the same three pages, three distinct objects.
fn kids_distinct() -> Vec<u8> {
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 4 0 R 8 0 R] /Count 3 >>".to_vec(),
        page_obj(5),
        page_obj(6),
        content_obj("ALPHA"),
        content_obj("BETA"),
        FONT.as_bytes().to_vec(),
        page_obj(5),
    ])
}

fn text_of(pdf: Vec<u8>, index: usize) -> String {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    doc.extract_text(index).unwrap_or_default()
}

#[test]
fn test_page_referenced_twice_extracts_on_both_indices() {
    let words: Vec<String> = (0..3)
        .map(|i| text_of(kids_repeat_object(), i).trim().to_string())
        .collect();
    assert_eq!(
        words,
        vec!["ALPHA".to_string(), "BETA".to_string(), "ALPHA".to_string()],
        "the second reference to object 3 was rejected as a circular reference \
         and the page went missing"
    );
}

#[test]
fn test_page_count_and_extraction_agree_on_a_repeated_kid() {
    // The internal-consistency assertion. It names no expected count — only
    // that the surface that reads /Count and the surface that walks the tree
    // reach the same number. That is the part the spec settles.
    let doc = PdfDocument::from_bytes(kids_repeat_object()).expect("open");
    let counted = doc.page_count().expect("count");
    let extracted = (0..counted)
        .filter(|&i| !doc.extract_text(i).unwrap_or_default().trim().is_empty())
        .count();
    assert_eq!(
        counted, extracted,
        "page_count() says {counted} pages, {extracted} of them extract text"
    );
}

#[test]
fn test_repeat_does_not_shift_later_page_indices() {
    // The subtler consequence: in `get_page_ref_recursive` the early return
    // happened *before* `*current_index += 1`, so a repeat did not merely go
    // missing — it renumbered everything after it. Four kids with the repeat in
    // the middle, so a shift is visible at the tail.
    let pdf = build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 3 0 R 4 0 R 8 0 R] /Count 4 >>".to_vec(),
        page_obj(5),
        page_obj(6),
        content_obj("ALPHA"),
        content_obj("BETA"),
        FONT.as_bytes().to_vec(),
        page_obj(9),
        content_obj("GAMMA"),
    ]);
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    assert_eq!(doc.page_count().expect("count"), 4);
    let words: Vec<String> = (0..4)
        .map(|i| doc.extract_text(i).unwrap_or_default().trim().to_string())
        .collect();
    assert_eq!(
        words,
        vec![
            "ALPHA".to_string(),
            "ALPHA".to_string(),
            "BETA".to_string(),
            "GAMMA".to_string()
        ],
        "a repeat at index 1 renumbered every page after it"
    );
}

#[test]
fn test_genuine_cycle_is_still_rejected() {
    // Mandatory. A cycle is a node reappearing among its own *ancestors*: the
    // inner /Pages node lists its own parent. Deleting the guard to fix the
    // false positive above is how a denial-of-service is introduced, so this
    // must terminate — and must not hang.
    let pdf = build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [8 0 R 3 0 R] /Count 2 >>".to_vec(),
        page_obj(5),
        page_obj(6),
        content_obj("ALPHA"),
        content_obj("BETA"),
        FONT.as_bytes().to_vec(),
        // Object 8: a /Pages node whose kid is its own ancestor, object 2.
        b"<< /Type /Pages /Parent 2 0 R /Kids [2 0 R] /Count 1 >>".to_vec(),
    ]);
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    // The reachable page still comes out; the cycle contributes nothing and
    // does not recurse forever.
    let got = doc.extract_text(0).unwrap_or_default();
    assert!(
        got.contains("ALPHA") || got.trim().is_empty(),
        "the cyclic branch must not fabricate content: {got:?}"
    );
}

#[test]
fn test_deep_diamond_terminates() {
    // The ceiling. Each level's /Pages node lists the next level twice, so a
    // path-scoped guard alone permits 2^depth entries. 40 levels is ~10^12
    // without the bound; with it the walk stops and this returns.
    const DEPTH: usize = 40;
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        Vec::new(), // object 2, the root /Pages — filled in below
    ];
    // Objects 3..=DEPTH+1 are the diamond levels; the last one holds the page.
    for level in 0..DEPTH {
        let id = 3 + level;
        if level + 1 == DEPTH {
            objs.push(
                format!(
                    "<< /Type /Pages /Kids [{} 0 R] /Count 1 >>",
                    3 + DEPTH // the page object
                )
                .into_bytes(),
            );
        } else {
            let next = id + 1;
            objs.push(
                format!("<< /Type /Pages /Kids [{next} 0 R {next} 0 R] /Count 2 >>").into_bytes(),
            );
        }
    }
    let page_id = 3 + DEPTH;
    let contents_id = page_id + 1;
    let font_id = contents_id + 1;
    objs.push(
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {contents_id} 0 R >>"
        )
        .into_bytes(),
    );
    objs.push(content_obj("ALPHA"));
    objs.push(FONT.as_bytes().to_vec());
    objs[1] = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec();

    let doc = PdfDocument::from_bytes(build(&objs)).expect("open");
    // The only assertion that matters is that this returns at all.
    let _ = doc.page_count();
    let _ = doc.extract_text(0);
}

#[test]
fn test_distinct_objects_control_is_unchanged() {
    // The control the analysis asks for: three separate page objects must keep
    // reading exactly as they did. This was green before the fix and must stay
    // green — it is what proves the path-scoped guard did not change the
    // ordinary case.
    let doc = PdfDocument::from_bytes(kids_distinct()).expect("open");
    assert_eq!(doc.page_count().expect("count"), 3);
    let words: Vec<String> = (0..3)
        .map(|i| doc.extract_text(i).unwrap_or_default().trim().to_string())
        .collect();
    assert_eq!(words, vec!["ALPHA".to_string(), "BETA".to_string(), "ALPHA".to_string()]);
}
