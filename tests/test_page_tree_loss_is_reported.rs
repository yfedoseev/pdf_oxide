//! Pages lost to a broken page tree are reported, not silently subtracted.
//!
//! `count_pages_recursive` has eight exits that give up on a node — a depth
//! cap, a load failure, a non-dictionary, a `/Pages` node with no `/Kids`, an
//! unknown `/Type`, and three error arms inside the `/Kids` loop. Every one
//! returned `Ok(0)` or skipped the branch with nothing but a `log::warn!`,
//! which is off unless the host installs a logger — and none of this crate's
//! own binaries installs one.
//!
//! **This site does not lose text, it loses PAGES.** A subtree that fails to
//! load is subtracted from the count, so those pages are invisible to every API
//! on the document — `page_count`, iteration, extraction, render — and the
//! caller receives a shorter document that looks entirely healthy.
//!
//! ISO 32000-1:2008 §7.7.3.2 (`docs/spec/pdf.md`:5137) makes `/Kids` and
//! `/Count` required entries of a page tree node, so a node missing them is
//! malformed and saying so is a statement about the file. The depth and
//! recursion caps are ours, and are reported under a different category for
//! that reason: a consumer needs to know whether to repair the document or
//! raise a limit.

use pdf_oxide::document::PdfDocument;

/// A document whose `/Pages` node has three kids, one of which is a `/Pages`
/// node with **no `/Kids` array** — malformed per §7.7.3.2. The pages under it
/// cannot be counted.
///
/// **The root carries no `/Count`, and that is required to reach the code under
/// test.** `page_count` reads the root's `/Count` first
/// (`get_page_count_standard`) and only walks the tree when that fails, so a
/// fixture with a valid `/Count` returns the declared number without ever
/// recursing — which is exactly what the first version of this fixture did, and
/// what the premise assertion below caught.
fn page_tree_with_a_broken_subtree() -> Vec<u8> {
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_vec(),
        // Malformed: a /Pages node with no /Kids.
        b"<< /Type /Pages /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_vec(),
    ])
}

/// The same shape, entirely well-formed.
fn healthy_page_tree() -> Vec<u8> {
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        // Also without /Count, so the control walks the same code path as the
        // broken fixture rather than short-circuiting on the declared number.
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_vec(),
    ])
}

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

fn count_and_warnings(pdf: Vec<u8>) -> (usize, Vec<String>) {
    let doc = PdfDocument::from_bytes(pdf).expect("open fixture");
    let n = doc.page_count().unwrap_or(0);
    let w = doc
        .structured_warnings()
        .iter()
        .filter(|w| w.message.contains("page tree node"))
        .map(|w| w.message.clone())
        .collect();
    (n, w)
}

#[test]
fn test_broken_subtree_is_reported() {
    let (count, warnings) = count_and_warnings(page_tree_with_a_broken_subtree());
    // Premise: the tree must actually lose a branch, or the assertion below
    // proves nothing. /Count claims 3; the malformed node contributes none.
    assert_eq!(
        count, 2,
        "premise: the two well-formed pages must be counted and the malformed \
         subtree dropped; if this is 3 the fixture never reached the page-tree walk"
    );
    assert!(
        !warnings.is_empty(),
        "pages vanished from the count and nothing was reported; the caller sees a \
         shorter document that looks healthy"
    );
}

#[test]
fn test_report_names_the_node_that_was_lost() {
    // A diagnostic that says only "something failed" leaves the caller no
    // better off than the log line they never saw.
    let (_, warnings) = count_and_warnings(page_tree_with_a_broken_subtree());
    assert!(
        warnings.iter().any(|m| m.contains("no /Kids array")),
        "the report must say WHICH node and WHY.\nGot: {warnings:?}"
    );
}

#[test]
fn test_healthy_page_tree_reports_nothing() {
    // The counter-case. Without it, "report unconditionally" would satisfy the
    // tests above and stamp every well-formed document with a false alarm.
    let (count, warnings) = count_and_warnings(healthy_page_tree());
    assert_eq!(count, 2, "the healthy tree must count both pages");
    assert!(
        warnings.is_empty(),
        "nothing was lost, so nothing may be reported.\nGot: {warnings:?}"
    );
}
