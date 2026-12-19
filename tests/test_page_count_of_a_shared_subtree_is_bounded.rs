//! Counting the pages of a tree whose nodes share subtrees is bounded.
//!
//! With no `/Count` on the root, `page_count` counts by walking the tree. That
//! walk had a depth cap but no visit budget, so a node listed several times in
//! its parent's `/Kids`, nested level after level, was walked once per path:
//! three references per level, twenty levels deep, is 3^20 walks. The page-tree
//! walkers that build the page list share a guard with a total visit budget;
//! the count walks under the same guard, so it ends. A tree with more paths
//! than the budget has no count this reader can give, and says so with an
//! error rather than return the pages it reached.

use pdf_oxide::PdfDocument;
use std::sync::mpsc;
use std::time::Duration;

/// A root `/Pages` with no `/Count` over `depth` levels of `/Pages` nodes,
/// each listing the next level three times; the last lists one page.
fn shared_subtrees(depth: usize) -> Vec<u8> {
    let first = 10;
    let leaf = first + depth;
    let mut objects: Vec<(usize, String)> = vec![
        (1, "<< /Type /Catalog /Pages 3 0 R >>".into()),
        (3, format!("<< /Type /Pages /Kids [{first} 0 R {first} 0 R {first} 0 R] >>")),
    ];
    for level in 0..depth {
        let node = first + level;
        let child = if level + 1 < depth { node + 1 } else { leaf };
        objects.push((
            node,
            format!("<< /Type /Pages /Kids [{child} 0 R {child} 0 R {child} 0 R] >>"),
        ));
    }
    objects.push((leaf, "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 200 200] >>".into()));

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = vec![None; leaf + 1];
    for (id, body) in &objects {
        offsets[*id] = Some(pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", leaf + 1).as_bytes());
    for off in &offsets[1..] {
        match off {
            Some(off) => pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes()),
            None => pdf.extend_from_slice(b"0000000000 65535 f \n"),
        }
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", leaf + 1)
            .as_bytes(),
    );
    pdf
}

/// `page_count` on `pdf`, in a thread given two minutes to finish.
fn count_within_two_minutes(pdf: Vec<u8>) -> pdf_oxide::Result<usize> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let doc = PdfDocument::from_bytes(pdf).expect("open");
        let _ = tx.send(doc.page_count());
    });
    rx.recv_timeout(Duration::from_secs(120))
        .expect("page_count did not finish")
}

/// Twenty levels of three is 3^21 paths to the one page, more than the walk
/// may take: the count ends, and is an error, not the pages reached before
/// the walk stopped.
#[test]
fn test_counting_nested_shared_subtrees_ends() {
    match count_within_two_minutes(shared_subtrees(20)) {
        Err(pdf_oxide::Error::RecursionLimitExceeded(_)) => {},
        other => panic!("expected the walk limit as an error, got {other:?}"),
    }
}

/// Eight levels of three is 3^9 paths, within the walk's limit: each path
/// to the page is a page of the document, as a page listed twice is shown
/// twice.
#[test]
fn test_a_shared_subtree_within_the_limit_is_counted_per_path() {
    let count = count_within_two_minutes(shared_subtrees(8)).expect("page_count");
    assert_eq!(count, 3usize.pow(9));
}
