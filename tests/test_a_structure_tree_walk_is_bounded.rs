//! Reading a structure tree is bounded, whatever the file's links say.
//!
//! Two walks sat behind `structure_tree()` with no guard:
//!
//! - The page map that resolves each element's `/Pg` walked `/Pages` → `/Kids`
//!   with a private recursion that had no record of the nodes it had entered.
//!   The page tree is a tree (ISO 32000-1:2008 §7.7.3.2), so a `/Kids` entry
//!   naming an ancestor is a malformed file; the walk recursed into it until
//!   the stack overflowed. The document's own page-tree walk already refuses
//!   such a kid, and the page map now takes the page list from it, so a `/Pg`
//!   index is the same index `get_page` uses.
//! - Structure elements were parsed one stack frame per `/K` level. A record
//!   of the elements reached stopped a cycle, but not a long acyclic chain,
//!   and the whole-tree entry point had no element cap either. Elements are
//!   now read to a fixed depth, and stopping there is reported.

use std::sync::mpsc;
use std::time::Duration;

use pdf_oxide::PdfDocument;

fn pdf(bodies: &[String]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in bodies.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = bodies.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

/// Read the structure tree on a thread with its own stack, and give up after
/// `secs`. Returns the number of root elements and the document's warnings.
fn read_tree(bytes: Vec<u8>, secs: u64) -> (usize, Vec<String>) {
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .stack_size(8 << 20)
        .spawn(move || {
            let doc = PdfDocument::from_bytes(bytes).expect("fixture parses");
            let roots = doc
                .structure_tree()
                .expect("tree reads")
                .map_or(0, |t| t.root_elements.len());
            let warnings = doc
                .structured_warnings()
                .into_iter()
                .map(|w| w.message)
                .collect();
            let _ = tx.send((roots, warnings));
        })
        .unwrap();
    rx.recv_timeout(Duration::from_secs(secs))
        .expect("structure_tree must return; it looped or overflowed")
}

/// `/Pages` lists itself among its kids, beside the one real page.
#[test]
fn test_a_page_tree_that_contains_itself_does_not_recurse_forever() {
    let bytes = pdf(&[
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 4 0 R /MarkInfo << /Marked true >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R 2 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_string(),
        "<< /Type /StructTreeRoot /K 5 0 R >>".to_string(),
        "<< /Type /StructElem /S /P /P 4 0 R /Pg 3 0 R /K 0 >>".to_string(),
    ]);
    let (roots, _) = read_tree(bytes, 20);
    assert_eq!(roots, 1);
}

/// 50,000 nested elements with no cycle: each element's only child is the
/// next. One stack frame per level overflows any thread's stack.
#[test]
fn test_a_deep_acyclic_element_chain_is_bounded_in_depth() {
    let depth = 50_000;
    let mut bodies = vec![
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 4 0 R /MarkInfo << /Marked true >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_string(),
        "<< /Type /StructTreeRoot /K 5 0 R >>".to_string(),
    ];
    for i in 0..depth {
        let me = 5 + i;
        let parent = if i == 0 { 4 } else { me - 1 };
        bodies.push(if i + 1 < depth {
            format!("<< /Type /StructElem /S /Div /P {parent} 0 R /K {} 0 R >>", me + 1)
        } else {
            format!("<< /Type /StructElem /S /P /P {parent} 0 R /Pg 3 0 R /K 0 >>")
        });
    }
    let (roots, warnings) = read_tree(pdf(&bodies), 60);
    assert_eq!(roots, 1);
    assert!(
        warnings.iter().any(|w| w.contains("structure")),
        "stopping at the depth limit must be reported: {warnings:?}"
    );
}

/// **The control.** A small, well-formed tree reads whole, with no warning
/// about the structure tree.
#[test]
fn test_a_well_formed_tree_is_unchanged() {
    let bytes = pdf(&[
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 4 0 R /MarkInfo << /Marked true >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_string(),
        "<< /Type /StructTreeRoot /K 5 0 R >>".to_string(),
        "<< /Type /StructElem /S /Document /P 4 0 R /K [6 0 R 7 0 R] >>".to_string(),
        "<< /Type /StructElem /S /H1 /P 5 0 R /Pg 3 0 R /K 0 >>".to_string(),
        "<< /Type /StructElem /S /P /P 5 0 R /Pg 3 0 R /K 1 >>".to_string(),
    ]);
    let (roots, warnings) = read_tree(bytes, 20);
    assert_eq!(roots, 1);
    assert!(!warnings.iter().any(|w| w.contains("structure")), "{warnings:?}");
}
