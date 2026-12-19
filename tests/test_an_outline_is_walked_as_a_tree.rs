//! The outline is walked as the tree the specification defines it to be.
//!
//! ISO 32000-1:2008 §12.3.3 (Table 153): each outline item names its `/Parent`,
//! its `/Prev` and `/Next` siblings, and its `/First` and `/Last` children.
//! "The items at each level of the hierarchy form a linked list", so an item
//! is reached once, from its parent or its preceding sibling. A reference back
//! to an item already reached is therefore a malformed file, never a legal
//! outline.
//!
//! The walker trusted the links. A `/Next` pointing back looped forever while
//! the item list grew without bound; a `/First` pointing back recursed until
//! the stack overflowed; a long acyclic chain of `/First` children did the
//! same one frame per level. And an item whose destination failed to resolve
//! was dropped together with its whole subtree, silently.
//!
//! Each case now ends: a revisit stops that branch, the walk is bounded in
//! depth and in items, an item keeps its place with no destination when its
//! destination cannot be read, and every one of these is reported as a
//! structured warning.

use std::sync::mpsc;
use std::time::Duration;

use pdf_oxide::outline::OutlineItem;
use pdf_oxide::PdfDocument;

/// A PDF whose objects 1.. are `bodies`, with object 1 the catalog.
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

/// Catalog, pages, one page, the outline root (object 4); outline items follow
/// as objects 5.. .
fn with_items(items: &[String]) -> Vec<u8> {
    let mut bodies = vec![
        "<< /Type /Catalog /Pages 2 0 R /Outlines 4 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_string(),
        format!("<< /Type /Outlines /First 5 0 R /Last 5 0 R /Count {} >>", items.len()),
    ];
    bodies.extend_from_slice(items);
    pdf(&bodies)
}

/// Run `get_outline` on another thread and give up after `secs`: before the
/// fix a `/Next` cycle never returns.
fn outline_within(doc: PdfDocument, secs: u64) -> (PdfDocument, Option<Vec<OutlineItem>>) {
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .stack_size(8 << 20)
        .spawn(move || {
            let outline = doc.get_outline().expect("outline reads");
            let _ = tx.send((doc, outline));
        })
        .unwrap();
    rx.recv_timeout(Duration::from_secs(secs))
        .expect("get_outline must return; it looped or overflowed")
}

fn titles(items: &[OutlineItem]) -> Vec<String> {
    items.iter().map(|i| i.title.clone()).collect()
}

fn warned(doc: &PdfDocument, needle: &str) -> bool {
    doc.structured_warnings()
        .iter()
        .any(|w| w.message.contains(needle))
}

#[test]
fn test_a_next_cycle_ends_after_each_item_once() {
    let bytes = with_items(&[
        "<< /Title (A) /Parent 4 0 R /Next 6 0 R >>".to_string(),
        "<< /Title (B) /Parent 4 0 R /Prev 5 0 R /Next 5 0 R >>".to_string(),
    ]);
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let (doc, outline) = outline_within(doc, 10);
    assert_eq!(titles(&outline.expect("two items")), ["A", "B"]);
    assert!(warned(&doc, "outline"), "the cycle must be reported");
}

#[test]
fn test_a_first_cycle_ends_without_overflowing_the_stack() {
    let bytes = with_items(&["<< /Title (A) /Parent 4 0 R /First 5 0 R >>".to_string()]);
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let (doc, outline) = outline_within(doc, 10);
    let outline = outline.expect("one item");
    assert_eq!(titles(&outline), ["A"]);
    assert!(outline[0].children.is_empty(), "A cannot be its own child");
    assert!(warned(&doc, "outline"), "the cycle must be reported");
}

/// No cycle at all: 50,000 levels of `/First`, each item the only child of the
/// one before. Recursing once per level overflows any thread's stack.
#[test]
fn test_a_deep_acyclic_chain_is_bounded_in_depth() {
    let depth = 50_000;
    let items: Vec<String> = (0..depth)
        .map(|i| {
            let me = 5 + i;
            let parent = if i == 0 { 4 } else { me - 1 };
            if i + 1 < depth {
                format!("<< /Title (L{i}) /Parent {parent} 0 R /First {} 0 R >>", me + 1)
            } else {
                format!("<< /Title (L{i}) /Parent {parent} 0 R >>")
            }
        })
        .collect();
    let doc = PdfDocument::from_bytes(with_items(&items)).unwrap();
    let (doc, outline) = outline_within(doc, 60);
    let outline = outline.expect("the chain's top levels");
    assert_eq!(titles(&outline), ["L0"]);
    assert!(warned(&doc, "outline"), "stopping at the depth limit must be reported");
}

/// An item whose `/A` names an object that does not parse keeps its place (and
/// its children) with no destination, rather than vanishing with them.
#[test]
fn test_an_item_whose_destination_cannot_be_read_keeps_its_place() {
    let bytes = with_items(&[
        "<< /Title (A) /Parent 4 0 R /Next 6 0 R >>".to_string(),
        "<< /Title (B) /Parent 4 0 R /Prev 5 0 R /A 9 0 R /First 7 0 R /Next 8 0 R >>".to_string(),
        "<< /Title (B1) /Parent 6 0 R >>".to_string(),
        "<< /Title (C) /Parent 4 0 R /Prev 6 0 R >>".to_string(),
        ">> ] )".to_string(),
    ]);
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let (doc, outline) = outline_within(doc, 10);
    let outline = outline.expect("three items");
    assert_eq!(titles(&outline), ["A", "B", "C"]);
    assert!(outline[1].dest.is_none());
    assert_eq!(titles(&outline[1].children), ["B1"]);
    assert!(warned(&doc, "outline"), "the unreadable destination must be reported");
}

/// **The control.** A well-formed two-level outline reads as before, with no
/// warning.
#[test]
fn test_a_well_formed_outline_is_unchanged() {
    let bytes = with_items(&[
        "<< /Title (A) /Parent 4 0 R /First 7 0 R /Last 8 0 R /Next 6 0 R /Dest [3 0 R /Fit] >>"
            .to_string(),
        "<< /Title (B) /Parent 4 0 R /Prev 5 0 R >>".to_string(),
        "<< /Title (A1) /Parent 5 0 R /Next 8 0 R >>".to_string(),
        "<< /Title (A2) /Parent 5 0 R /Prev 7 0 R >>".to_string(),
    ]);
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let (doc, outline) = outline_within(doc, 10);
    let outline = outline.expect("two items");
    assert_eq!(titles(&outline), ["A", "B"]);
    assert_eq!(titles(&outline[0].children), ["A1", "A2"]);
    assert!(outline[0].dest.is_some());
    assert!(!warned(&doc, "outline"));
}
