//! An explicit link destination reports the page's POSITION, not its object
//! number.
//!
//! ISO 32000-1:2008 §12.3.2.2 gives an explicit destination its target page as
//! an indirect reference. The reference names the page *object*; the
//! destination's page is its 0-based *position* in the page tree. The two are
//! unrelated numbers, and `parse_destination` returned the object id:
//!
//! ```ignore
//! Object::Reference(r) => {
//!     // Resolve page reference to page index
//!     // For now, just use object ID as approximation
//!     r.id
//! },
//! ```
//!
//! so a link to page 2 whose page object is number 6 reported destination page
//! 6 — a plausible number, wrong by three, and wrong silently.
//!
//! The second fixture is the reason the resolution goes through the shared
//! `all_page_refs` collector rather than a private walk: a nested page tree
//! numbers its pages across subtrees, and any walk that mis-handles a node
//! under-counts every page after it. An under-counted index is again a
//! plausible-but-wrong link target.

use pdf_oxide::annotations::{LinkAction, LinkDestination};
use pdf_oxide::document::PdfDocument;

/// Two pages in a flat tree, with the objects arranged so the SECOND page is
/// object 6 — the shape the issue names. Page 1 carries a `/GoTo` link whose
/// destination array starts with a reference to it.
fn flat_tree_link_to_object_six() -> Vec<u8> {
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>".to_vec(),
        b"<< /Type /Annot /Subtype /Link /Rect [0 0 100 20] /A 5 0 R >>".to_vec(),
        b"<< /Type /Action /S /GoTo /D [6 0 R /Fit] >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_vec(),
    ])
}

/// A three-level page tree: the root's kids are two intermediate `/Pages`
/// nodes, the first holding two leaves and the second holding two more. The
/// link targets the LAST leaf, whose position is 3 and whose object number is
/// 9. Position and object number differ, and so does any count that loses a
/// subtree.
fn nested_tree_link_to_last_page() -> Vec<u8> {
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 4 >>".to_vec(),
        b"<< /Type /Pages /Parent 2 0 R /Kids [5 0 R 6 0 R] /Count 2 >>".to_vec(),
        b"<< /Type /Pages /Parent 2 0 R /Kids [8 0 R 9 0 R] /Count 2 >>".to_vec(),
        b"<< /Type /Page /Parent 3 0 R /MediaBox [0 0 200 200] /Annots [7 0 R] >>".to_vec(),
        b"<< /Type /Page /Parent 3 0 R /MediaBox [0 0 200 200] >>".to_vec(),
        b"<< /Type /Annot /Subtype /Link /Rect [0 0 100 20] \
           /A << /Type /Action /S /GoTo /D [9 0 R /Fit] >> >>"
            .to_vec(),
        b"<< /Type /Page /Parent 4 0 R /MediaBox [0 0 200 200] >>".to_vec(),
        b"<< /Type /Page /Parent 4 0 R /MediaBox [0 0 200 200] >>".to_vec(),
    ])
}

/// The same two-page shape, but reached through the annotation's own `/Dest`
/// entry rather than a `/A` GoTo action — the other route into the same
/// resolver.
fn flat_tree_dest_entry() -> Vec<u8> {
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>".to_vec(),
        b"<< /Type /Annot /Subtype /Link /Rect [0 0 100 20] /Dest [5 0 R /Fit] >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_vec(),
    ])
}

/// A destination naming an object that is not a page at all. There is no
/// position to report, so the reader must say so rather than invent one.
fn link_to_a_non_page_object() -> Vec<u8> {
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>".to_vec(),
        b"<< /Type /Annot /Subtype /Link /Rect [0 0 100 20] \
           /A << /Type /Action /S /GoTo /D [5 0 R /Fit] >> >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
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

fn destination_page(pdf: Vec<u8>) -> (Option<u32>, Vec<String>) {
    let doc = PdfDocument::from_bytes(pdf).expect("open fixture");
    let annots = doc.get_annotations(0).expect("annotations");
    // A `/Dest` entry fills `destination`; a `/A` GoTo action fills `action`.
    // Both carry the same explicit destination and both must resolve it.
    let explicit = |d: &LinkDestination| match d {
        LinkDestination::Explicit { page, .. } => Some(*page),
        _ => None,
    };
    let page = annots.iter().find_map(|a| {
        a.destination
            .as_ref()
            .and_then(explicit)
            .or_else(|| match &a.action {
                Some(LinkAction::GoTo(d)) => explicit(d),
                _ => None,
            })
    });
    let warnings = doc
        .structured_warnings()
        .iter()
        .filter(|w| w.message.contains("link destination"))
        .map(|w| w.message.clone())
        .collect();
    (page, warnings)
}

#[test]
fn test_second_page_reports_index_one_not_object_six() {
    let (page, _) = destination_page(flat_tree_link_to_object_six());
    assert_eq!(
        page,
        Some(1),
        "an explicit destination must report the target page's 0-based POSITION \
         in the page tree (§12.3.2.2). Object number 6 here means position 1; \
         reporting 6 sends the reader off the end of a two-page document"
    );
}

#[test]
fn test_nested_tree_counts_across_subtrees() {
    let (page, _) = destination_page(nested_tree_link_to_last_page());
    assert_eq!(
        page,
        Some(3),
        "the target is the last of four pages, in the second of two subtrees. \
         Position 3, object number 9 — a resolver that loses a subtree reports \
         a lower number, which is a plausible-but-wrong link target"
    );
}

#[test]
fn test_dest_entry_resolves_the_same_way() {
    let (page, _) = destination_page(flat_tree_dest_entry());
    assert_eq!(
        page,
        Some(1),
        "an annotation's own /Dest entry reaches the same resolver as a /A GoTo          action and must give the same 0-based position"
    );
}

#[test]
fn test_unresolvable_destination_is_reported() {
    // Nothing here is right to report as a page, so the answer has to be a
    // diagnostic rather than a number the caller cannot distinguish from a
    // real one.
    let (page, warnings) = destination_page(link_to_a_non_page_object());
    assert!(
        !warnings.is_empty(),
        "a destination naming a non-page object produced page {page:?} and no \
         warning, so the caller cannot tell it from a resolved destination"
    );
    assert!(
        warnings
            .iter()
            .any(|m| m.contains("5 0 R") || m.contains("5")),
        "the report must name the reference that could not be resolved.\nGot: {warnings:?}"
    );
}
