//! A page-tree entry that is an indirect reference is followed.
//!
//! `<< /Type /Pages /Kids 6 0 R /Count 3 >>` with `6 0 obj [3 0 R 4 0 R 5 0 R]`
//! read as a **childless leaf**: the walk accepted only a direct `/Kids` array,
//! so on `None` it pushed the node itself as a page. `all_page_refs` then held
//! one entry — the root — every explicit destination array failed its page
//! lookup, and `get_outline()` returned `dest: None` for every bookmark. In a
//! reader UI all bookmarks collapse onto page 1.
//!
//! ## The clause
//!
//! ISO 32000-1:2008 §7.3.10 (`docs/spec/pdf.md:1972`):
//!
//! > Any object in a PDF file may be labelled as an *indirect object*. This
//! > gives the object a unique *object identifier* by which other objects can
//! > refer to it (for example, as an element of an array or **as the value of a
//! > dictionary entry**).
//!
//! The parenthetical names this case outright. And the specification forbids
//! indirection explicitly where it means to — the cross-reference stream's
//! `/W`, `/Index` and `/Length` (`pdf.md:4062`) and the trailer's `/ID`
//! (`:3579`) all say "shall be a direct object" — and says no such thing about
//! the page tree.
//!
//! Table 30 also settles what the `array` typing of `/Kids` constrains:
//! `/Parent` in the same table is typed `dictionary` **and** required to be
//! indirect. So the type column describes the referent, not the form of the
//! entry. `tests/test_mediabox_indirect_ref.rs` already makes this argument
//! for `/MediaBox`.
//!
//! ## Scope: the issue is wrong that only the root is affected
//!
//! It states "the bug is specifically the root". `collect_page_refs_inner`
//! recurses into *itself*, so an intermediate node with an indirect `/Kids`
//! becomes a phantom page in exactly the same way and loses its whole subtree.
//! A root-scoped fix would leave that broken, which is why
//! `an_intermediate_node_with_an_indirect_kids_is_followed` exists and why the
//! fix is a shared accessor rather than a patch at one call site.
//!
//! `/Count` and `/Type` are the same class and are asserted here too: a walk
//! that resolved `/Kids` alone would still mis-skip a subtree on an indirect
//! `/Count`, or fail outright on an indirect `/Type`.

use pdf_oxide::PdfDocument;

/// Which page-tree entry the fixture stores indirectly.
#[derive(Clone, Copy, PartialEq)]
enum Indirect {
    None,
    RootKids,
    IntermediateKids,
    Count,
    Type,
}

/// A three-page document with a two-level page tree and three bookmarks, each
/// pointing at one page by an explicit destination array.
///
/// Object layout: 1 catalog, 2 root Pages, 3/4/5 the pages, 6 the outline
/// root, 7/8/9 the outline items, 10 the intermediate Pages node, 11 a spare
/// array/integer/name used for whichever entry is stored indirectly, 12/13/14
/// the content streams, 15 the shared font.
fn document(which: Indirect) -> Vec<u8> {
    // The root's Kids: page 3 plus an intermediate node holding 4 and 5.
    let root_kids = "[3 0 R 10 0 R]";
    let mid_kids = "[4 0 R 5 0 R]";

    let (root_kids_entry, mid_kids_entry, count_entry, type_entry, spare) = match which {
        Indirect::None => (
            root_kids.to_string(),
            mid_kids.to_string(),
            "3".to_string(),
            "/Pages".to_string(),
            "null".to_string(),
        ),
        Indirect::RootKids => (
            "11 0 R".to_string(),
            mid_kids.to_string(),
            "3".to_string(),
            "/Pages".to_string(),
            root_kids.to_string(),
        ),
        Indirect::IntermediateKids => (
            root_kids.to_string(),
            "11 0 R".to_string(),
            "3".to_string(),
            "/Pages".to_string(),
            mid_kids.to_string(),
        ),
        Indirect::Count => (
            root_kids.to_string(),
            mid_kids.to_string(),
            "11 0 R".to_string(),
            "/Pages".to_string(),
            "3".to_string(),
        ),
        Indirect::Type => (
            root_kids.to_string(),
            mid_kids.to_string(),
            "3".to_string(),
            "11 0 R".to_string(),
            "/Pages".to_string(),
        ),
    };

    let page = |parent: &str, n: usize| {
        format!(
            "<< /Type /Page /Parent {parent} /MediaBox [0 0 200 200] /Contents {} 0 R \
               /Resources << /Font << /F1 15 0 R >> >> >>",
            11 + n
        )
    };
    let stream = |text: &str| {
        let body = format!("BT /F1 12 Tf 20 100 Td ({text}) Tj ET");
        format!("<< /Length {} >>\nstream\n{body}\nendstream", body.len())
    };

    let objects: Vec<String> = vec![
        // 1 catalog
        "<< /Type /Catalog /Pages 2 0 R /Outlines 6 0 R >>".to_string(),
        // 2 root Pages
        format!("<< /Type {type_entry} /Kids {root_kids_entry} /Count {count_entry} >>"),
        // 3, 4, 5 pages
        page("2 0 R", 1),
        page("10 0 R", 2),
        page("10 0 R", 3),
        // 6 outline root
        "<< /Type /Outlines /First 7 0 R /Last 9 0 R /Count 3 >>".to_string(),
        // 7, 8, 9 outline items, each with an explicit destination array
        "<< /Title (One) /Parent 6 0 R /Next 8 0 R /Dest [3 0 R /XYZ 0 200 null] >>".to_string(),
        "<< /Title (Two) /Parent 6 0 R /Prev 7 0 R /Next 9 0 R /Dest [4 0 R /XYZ 0 200 null] >>"
            .to_string(),
        "<< /Title (Three) /Parent 6 0 R /Prev 8 0 R /Dest [5 0 R /XYZ 0 200 null] >>".to_string(),
        // 10 intermediate Pages node
        format!("<< /Type /Pages /Parent 2 0 R /Kids {mid_kids_entry} /Count 2 >>"),
        // 11 the spare
        spare,
        // 12, 13, 14 content streams
        stream("PAGEONE"),
        stream("PAGETWO"),
        stream("PAGETHREE"),
        // 15 the font every page references
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// The page each bookmark resolves to, in outline order.
fn bookmark_pages(which: Indirect) -> Vec<Option<usize>> {
    use pdf_oxide::outline::{Destination, OutlineItem};
    let doc = PdfDocument::from_bytes(document(which)).expect("fixture opens");
    let outline = doc
        .get_outline()
        .expect("get_outline")
        .expect("the fixture has an outline");
    fn walk(items: &[OutlineItem], out: &mut Vec<Option<usize>>) {
        for item in items {
            out.push(match item.dest {
                Some(Destination::PageIndex(p)) => Some(p),
                _ => None,
            });
            walk(&item.children, out);
        }
    }
    let mut pages = Vec::new();
    walk(&outline, &mut pages);
    pages
}

fn page_count(which: Indirect) -> usize {
    PdfDocument::from_bytes(document(which))
        .expect("fixture opens")
        .page_count()
        .expect("page_count")
}

/// **The control.** With every entry direct, the fixture must give three pages
/// and three resolved bookmarks — otherwise the assertions below are about a
/// document that never worked.
#[test]
fn test_the_all_direct_fixture_resolves_every_bookmark() {
    assert_eq!(page_count(Indirect::None), 3, "three pages");
    assert_eq!(
        bookmark_pages(Indirect::None),
        vec![Some(0), Some(1), Some(2)],
        "each bookmark points at its own page"
    );
}

/// The reported shape.
#[test]
fn test_an_indirect_root_kids_is_followed() {
    assert_eq!(
        page_count(Indirect::RootKids),
        3,
        "a root whose /Kids is `11 0 R` must still have three pages; reading \
         only the direct form makes the root itself the one and only page \
        "
    );
    assert_eq!(
        bookmark_pages(Indirect::RootKids),
        vec![Some(0), Some(1), Some(2)],
        "§7.3.10 permits a dictionary entry to be an indirect reference, so \
         every bookmark must resolve exactly as it does with a direct /Kids \
        "
    );
}

/// The issue says only the root is affected. It is not: the walk recurses into
/// the same function, so an intermediate node fails identically and takes its
/// whole subtree with it.
#[test]
fn test_an_intermediate_node_with_an_indirect_kids_is_followed() {
    assert_eq!(
        page_count(Indirect::IntermediateKids),
        3,
        "an intermediate /Pages node whose /Kids is indirect must not become a \
         phantom page and lose its subtree; the defect is not limited to \
         the root"
    );
    assert_eq!(bookmark_pages(Indirect::IntermediateKids), vec![Some(0), Some(1), Some(2)]);
}

/// `/Count` is the same class: the walk uses it to decide whether a subtree is
/// flat and, elsewhere, to skip one entirely.
#[test]
fn test_an_indirect_count_is_followed() {
    assert_eq!(page_count(Indirect::Count), 3);
    assert_eq!(
        bookmark_pages(Indirect::Count),
        vec![Some(0), Some(1), Some(2)],
        "an indirect /Count must not mis-size the tree"
    );
}

/// So is `/Type`, which two walkers turn into a hard error when absent.
#[test]
fn test_an_indirect_type_is_followed() {
    assert_eq!(page_count(Indirect::Type), 3);
    assert_eq!(
        bookmark_pages(Indirect::Type),
        vec![Some(0), Some(1), Some(2)],
        "an indirect /Type must not make the node unclassifiable"
    );
}

/// And the pages are the right pages, not merely three of something.
///
/// Without this, a walk that returned the root three times would satisfy every
/// count assertion above.
#[test]
fn test_the_pages_reached_are_the_pages_drawn() {
    for which in [
        Indirect::None,
        Indirect::RootKids,
        Indirect::IntermediateKids,
        Indirect::Count,
        Indirect::Type,
    ] {
        let doc = PdfDocument::from_bytes(document(which)).expect("opens");
        let texts: Vec<String> = (0..3)
            .map(|p| doc.extract_text(p).unwrap_or_default().trim().to_string())
            .collect();
        assert_eq!(
            texts,
            vec!["PAGEONE", "PAGETWO", "PAGETHREE"],
            "the three pages must be the three the file draws, in order"
        );
    }
}
