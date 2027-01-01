//! Removing a page leaves no catalog entry pointing at it.
//!
//! The document outline (§12.3.3), named destinations (§12.3.2.3), the open
//! action (§12.6), page labels (§12.4.2) and the structure tree
//! (§14.7.4.4) all name pages. The save dropped a removed page but none of
//! those entries: outline items and named destinations led nowhere, the
//! structure tree kept the page's elements, and page labels stayed keyed to
//! the old page indices, so every later page took the wrong label.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::extractors::page_labels::PageLabelExtractor;
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

/// Three pages (objects 3, 4, 5) labelled `i`, `ii`, `1`; outline items
/// `A`, `B`, `C` to each page; a named destination `second` and the open
/// action to page 2; and a structure tree with one paragraph per page.
fn pdf() -> Vec<u8> {
    let page = |n: usize| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /StructParents {} \
             /Contents {} 0 R /Resources << /Font << /F1 20 0 R >> >> >>",
            n - 1,
            5 + n
        )
    };
    let content = |n: usize| {
        let c = format!("/P << /MCID 0 >> BDC BT /F1 12 Tf 20 100 Td (Page {n}) Tj ET EMC");
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len())
    };
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /Outlines 9 0 R /OpenAction [4 0 R /Fit] \
         /Names << /Dests << /Names [(second) [4 0 R /Fit]] >> >> \
         /PageLabels << /Nums [0 << /S /r >> 2 << /S /D >>] >> \
         /StructTreeRoot 13 0 R /MarkInfo << /Marked true >> >>"
            .into(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>".into(),
        page(1),
        page(2),
        page(3),
        content(1),
        content(2),
        content(3),
        "<< /Type /Outlines /First 10 0 R /Last 12 0 R /Count 3 >>".into(),
        "<< /Title (A) /Parent 9 0 R /Next 11 0 R /Dest [3 0 R /Fit] >>".into(),
        "<< /Title (B) /Parent 9 0 R /Prev 10 0 R /Next 12 0 R /Dest [4 0 R /Fit] >>".into(),
        "<< /Title (C) /Parent 9 0 R /Prev 11 0 R /Dest [5 0 R /Fit] >>".into(),
        "<< /Type /StructTreeRoot /K 14 0 R /ParentTree 18 0 R /ParentTreeNextKey 3 >>".into(),
        "<< /Type /StructElem /S /Document /P 13 0 R /K [15 0 R 16 0 R 17 0 R] >>".into(),
        "<< /Type /StructElem /S /P /P 14 0 R /Pg 3 0 R /K 0 >>".into(),
        "<< /Type /StructElem /S /P /P 14 0 R /Pg 4 0 R /K 0 >>".into(),
        "<< /Type /StructElem /S /P /P 14 0 R /Pg 5 0 R /K 0 >>".into(),
        "<< /Nums [0 [15 0 R] 1 [16 0 R] 2 [17 0 R]] >>".into(),
        "null".into(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".into(),
    ];
    objects.truncate(20);
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

/// The document without its second page: removed, with a page moved after
/// that, not among those selected, and not among those extracted.
fn without_page_two() -> [PdfDocument; 4] {
    let edited = |edit: &dyn Fn(&mut DocumentEditor)| {
        let mut editor = DocumentEditor::from_bytes(pdf()).unwrap();
        edit(&mut editor);
        editor.save_to_bytes().unwrap()
    };
    [
        edited(&|editor| editor.remove_page(1).unwrap()),
        edited(&|editor| {
            editor.remove_page(1).unwrap();
            editor.move_page(0, 0).unwrap();
        }),
        edited(&|editor| editor.select_pages(&[0, 2]).unwrap()),
        DocumentEditor::from_bytes(pdf())
            .unwrap()
            .extract_pages_to_bytes(&[0, 2])
            .unwrap(),
    ]
    .map(|saved| PdfDocument::from_bytes(saved).unwrap())
}

#[test]
fn test_outline_items_to_a_removed_page_are_dropped() {
    for doc in without_page_two() {
        let outline = doc.get_outline().unwrap().unwrap_or_default();
        let titles: Vec<&str> = outline.iter().map(|i| i.title.as_str()).collect();
        assert_eq!(titles, vec!["A", "C"]);
    }
}

#[test]
fn test_named_destination_and_open_action_to_a_removed_page_are_dropped() {
    for doc in without_page_two() {
        let catalog = doc.catalog().unwrap();
        let catalog = catalog.as_dict().unwrap();
        assert!(!catalog.contains_key("OpenAction"), "open action to a removed page");
        let names = doc.resolve_object(catalog.get("Names").unwrap()).unwrap();
        let dests = names
            .as_dict()
            .and_then(|n| n.get("Dests"))
            .map(|d| doc.resolve_object(d).unwrap());
        let has_second = dests
            .as_ref()
            .and_then(|d| d.as_dict())
            .and_then(|d| d.get("Names"))
            .and_then(|n| n.as_array())
            .is_some_and(|n| n.iter().any(|e| e.as_string() == Some(&b"second"[..])));
        assert!(!has_second, "named destination to a removed page");
    }
}

#[test]
fn test_page_labels_follow_the_remaining_pages() {
    for doc in without_page_two() {
        let ranges = PageLabelExtractor::extract(&doc).unwrap();
        assert_eq!(PageLabelExtractor::get_all_labels(&ranges, 2), vec!["i", "1"]);
    }
}

#[test]
fn test_structure_tree_keeps_only_remaining_pages() {
    for doc in without_page_two() {
        let catalog = doc.catalog().unwrap();
        let root = doc
            .resolve_object(catalog.as_dict().unwrap().get("StructTreeRoot").unwrap())
            .unwrap();
        let document = doc
            .resolve_object(root.as_dict().unwrap().get("K").unwrap())
            .unwrap();
        let kids = doc
            .resolve_object(document.as_dict().unwrap().get("K").unwrap())
            .unwrap();
        let kids = kids.as_array().unwrap();
        assert_eq!(kids.len(), 2, "{kids:?}");
        for kid in kids {
            let elem = doc.resolve_object(kid).unwrap();
            let pg = elem.as_dict().unwrap().get("Pg").cloned();
            assert!(
                matches!(pg, Some(Object::Reference(_))),
                "element names a page that is in the document: {pg:?}"
            );
            let page = doc.resolve_object(pg.as_ref().unwrap()).unwrap();
            assert!(!matches!(page, Object::Null), "dangling /Pg");
        }
    }
}
