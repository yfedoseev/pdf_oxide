use super::*;

/// The smallest document that opens; these tests exercise `/K` parsing and
/// never read the page tree, so the receiver only has to exist.
fn minimal_pdf() -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let objs: [&[u8]; 3] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>",
    ];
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

#[test]
fn parse_budget_unbounded_never_exceeds() {
    // The default (general-purpose) guard imposes no cap: a huge element
    // count must not trip it, so `parse_structure_tree` returns the whole tree.
    let guard = ParseBudget::unbounded();
    assert!(!guard.exceeded(0));
    assert!(!guard.exceeded(MAX_STRUCT_ELEMENTS + 1));
    assert!(!guard.exceeded(usize::MAX));
    // `None` budget is the unbounded guard.
    assert!(!ParseBudget::from_option(None).exceeded(usize::MAX));
}

#[test]
fn parse_budget_bounded_caps_element_count() {
    // A bounded guard (Some(duration)) still applies the companion element
    // cap, deterministically, independent of wall-clock timing.
    let guard = ParseBudget::from_option(Some(Duration::from_secs(3600)));
    assert!(!guard.exceeded(MAX_STRUCT_ELEMENTS));
    assert!(guard.exceeded(MAX_STRUCT_ELEMENTS + 1));
}

/// Table 324: an MCR without /Pg is on the page of the element that holds
/// it, not the first page; with /Pg of its own, that page.
#[test]
fn test_mcr_without_pg_takes_its_elements_page() {
    let doc = PdfDocument::from_bytes(minimal_pdf()).expect("open");
    let page_map = HashMap::new();
    let mut d = HashMap::new();
    d.insert("Type".to_string(), Object::Name("MCR".to_string()));
    d.insert("MCID".to_string(), Object::Integer(4));
    let obj = Object::Dictionary(d);
    let mcr = parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), Some(3))
        .unwrap()
        .expect("an MCR");
    assert!(
        matches!(
            mcr,
            StructChild::MarkedContentRef {
                mcid: 4,
                page: 3,
                ..
            }
        ),
        "{mcr:?}"
    );
}

/// A tree whose elements name no class has no use for the root's class
/// map, and a map that cannot be found sends a load through the search of
/// the whole file.
#[test]
fn test_a_tree_whose_elements_name_no_class_leaves_the_class_map_unread() {
    let objects: &[&str] = &[
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 5 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>",
        "<< /Length 0 >>\nstream\n\nendstream",
        "<< /Type /StructTreeRoot /ClassMap 99 0 R /K [6 0 R] >>",
        "<< /Type /StructElem /S /P /P 5 0 R /Pg 3 0 R /K 0 >>",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for at in &offsets {
        pdf.extend_from_slice(format!("{at:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    CLASS_MAP_RESOLVES.with(|n| n.set(0));
    let tree = doc.structure_tree().expect("tree").expect("a tree");
    assert_eq!(tree.root_elements.len(), 1);
    assert_eq!(CLASS_MAP_RESOLVES.with(std::cell::Cell::get), 0);
}

/// The objects of a document, numbered from 1, as a file.
fn pdf_of(objects: &[String]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for at in &offsets {
        pdf.extend_from_slice(format!("{at:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

/// A page kept on its own from a longer tagged document: its tree and
/// parent tree still describe the `missing` pages before it, whose page
/// objects are no longer in the page tree. Each missing page has three
/// elements holding MCIDs 0, 1 and 2. The page itself draws three runs
/// top to bottom with MCIDs 0, 1 and 2, and its tree orders them 2, 0, 1.
fn page_kept_from_a_longer_document(missing: usize) -> Vec<u8> {
    Shape {
        missing,
        ..Shape::default()
    }
    .pdf()
}

/// The variations of [`page_kept_from_a_longer_document`].
struct Shape {
    missing: usize,
    /// The page's elements are kids of the first left-out page's first
    /// element, while their `/P` still names the document element.
    misfiled: bool,
    /// The type of the page's first element (MCID 2).
    first_role: &'static str,
    /// The first left-out page has a link annotation, which a `Link`
    /// element owns through the parent tree's next key; the kept page
    /// has an empty `Div` element, which owns nothing.
    link: bool,
    /// The link annotation is on the kept page (its `/P`), though the
    /// `Link` element names a left-out page.
    link_on_kept_page: bool,
    /// The first left-out page's first element has a kid on the kept
    /// page (MCID 3) that the parent tree does not list.
    unlisted_kid: bool,
    /// The page's element with MCID 0 names the font as its `/Pg`.
    stale_kid_page: bool,
    /// The document element names the font as its `/Pg`.
    stale_document_page: bool,
    /// The page's element with MCID 1 is listed by the parent tree but
    /// is no element's kid.
    orphan: bool,
    /// The left-out pages' objects are emptied to null, as a tool that
    /// keeps one page of a document may leave them.
    null_pages: bool,
}

impl Default for Shape {
    fn default() -> Self {
        Self {
            missing: 0,
            misfiled: false,
            first_role: "P",
            link: false,
            link_on_kept_page: false,
            unlisted_kid: false,
            stale_document_page: false,
            stale_kid_page: false,
            orphan: false,
            null_pages: false,
        }
    }
}

impl Shape {
    fn pdf(&self) -> Vec<u8> {
        // 1 catalog, 2 pages, 3 page, 4 content, 5 root, 6 font,
        // 7 document element, 8 parent tree, 9-11 the page's elements,
        // then per missing page: its page object and three elements,
        // then the link's three objects, then the unlisted kid.
        let missing = self.missing;
        let key = missing;
        let first_missing = 12;
        let missing_obj = |i: usize, k: usize| first_missing + i * 4 + k;
        let link_obj = first_missing + missing * 4;
        let unlisted_obj = link_obj + if self.link { 3 } else { 0 };
        let mut doc_kids: Vec<String> = Vec::new();
        let mut nums = String::new();
        for i in 0..missing {
            let owners: Vec<String> = (1..=3)
                .map(|k| format!("{} 0 R", missing_obj(i, k)))
                .collect();
            doc_kids.extend(owners.iter().cloned());
            nums.push_str(&format!("{i} [{}] ", owners.join(" ")));
        }
        if !self.misfiled {
            doc_kids.extend(["9 0 R", "10 0 R"].map(String::from));
            if !self.orphan {
                doc_kids.push("11 0 R".into());
            }
        }
        // The page's MCIDs 0, 1, 2 belong to objects 10, 11, 9.
        nums.push_str(&format!("{key} [10 0 R 11 0 R 9 0 R]"));
        if self.link {
            doc_kids.insert(0, format!("{link_obj} 0 R"));
            doc_kids.push(format!("{} 0 R", link_obj + 2));
            nums.push_str(&format!(" {} {link_obj} 0 R", key + 1));
        }
        let next_key = if self.link { key + 2 } else { key + 1 };
        let content = "BT /F1 12 Tf \
                 /P << /MCID 0 >> BDC 1 0 0 1 40 250 Tm (Alpha) Tj EMC \
                 /P << /MCID 1 >> BDC 1 0 0 1 40 200 Tm (Beta) Tj EMC \
                 /P << /MCID 2 >> BDC 1 0 0 1 40 150 Tm (Gamma) Tj EMC ET";
        let document_page = if self.stale_document_page {
            "/Pg 6 0 R "
        } else {
            ""
        };
        let kid_page = if self.stale_kid_page { 6 } else { 3 };
        let first_role = self.first_role;
        let mut objects: Vec<String> = vec![
            "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> \
                 /StructTreeRoot 5 0 R >>"
                .into(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
                     /Resources << /Font << /F1 6 0 R >> >> /StructParents {key} >>"
            ),
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
            format!(
                "<< /Type /StructTreeRoot /K [7 0 R] /ParentTree 8 0 R \
                     /ParentTreeNextKey {next_key} >>"
            ),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".into(),
            format!(
                "<< /Type /StructElem /S /Document /P 5 0 R {document_page}/K [{}] >>",
                doc_kids.join(" ")
            ),
            format!("<< /Nums [{nums}] >>"),
            format!("<< /Type /StructElem /S /{first_role} /P 7 0 R /Pg 3 0 R /K 2 >>"),
            format!("<< /Type /StructElem /S /P /P 7 0 R /Pg {kid_page} 0 R /K 0 >>"),
            "<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 1 >>".into(),
        ];
        for i in 0..missing {
            objects.push(if self.null_pages {
                "null".into()
            } else {
                "<< /Type /Page /MediaBox [0 0 300 300] >>".into()
            });
            for mcid in 0..3 {
                let first = i == 0 && mcid == 0;
                let kids = if self.misfiled && first {
                    "[0 9 0 R 10 0 R 11 0 R]".to_string()
                } else if self.unlisted_kid && first {
                    format!("[0 {unlisted_obj} 0 R]")
                } else {
                    mcid.to_string()
                };
                objects.push(format!(
                    "<< /Type /StructElem /S /P /P 7 0 R /Pg {} 0 R /K {kids} >>",
                    missing_obj(i, 0)
                ));
            }
        }
        if self.link {
            let annot_page = if self.link_on_kept_page {
                3
            } else {
                first_missing
            };
            objects.push(format!(
                "<< /Type /StructElem /S /Link /P 7 0 R /Pg {first_missing} 0 R \
                     /K << /Type /OBJR /Obj {} 0 R >> >>",
                link_obj + 1
            ));
            objects.push(format!(
                "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /P {annot_page} 0 R \
                     /StructParent {} >>",
                key + 1
            ));
            objects.push("<< /Type /StructElem /S /Div /P 7 0 R /Pg 3 0 R >>".into());
        }
        if self.unlisted_kid {
            objects.push(format!(
                "<< /Type /StructElem /S /Span /P {} 0 R /Pg 3 0 R /K 3 >>",
                missing_obj(0, 1)
            ));
        }
        pdf_of(&objects)
    }
}

/// Every marked-content reference of the tree, depth first: its MCID and
/// the page it is on.
fn marked_content_in_tree_order(tree: &StructTreeRoot) -> Vec<(u32, u32)> {
    fn walk(elem: &StructElem, out: &mut Vec<(u32, u32)>) {
        for child in &elem.children {
            match child {
                StructChild::StructElem(e) => walk(e, out),
                StructChild::MarkedContentRef { mcid, page, .. } => out.push((*mcid, *page)),
                _ => {},
            }
        }
    }
    let mut out = Vec::new();
    for root in &tree.root_elements {
        walk(root, &mut out);
    }
    out
}

/// Table 323: `/Pg` is the page an element's content is on. An element
/// whose `/Pg` names a page object that is not one of the document's
/// pages has its content on no page of this document, not on the first.
#[test]
fn test_content_of_an_element_whose_page_is_not_in_the_document_is_on_no_page() {
    let doc = PdfDocument::from_bytes(page_kept_from_a_longer_document(2)).expect("open");
    let tree = doc.structure_tree().expect("tree").expect("a tree");
    assert_eq!(marked_content_in_tree_order(&tree), vec![(2, 0), (0, 0), (1, 0)]);
}

/// The tree read for reading order is reached from the document's own
/// content through the parent tree (§14.7.4.4): the elements that hold
/// content of pages the document does not have are not read at all.
#[test]
fn test_reading_order_tree_reads_only_elements_reached_from_the_documents_content() {
    let doc = PdfDocument::from_bytes(page_kept_from_a_longer_document(40)).expect("open");
    STRUCT_ELEMS_READ.with(|n| n.set(0));
    let tree = doc.struct_tree_trustworthy().expect("a tree");
    // The document element and the page's three elements.
    assert_eq!(STRUCT_ELEMS_READ.with(std::cell::Cell::get), 4);
    assert_eq!(marked_content_in_tree_order(&tree), vec![(2, 0), (0, 0), (1, 0)]);
}

/// A tree whose `/K` entries reach the page's elements by another way
/// than their `/P` chains reads them where `/K` puts them: a left-out
/// page's element whose kids are on an owner's way is read.
#[test]
fn test_reading_order_tree_whose_kids_disagree_with_their_parent_links_reads_them() {
    let pdf = Shape {
        missing: 3,
        misfiled: true,
        ..Shape::default()
    }
    .pdf();
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    STRUCT_ELEMS_READ.with(|n| n.set(0));
    let tree = doc.struct_tree_trustworthy().expect("a tree");
    // The document element, the left-out element holding the page's
    // elements, and those three.
    assert_eq!(STRUCT_ELEMS_READ.with(std::cell::Cell::get), 5);
    let whole = doc.structure_tree().expect("tree").expect("a tree");
    assert_eq!(marked_content_in_tree_order(&tree), marked_content_in_tree_order(&whole));
    assert_eq!(marked_content_in_tree_order(&tree), vec![(2, 0), (0, 0), (1, 0)]);
}

/// A tree whose parent tree lists an owner no `/K` entry reaches is read
/// in full: the walk that did not meet it gives the whole tree's read.
#[test]
fn test_reading_order_tree_with_an_owner_no_kid_reaches_is_read_in_full() {
    let pdf = Shape {
        missing: 3,
        orphan: true,
        ..Shape::default()
    }
    .pdf();
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    STRUCT_ELEMS_READ.with(|n| n.set(0));
    let tree = doc.struct_tree_trustworthy().expect("a tree");
    // The scoped walk (the document element and two of the page's
    // elements), then the whole tree (also the left-out pages' nine).
    assert_eq!(STRUCT_ELEMS_READ.with(std::cell::Cell::get), 3 + (3 + 9));
    let whole = doc.structure_tree().expect("tree").expect("a tree");
    assert_eq!(marked_content_in_tree_order(&tree), marked_content_in_tree_order(&whole));
}

/// A tree that describes no more than the document is read as it always
/// was: every element once.
#[test]
fn test_reading_order_tree_of_a_document_with_all_its_pages_reads_every_element_once() {
    let doc = PdfDocument::from_bytes(page_kept_from_a_longer_document(0)).expect("open");
    STRUCT_ELEMS_READ.with(|n| n.set(0));
    let tree = doc.struct_tree_trustworthy().expect("a tree");
    assert_eq!(STRUCT_ELEMS_READ.with(std::cell::Cell::get), 4);
    assert_eq!(marked_content_in_tree_order(&tree), vec![(2, 0), (0, 0), (1, 0)]);
}

/// A page whose `forms` forms all share one `/Resources` dictionary, whose
/// `/XObject` map names `names` objects the file does not hold.
fn forms_sharing_one_wide_resource_dictionary(forms: usize, names: usize) -> Vec<u8> {
    // 1 catalog, 2 pages, 3 page, 4 page XObject map, 5 shared resources,
    // 6 shared XObject map, then the forms.
    let form_names: Vec<String> = (0..forms).map(|i| format!("/F{i} {} 0 R", 7 + i)).collect();
    let shared: Vec<String> = (0..names)
        .map(|i| format!("/X{i} {} 0 R", 7 + forms + i))
        .collect();
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
             /Resources << /XObject 4 0 R >> >>"
            .into(),
        format!("<< {} >>", form_names.join(" ")),
        "<< /XObject 6 0 R >>".into(),
        format!("<< {} >>", shared.join(" ")),
    ];
    for i in 0..forms {
        objects.push(format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /StructParents {i} \
                 /Resources 5 0 R /Length 0 >>\nstream\n\nendstream"
        ));
    }
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for at in &offsets {
        pdf.extend_from_slice(format!("{at:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

/// The walk for the content streams' keys is bounded by what it holds: a
/// resource dictionary shared by many forms is opened once, and every
/// object it puts aside is charged to the budget, so the walk either
/// finishes or gives up without holding more than the budget allows.
#[test]
fn test_content_stream_walk_holds_no_more_than_its_budget() {
    let doc = PdfDocument::from_bytes(forms_sharing_one_wide_resource_dictionary(200, 3000))
        .expect("open");
    CONTENT_WALK_MOST_PENDING.with(|n| n.set(0));
    let mut budget = CONTENT_SCOPE_BUDGET;
    let keys = content_stream_keys(&doc, &mut budget).expect("the walk finishes");
    assert_eq!(keys.len(), 200, "every form's key is found");
    // The page holder, 200 forms and the shared map's 3000 names, once.
    assert!(CONTENT_SCOPE_BUDGET - budget <= 1 + 200 + 3000, "{budget}");
    assert!(CONTENT_WALK_MOST_PENDING.with(std::cell::Cell::get) <= 1 + 200 + 3000);

    // A budget the walk cannot finish within: it gives up, having held
    // no more than that budget.
    CONTENT_WALK_MOST_PENDING.with(|n| n.set(0));
    let mut small = 1000;
    assert!(content_stream_keys(&doc, &mut small).is_none());
    assert!(CONTENT_WALK_MOST_PENDING.with(std::cell::Cell::get) <= 1000);
}

/// A tagged page's structure content and table elements are handed out
/// as the lists the document keeps: two reads of a page give the same
/// list, not two copies.
#[test]
fn test_reads_of_a_tagged_pages_structure_share_one_list() {
    let pdf = Shape {
        first_role: "Table",
        ..Shape::default()
    }
    .pdf();
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let options = crate::converters::ConversionOptions::default();
    doc.to_markdown(0, &options).expect("markdown");
    let content = doc.page_structure_content(0).expect("the page's content");
    let again = doc.page_structure_content(0).expect("the page's content");
    assert!(std::sync::Arc::ptr_eq(&content, &again));
    let tables = doc.page_table_elements(0).expect("the page's tables");
    let again = doc.page_table_elements(0).expect("the page's tables");
    assert!(std::sync::Arc::ptr_eq(&tables, &again));
}

/// A structure element's `/Pg` that names an object that is not a page
/// at all says nothing of where its content is: the element is on its
/// parent's page, as an element without `/Pg` is, and the file is
/// reported.
#[test]
fn test_an_element_whose_page_entry_names_no_page_object_takes_its_parents_page() {
    let pdf = Shape {
        stale_kid_page: true,
        ..Shape::default()
    }
    .pdf();
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let tree = doc.structure_tree().expect("tree").expect("a tree");
    assert_eq!(marked_content_in_tree_order(&tree), vec![(2, 0), (0, 0), (1, 0)]);
    let warnings = doc.structured_warnings();
    assert_eq!(
        warnings
            .iter()
            .filter(|w| w.message.contains("/Pg"))
            .count(),
        1,
        "{warnings:?}"
    );
}

/// An object reference with no `/Pg` under an element of a left-out page
/// is on the page its annotation is on (Table 168 `/P`), when that page
/// is the document's.
#[test]
fn test_an_object_reference_under_a_left_out_element_keeps_its_annotations_page() {
    let pdf = Shape {
        missing: 1,
        link: true,
        link_on_kept_page: true,
        ..Shape::default()
    }
    .pdf();
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let tree = doc.structure_tree().expect("tree").expect("a tree");
    let StructChild::StructElem(link) = &tree.root_elements[0].children[0] else {
        panic!("the link element first");
    };
    assert!(
        matches!(link.children[0], StructChild::ObjectReference { page: Some(0), .. }),
        "{:?}",
        link.children
    );
}

/// A left-out page's element may hold a kid on the kept page that the
/// parent tree does not list; the tree read for reading order holds the
/// same marked content, in the same order, as the whole tree.
#[test]
fn test_reading_order_tree_keeps_an_unlisted_kid_on_a_kept_page() {
    let pdf = Shape {
        missing: 2,
        unlisted_kid: true,
        ..Shape::default()
    }
    .pdf();
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let whole = doc.structure_tree().expect("tree").expect("a tree");
    let read = doc.struct_tree_trustworthy().expect("a tree");
    assert_eq!(marked_content_in_tree_order(&read), marked_content_in_tree_order(&whole));
    assert_eq!(marked_content_in_tree_order(&read)[0], (3, 0));
}

/// A walk that falls back to the whole tree reports what the file holds
/// once, not once for each pass.
#[test]
fn test_a_tree_read_twice_by_its_fallback_reports_each_finding_once() {
    let pdf = Shape {
        missing: 3,
        orphan: true,
        stale_document_page: true,
        ..Shape::default()
    }
    .pdf();
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    doc.struct_tree_trustworthy().expect("a tree");
    let warnings = doc.structured_warnings();
    assert_eq!(
        warnings
            .iter()
            .filter(|w| w.message.contains("/Pg"))
            .count(),
        1,
        "{warnings:?}"
    );
}

/// The parent tree's walk is bounded by what it holds: a leaf with more
/// entries than the budget allows ends the walk.
#[test]
fn test_parent_tree_walk_holds_no_more_entries_than_its_budget() {
    let nums: String = (0..5000).map(|k| format!("{k} null ")).collect();
    let objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_string(),
        format!("<< /Nums [{nums}] >>"),
    ];
    let doc = PdfDocument::from_bytes(pdf_of(&objects)).expect("open");
    let tree = Object::Reference(ObjectRef::new(4, 0));
    assert!(number_tree_entries(&doc, &tree, &mut 1000).is_none());
    let entries = number_tree_entries(&doc, &tree, &mut 10_000).expect("all of it");
    assert_eq!(entries.len(), 5000);
}

/// A tree whose `/ParentTreeNextKey` the pages' keys cover holds no
/// page the document left out: its parent tree is not read at all.
#[test]
fn test_reading_order_tree_whose_next_key_the_pages_cover_reads_no_parent_tree() {
    let doc = PdfDocument::from_bytes(page_kept_from_a_longer_document(0)).expect("open");
    doc.struct_tree_trustworthy().expect("a tree");
    assert!(!doc.object_is_cached(ObjectRef::new(8, 0)), "the parent tree was read");
    // A document that left pages out reads it.
    let doc = PdfDocument::from_bytes(page_kept_from_a_longer_document(2)).expect("open");
    doc.struct_tree_trustworthy().expect("a tree");
    assert!(doc.object_is_cached(ObjectRef::new(8, 0)));
}

/// An element that owns an annotation of a page the document left out
/// (a parent-tree entry no annotation of the document names) is not
/// read either; an element of the kept page that owns nothing still is.
#[test]
fn test_reading_order_tree_reads_no_owner_of_a_left_out_pages_annotation() {
    let pdf = Shape {
        missing: 2,
        link: true,
        ..Shape::default()
    }
    .pdf();
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    STRUCT_ELEMS_READ.with(|n| n.set(0));
    let tree = doc.struct_tree_trustworthy().expect("a tree");
    // The document element, the page's three, its empty one.
    assert_eq!(STRUCT_ELEMS_READ.with(std::cell::Cell::get), 5);
    assert_eq!(marked_content_in_tree_order(&tree), vec![(2, 0), (0, 0), (1, 0)]);
    assert!(matches!(
        tree.root_elements[0].children.last(),
        Some(StructChild::StructElem(div)) if div.struct_type == StructType::Div
    ));
    // The whole tree still holds it.
    let whole = doc.structure_tree().expect("tree").expect("a tree");
    assert!(matches!(
        &whole.root_elements[0].children[0],
        StructChild::StructElem(link) if link.struct_type == StructType::Link
    ));
}

/// A page left out of the document may leave its object emptied to null
/// (§7.3.10): an element whose `/Pg` names it is on no page of the
/// document, and the tree read for reading order does not read it.
#[test]
fn test_an_element_whose_page_object_is_emptied_is_on_no_page() {
    let pdf = Shape {
        missing: 3,
        null_pages: true,
        ..Shape::default()
    }
    .pdf();
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let whole = doc.structure_tree().expect("tree").expect("a tree");
    assert_eq!(marked_content_in_tree_order(&whole), vec![(2, 0), (0, 0), (1, 0)]);
    STRUCT_ELEMS_READ.with(|n| n.set(0));
    let read = doc.struct_tree_trustworthy().expect("a tree");
    assert_eq!(STRUCT_ELEMS_READ.with(std::cell::Cell::get), 4);
    assert_eq!(marked_content_in_tree_order(&read), vec![(2, 0), (0, 0), (1, 0)]);
    assert!(doc
        .structured_warnings()
        .iter()
        .all(|w| !w.message.contains("/Pg")));
}

/// An /MCID no `u32` can hold must be dropped, not wrapped onto a real one.
///
/// Table 324 (`docs/spec/pdf.md`:35912) types /MCID as "integer", and a PDF
/// integer is signed and unbounded, so a file may legally carry values
/// outside `u32`. `as u32` wraps them: 2^32 becomes **0**, and a real MCID
/// 0 exists on very nearly every tagged page — so the out-of-range element
/// silently claims another element's content. -1 wraps to 4294967295.
///
/// Dropping is the correct response rather than clamping: an identifier
/// outside the range cannot match any marked-content sequence actually
/// present in the stream, so there is nothing right to attach it to.
#[test]
fn test_out_of_range_mcid_is_dropped_not_wrapped() {
    let doc = PdfDocument::from_bytes(minimal_pdf()).expect("open");
    let (role_map, page_map) = (HashMap::new(), HashMap::new());
    let root = HashMap::new();
    let class_map = ClassMap::of(&doc, &root);

    for (label, value) in [
        ("2^32 wraps to 0", 4_294_967_296_i64),
        ("2^32 + 7 wraps to 7", 4_294_967_303_i64),
        ("-1 wraps to u32::MAX", -1_i64),
        ("2^31 is a stand-in id of an owned annotation", 2_147_483_648_i64),
        ("u32::MAX is a stand-in id of an owned annotation", 4_294_967_295_i64),
    ] {
        let mut parent = StructElem::new(StructType::P);
        let mut count = 0usize;
        let mut visited = Visited::default();
        let mut owners = HashMap::new();
        parse_k_children(
            &doc,
            &Object::Integer(value),
            &mut parent,
            &role_map,
            &class_map,
            &page_map,
            ParseBudget::unbounded(),
            &mut count,
            &mut visited,
            &mut owners,
            Below::default(),
            0,
        )
        .expect("parse");
        assert!(
            parent.children.is_empty(),
            "{label}: an out-of-range /MCID must not become a child ({value})"
        );
    }
}

/// The counter-case: identifiers that DO fit are still accepted, including
/// the boundary value. Without this the fix could be "drop everything".
#[test]
fn test_in_range_mcid_is_still_accepted() {
    let doc = PdfDocument::from_bytes(minimal_pdf()).expect("open");
    let (role_map, page_map) = (HashMap::new(), HashMap::new());
    let root = HashMap::new();
    let class_map = ClassMap::of(&doc, &root);

    for value in [0_i64, 1, 2_147_483_647] {
        let mut parent = StructElem::new(StructType::P);
        let mut count = 0usize;
        let mut visited = Visited::default();
        let mut owners = HashMap::new();
        parse_k_children(
            &doc,
            &Object::Integer(value),
            &mut parent,
            &role_map,
            &class_map,
            &page_map,
            ParseBudget::unbounded(),
            &mut count,
            &mut visited,
            &mut owners,
            Below::default(),
            0,
        )
        .expect("parse");
        assert_eq!(parent.children.len(), 1, "/MCID {value} is representable and must be kept");
        match &parent.children[0] {
            StructChild::MarkedContentRef { mcid, .. } => {
                assert_eq!(u64::from(*mcid), value as u64, "the identifier must survive intact")
            },
            other => panic!("expected a MarkedContentRef, got {other:?}"),
        }
    }
}

#[test]
fn test_struct_type_mapping() {
    let role_map = {
        let mut map = HashMap::new();
        map.insert("Heading1".to_string(), "H1".to_string());
        map
    };

    let mapped = role_map
        .get("Heading1")
        .map(|s| s.as_str())
        .unwrap_or("Heading1");
    assert_eq!(mapped, "H1");
}

#[test]
fn test_decode_text_string_utf8() {
    let text = b"Hello World";
    assert_eq!(decode_text_string(text), "Hello World");
}

#[test]
fn test_decode_text_string_utf16be() {
    // UTF-16BE BOM + "AB"
    let bytes = vec![0xFE, 0xFF, 0x00, 0x41, 0x00, 0x42];
    assert_eq!(decode_text_string(&bytes), "AB");
}

#[test]
fn test_decode_text_string_utf16le() {
    // UTF-16LE BOM + "AB"
    let bytes = vec![0xFF, 0xFE, 0x41, 0x00, 0x42, 0x00];
    assert_eq!(decode_text_string(&bytes), "AB");
}

#[test]
fn test_decode_text_string_pdfdoc_encoding() {
    // ASCII subset works as PDFDocEncoding
    let bytes = vec![0x48, 0x65, 0x6C, 0x6C, 0x6F]; // "Hello"
    let result = decode_text_string(&bytes);
    assert_eq!(result, "Hello");
}

#[test]
fn test_resolve_object_direct() {
    // Direct object should be returned as-is
    let obj = Object::Integer(42);
    let doc = {
        let pdf = build_test_pdf();
        PdfDocument::from_bytes(pdf).unwrap()
    };
    let result = resolve_object(&doc, &obj).unwrap();
    assert_eq!(*result, Object::Integer(42));
}

fn minimal_test_doc() -> PdfDocument {
    let pdf = build_test_pdf();
    PdfDocument::from_bytes(pdf).unwrap()
}

#[test]
fn test_parse_marked_content_ref_not_dict() {
    let doc = minimal_test_doc();
    let obj = Object::Integer(5);
    let page_map = HashMap::new();
    let result =
        parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), None).unwrap();
    assert!(result.is_none());
}

#[test]
fn test_parse_marked_content_ref_wrong_type() {
    let doc = minimal_test_doc();
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("NotMCR".to_string()));
    dict.insert("MCID".to_string(), Object::Integer(5));
    let obj = Object::Dictionary(dict);
    let page_map = HashMap::new();
    let result =
        parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), None).unwrap();
    assert!(result.is_none());
}

#[test]
fn test_parse_marked_content_ref_missing_mcid() {
    let doc = minimal_test_doc();
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("MCR".to_string()));
    let obj = Object::Dictionary(dict);
    let page_map = HashMap::new();
    let result =
        parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), None).unwrap();
    assert!(result.is_none());
}

/// The MCR dictionary form of the same defect.
///
/// `parse_k_children` guards the bare-integer `/K` form; this is the other
/// door into the same association. Table 324 types `/MCID` as "integer",
/// and a PDF integer is signed and unbounded, so `as u32` wraps 2^32 onto
/// **0** and -1 onto 4294967295 — both of which are identifiers a real
/// page is likely to be using. The element would then claim another
/// element's content, which is worse than carrying no association at all.
#[test]
fn test_parse_marked_content_ref_out_of_range_mcid_is_dropped() {
    let doc = minimal_test_doc();
    let page_map = HashMap::new();

    for (label, value) in [
        ("2^32 wraps to 0", 4_294_967_296_i64),
        ("2^32 + 7 wraps to 7", 4_294_967_303_i64),
        ("-1 wraps to u32::MAX", -1_i64),
        ("2^31 is a stand-in id of an owned annotation", 2_147_483_648_i64),
        ("u32::MAX is a stand-in id of an owned annotation", 4_294_967_295_i64),
    ] {
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("MCR".to_string()));
        dict.insert("MCID".to_string(), Object::Integer(value));
        let obj = Object::Dictionary(dict);
        let result =
            parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), None).unwrap();
        assert!(
            result.is_none(),
            "{label}: an out-of-range /MCID must not become a reference ({value})"
        );
    }
}

/// The counter-case, including the boundary value, so the guard above
/// cannot be satisfied by rejecting everything.
#[test]
fn test_parse_marked_content_ref_boundary_mcid_is_accepted() {
    let doc = minimal_test_doc();
    let page_map = HashMap::new();

    for value in [0_i64, 1, 2_147_483_647] {
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("MCR".to_string()));
        dict.insert("MCID".to_string(), Object::Integer(value));
        let obj = Object::Dictionary(dict);
        let result =
            parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), None).unwrap();
        match result {
            Some(StructChild::MarkedContentRef { mcid, .. }) => {
                assert_eq!(u64::from(mcid), value as u64, "/MCID {value} must survive")
            },
            other => panic!("/MCID {value} must be accepted, got {other:?}"),
        }
    }
}

#[test]
fn test_parse_marked_content_ref_valid() {
    let doc = minimal_test_doc();
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("MCR".to_string()));
    dict.insert("MCID".to_string(), Object::Integer(7));
    let obj = Object::Dictionary(dict);
    let page_map = HashMap::new();
    let result =
        parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), None).unwrap();
    assert!(result.is_some());
    if let Some(StructChild::MarkedContentRef { mcid, page, scope }) = result {
        assert_eq!(mcid, 7);
        assert_eq!(page, 0); // default
        assert_eq!(scope, crate::structure::McidScope::Page(0));
    }
}

#[test]
fn test_parse_marked_content_ref_with_page() {
    let doc = minimal_test_doc();
    let mut page_map = HashMap::new();
    page_map.insert(10, 2u32); // object 10 -> page 2

    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("MCR".to_string()));
    dict.insert("MCID".to_string(), Object::Integer(3));
    dict.insert("Pg".to_string(), Object::Reference(crate::object::ObjectRef { id: 10, gen: 0 }));
    let obj = Object::Dictionary(dict);
    let result =
        parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), None).unwrap();
    if let Some(StructChild::MarkedContentRef { mcid, page, scope }) = result {
        assert_eq!(mcid, 3);
        assert_eq!(page, 2);
        assert_eq!(scope, crate::structure::McidScope::Page(2));
    } else {
        panic!("Expected MarkedContentRef");
    }
}

#[test]
fn test_parse_structure_tree_untagged_pdf() {
    let pdf = build_test_pdf();
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let result = parse_structure_tree(&doc).unwrap();
    assert!(result.is_none()); // No StructTreeRoot in minimal PDF
}

/// Build a minimal PDF for testing
fn build_test_pdf() -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let off1 = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let off2 = pdf.len();
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    let off3 = pdf.len();
    pdf.extend_from_slice(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n",
    );

    let xref_offset = pdf.len();
    pdf.extend_from_slice(b"xref\n0 4\n");
    pdf.extend_from_slice(b"0000000000 65535 f \r\n");
    pdf.extend_from_slice(format!("{:010} 00000 n \r\n", off1).as_bytes());
    pdf.extend_from_slice(format!("{:010} 00000 n \r\n", off2).as_bytes());
    pdf.extend_from_slice(format!("{:010} 00000 n \r\n", off3).as_bytes());
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n", xref_offset)
            .as_bytes(),
    );
    pdf
}

/// A document of one page with the structure elements `elements`, objects 7
/// and on, the first of them the root's `/K`.
fn tree_of(elements: &[String]) -> PdfDocument {
    let content = "/P << /MCID 0 >> BDC EMC";
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 4 0 R >>".into(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "null".into(),
        "<< /Type /StructTreeRoot /K 7 0 R >>".into(),
    ];
    objects.extend_from_slice(elements);
    PdfDocument::from_bytes(pdf_of(&objects)).unwrap()
}

fn elements_in(children: &[StructChild]) -> usize {
    children
        .iter()
        .map(|child| match child {
            StructChild::StructElem(elem) => 1 + elements_in(&elem.children),
            _ => 0,
        })
        .sum()
}

/// §14.7.2: the elements form a tree, so an array of them is read for one
/// parent. Two in each array that name the next array doubled the elements
/// with every array.
#[test]
fn test_an_array_of_elements_several_name_is_read_once() {
    const ARRAYS: usize = 18;
    let mut elements = vec!["<< /S /Document /Pg 3 0 R /K 8 0 R >>".to_string()];
    for next in 9..9 + ARRAYS {
        elements.push(format!("[<< /S /Div /K {next} 0 R >> << /S /Div /K {next} 0 R >>]"));
    }
    elements.push("[<< /S /P >>]".into());
    let tree = parse_structure_tree(&tree_of(&elements)).unwrap().unwrap();
    assert_eq!(elements_in(&tree.root_elements[0].children), 2 * ARRAYS + 1);
}

/// An array of marked-content identifiers means each element's own page, so
/// two elements may name one.
#[test]
fn test_an_array_of_identifiers_is_read_for_each_element() {
    let elements = [
        "<< /S /Document /K [8 0 R 9 0 R] >>".to_string(),
        "<< /S /P /Pg 3 0 R /K 10 0 R >>".into(),
        "<< /S /Span /Pg 3 0 R /K 10 0 R >>".into(),
        "[0 1]".into(),
    ];
    let tree = parse_structure_tree(&tree_of(&elements)).unwrap().unwrap();
    assert_eq!(marked_content_in_tree_order(&tree), [(0, 0), (1, 0), (0, 0), (1, 0)]);
}

/// Annex C, Table C.1: a name has at most 127 bytes. Each element, and each
/// item of its content, keeps its type's.
#[test]
fn test_a_type_name_past_the_limit_is_cut() {
    for (name, kept) in [
        ("N".repeat(127), "N".repeat(127)),
        ("N".repeat(5_000), "N".repeat(127)),
        // A character that the limit would split is left out whole.
        (format!("{}é", "N".repeat(126)), "N".repeat(126)),
    ] {
        let elements = [format!("<< /S /{name} /Pg 3 0 R /K 0 >>")];
        let tree = parse_structure_tree(&tree_of(&elements)).unwrap().unwrap();
        assert_eq!(tree.root_elements[0].struct_type, StructType::Custom(kept));
    }
}

/// §14.9.4: text given by reference reads as text written in the element, for
/// each element that names it.
#[test]
fn test_a_text_several_elements_name_is_read_for_each() {
    let elements = [
        "<< /S /Document /K [8 0 R 9 0 R 10 0 R] >>".to_string(),
        "<< /S /P /ActualText 11 0 R /Alt 12 0 R >>".into(),
        "<< /S /P /ActualText 11 0 R /E 11 0 R >>".into(),
        "<< /S /P /ActualText 13 0 R >>".into(),
        "(shared)".into(),
        "[(de) (eins) (en) (one)]".into(),
        "()".into(),
    ];
    let tree = parse_structure_tree(&tree_of(&elements)).unwrap().unwrap();
    let texts: Vec<_> = tree.root_elements[0]
        .children
        .iter()
        .filter_map(|child| match child {
            StructChild::StructElem(e) => {
                Some((e.actual_text.as_deref(), e.alt_text.as_deref(), e.expansion.as_deref()))
            },
            _ => None,
        })
        .collect();
    let shared = Some("shared");
    assert_eq!(
        texts,
        [
            (shared, Some("eins"), None),
            (shared, None, shared),
            (None, None, None)
        ]
    );
}

/// A content item means its own element's page, so two elements may name one,
/// bare, in a reference without `/Pg`, or among elements that are read once.
#[test]
fn test_content_items_several_elements_name_are_read_for_each() {
    let of_both = [(0, 0), (0, 0)];
    for (kids, expected, elements) in [
        ("0", &of_both[..], 0),
        ("<< /Type /MCR /MCID 0 >>", &of_both[..], 0),
        ("[0 << /Type /MCR /MCID 1 >>]", &[(0, 0), (1, 0), (0, 0), (1, 0)][..], 0),
        ("[0 << /S /Span /K 1 >>]", &[(0, 0), (1, 0), (0, 0)][..], 1),
        ("<< /S /Span /K 1 >>", &[(1, 0)][..], 1),
    ] {
        let tree = parse_structure_tree(&tree_of(&[
            "<< /S /Document /K [8 0 R 9 0 R] >>".to_string(),
            "<< /S /P /Pg 3 0 R /K 10 0 R >>".into(),
            "<< /S /P /Pg 3 0 R /K 10 0 R >>".into(),
            kids.into(),
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(marked_content_in_tree_order(&tree), expected, "{kids}");
        assert_eq!(elements_in(&tree.root_elements[0].children), 2 + elements, "{kids}");
    }
}

/// §14.7.3: a custom type is followed through the role map to a standard one.
/// A longer chain than any file has reason for is left where it is: each
/// element would walk it.
#[test]
fn test_a_role_map_chain_is_followed_for_a_bounded_number_of_hops() {
    let chain = |hops: usize| {
        let mut map: String = (1..hops).map(|n| format!("/R{} /R{n} ", n - 1)).collect();
        map.push_str(&format!("/R{} /H1", hops - 1));
        let root = HashMap::from([(
            "RoleMap".to_string(),
            crate::parser::parse_object(format!("<< {map} >>").as_bytes())
                .unwrap()
                .1,
        )]);
        let doc = tree_of(&["<< /S /R0 >>".to_string()]);
        let roles = role_map_of(&doc, &root).unwrap();
        let element = parse_struct_elem(
            &doc,
            &Object::Reference(ObjectRef::new(7, 0)),
            &roles,
            &ClassMap::of(&doc, &root),
            &HashMap::new(),
            ParseBudget::unbounded(),
            &mut 0,
            &mut Visited::default(),
            &mut HashMap::new(),
            &Inherited::default(),
            0,
        );
        element.unwrap().unwrap().struct_type
    };
    assert_eq!(chain(ROLE_MAP_HOPS), StructType::H1);
    assert_eq!(chain(ROLE_MAP_HOPS + 1), StructType::Custom("R16".into()));
}

/// What the elements keep of the values they name is bounded as a whole,
/// whichever entry names them and however.
#[test]
fn test_what_all_elements_hold_is_bounded() {
    const LENGTH: usize = MAX_STRUCT_TREE_BYTES / 8;
    const REPEATED_ELEMENTS: usize = 40;
    let text = "x".repeat(LENGTH);
    type Holds = fn(&StructElem) -> bool;
    let cases: [(&str, Holds); 6] = [
        ("/ActualText 8 0 R", |e| e.actual_text.is_some()),
        ("/Alt [(en) 8 0 R]", |e| e.alt_text.is_some()),
        ("/Lang 8 0 R", |e| e.lang.is_some()),
        ("/ID 8 0 R", |e| e.id.is_some()),
        ("/A 9 0 R", |e| !e.attributes.is_empty()),
        ("/C /Class", |e| !e.attributes.is_empty()),
    ];
    for (entry, holds) in cases {
        let mut kids = format!("<< /S /P {entry} >>").repeat(REPEATED_ELEMENTS);
        kids.push_str("<< /S /P /ActualText (its own) /A << /O /Layout /Width 9 >> >>");
        let doc = tree_of(&[
            format!("<< /S /Document /K [{kids}] >>"),
            format!("({text})"),
            format!("<< /O /Layout /Note ({text}) >>"),
        ]);
        let root = HashMap::from([(
            "ClassMap".to_string(),
            Object::Dictionary(HashMap::from([(
                "Class".to_string(),
                Object::Reference(ObjectRef::new(9, 0)),
            )])),
        )]);
        let mut visited = Visited::default();
        let element = parse_struct_elem(
            &doc,
            &Object::Reference(ObjectRef::new(7, 0)),
            &HashMap::new(),
            &ClassMap::of(&doc, &root),
            &HashMap::new(),
            ParseBudget::unbounded(),
            &mut 0,
            &mut visited,
            &mut HashMap::new(),
            &Inherited::default(),
            0,
        );
        let children = element.unwrap().unwrap().children;
        let (own, sharing) = children.split_last().unwrap();
        let holding = sharing
            .iter()
            .filter(|child| matches!(child, StructChild::StructElem(e) if holds(e)))
            .count();
        // The first to name an object reads it for nothing; a class is named
        // by elements alone.
        let most = MAX_STRUCT_TREE_BYTES / LENGTH;
        assert_eq!(holding, if entry == "/C /Class" { most } else { most + 1 }, "{entry}");
        // What an element has of its own is read past the limit too.
        let StructChild::StructElem(own) = own else {
            panic!("{own:?}");
        };
        assert_eq!(own.actual_text.as_deref(), Some("its own"), "{entry}");
        let width = HashMap::from([("Width".to_string(), Object::Integer(9))]);
        assert_eq!(own.attributes, width, "{entry}");
        visited.report(&doc);
        let said: Vec<String> = doc
            .structured_warnings()
            .into_iter()
            .map(|warning| warning.message)
            .collect();
        let expected = "the structure elements share more than 1048576 bytes of texts, \
                        attributes and content items; those past them are not read";
        assert_eq!(said, [expected], "{entry}");
    }
}

/// A long table whose cells each have a dozen attributes, their own, those of
/// a class, or those of an object they share, is read whole.
#[test]
fn test_the_attributes_of_a_long_table_are_all_read() {
    const CELLS: usize = 4_000;
    let attributes = "<< /O /Layout /Placement /Block /BBox [0 0 1 1] /Width 1 /Height 1 \
                      /SpaceBefore 1 /SpaceAfter 1 /StartIndent 1 /EndIndent 1 /TextAlign /End >>";
    for entry in [
        format!("/A {attributes}"),
        "/A 8 0 R".into(),
        "/C /Cell".into(),
    ] {
        let cells = format!("<< /S /TD {entry} /ActualText (x) >>").repeat(CELLS);
        let doc = tree_of(&[
            format!("<< /S /Table /K [{cells}] >>"),
            attributes.to_string(),
        ]);
        let class = HashMap::from([("Cell".to_string(), Object::Reference(ObjectRef::new(8, 0)))]);
        let root = HashMap::from([("ClassMap".to_string(), Object::Dictionary(class))]);
        let mut visited = Visited::default();
        let table = parse_struct_elem(
            &doc,
            &Object::Reference(ObjectRef::new(7, 0)),
            &HashMap::new(),
            &ClassMap::of(&doc, &root),
            &HashMap::new(),
            ParseBudget::unbounded(),
            &mut 0,
            &mut visited,
            &mut HashMap::new(),
            &Inherited::default(),
            0,
        );
        let cells = table.unwrap().unwrap().children;
        let whole = cells.iter().filter(|child| {
            matches!(child, StructChild::StructElem(e)
                if e.attributes.len() == 9 && e.actual_text.as_deref() == Some("x"))
        });
        assert_eq!(whole.count(), CELLS, "{entry}");
        assert!(!visited.allowance.is_spent(), "{entry}");
    }
}

/// A name past the limit of Annex C is cut wherever it is read, so that a
/// custom type of such a name is still followed.
#[test]
fn test_a_long_custom_type_is_followed_through_the_role_map() {
    let long = "x".repeat(200);
    let map = format!("<< /RoleMap << /A /{long} /{long} /H1 >> >>");
    let root = crate::parser::parse_object(map.as_bytes()).unwrap().1;
    let doc = tree_of(&[String::from("<< /S /A >>"), format!("<< /S /{long} >>")]);
    let root = root.as_dict().unwrap();
    for (id, role) in [(7, "A"), (8, &long[..127])] {
        let element = parse_struct_elem(
            &doc,
            &Object::Reference(ObjectRef::new(id, 0)),
            &role_map_of(&doc, root).unwrap(),
            &ClassMap::of(&doc, root),
            &HashMap::new(),
            ParseBudget::unbounded(),
            &mut 0,
            &mut Visited::default(),
            &mut HashMap::new(),
            &Inherited::default(),
            0,
        );
        let element = element.unwrap().unwrap();
        assert_eq!(element.struct_type, StructType::H1);
        assert_eq!(element.source_role.as_deref(), Some(role));
    }
}

#[test]
fn test_what_elements_add_to_the_allowance_ends() {
    let mut visited = Visited::default();
    for _ in 0..2 * MAX_BYTES_OF_ELEMENTS / SHARED_BYTES_PER_ELEMENT {
        visited.add_element();
    }
    let most = MAX_STRUCT_TREE_BYTES + MAX_BYTES_OF_ELEMENTS;
    assert!(visited.allowance.take(most));
    assert!(!visited.allowance.take(1));
}

/// A large object that many elements name is measured while there is an
/// allowance to take it from, not once for each of them.
#[test]
fn test_what_elements_share_is_not_measured_once_the_allowance_is_spent() {
    const SHARING_ELEMENTS: usize = 3_000;
    const VALUES: usize = 100_000;
    let doc = tree_of(&[
        format!(
            "<< /S /Document /K [{}] >>",
            "<< /S /P /ActualText 8 0 R >> ".repeat(SHARING_ELEMENTS)
        ),
        format!("[{}]", "0 ".repeat(VALUES)),
    ]);
    crate::work::reset();
    let tree = parse_structure_tree(&doc).unwrap().unwrap();
    let document = &tree.root_elements[0];
    assert_eq!(elements_in(&document.children), SHARING_ELEMENTS);
    let allowance = MAX_STRUCT_TREE_BYTES + (SHARING_ELEMENTS + 1) * SHARED_BYTES_PER_ELEMENT;
    let most = allowance / std::mem::size_of::<Object>() + 2 * VALUES;
    let measured = crate::work::count(crate::work::Work::ValuesMeasured);
    assert!(measured <= most, "{measured} of {most}");
}
