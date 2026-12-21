use super::*;

/// Objects 10 upward of an in-memory name tree, and a `resolve` over them.
fn store(objects: Vec<Object>) -> impl Fn(crate::object::ObjectRef) -> Option<Object> {
    move |r: crate::object::ObjectRef| objects.get((r.id as usize).checked_sub(10)?).cloned()
}

fn dict(entries: Vec<(&str, Object)>) -> Object {
    Object::Dictionary(
        entries
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    )
}

fn leaf(pairs: &[(&str, i64)], limits: Option<(&str, &str)>) -> Object {
    let mut names = Vec::new();
    for (k, page) in pairs {
        names.push(Object::String(k.as_bytes().to_vec()));
        names.push(Object::Array(vec![Object::Integer(*page), Object::Name("Fit".into())]));
    }
    let mut entries = vec![("Names", Object::Array(names))];
    if let Some((lo, hi)) = limits {
        entries.push((
            "Limits",
            Object::Array(vec![
                Object::String(lo.as_bytes().to_vec()),
                Object::String(hi.as_bytes().to_vec()),
            ]),
        ));
    }
    dict(entries)
}

fn kids(refs: &[u32]) -> Object {
    dict(vec![(
        "Kids",
        Object::Array(
            refs.iter()
                .map(|&id| Object::Reference(crate::object::ObjectRef::new(id, 0)))
                .collect(),
        ),
    )])
}

/// The index answers every name as the guided walk does where it is
/// built, and is not built where the walk could answer otherwise: a key
/// outside its node's `/Limits` (the walk never finds it) or a kid
/// reached twice (the walk searches it once, on its first path).
#[test]
fn test_the_name_index_answers_as_the_walk_or_is_not_built() {
    let probe = ["a", "b", "c", "d", "e", "z", "missing"];
    let cases: Vec<(&str, Object, Vec<Object>, bool)> = vec![
        (
            "two leaves under limits, a key in both",
            kids(&[10, 11]),
            vec![
                leaf(&[("a", 1), ("b", 2)], Some(("a", "b"))),
                leaf(&[("b", 9), ("c", 3)], Some(("b", "c"))),
            ],
            true,
        ),
        (
            "a key outside its leaf's limits",
            kids(&[10, 11]),
            vec![
                leaf(&[("a", 1), ("z", 2)], Some(("a", "b"))),
                leaf(&[("c", 3)], Some(("c", "d"))),
            ],
            false,
        ),
        (
            "a kid reached twice",
            kids(&[10, 11, 10]),
            vec![leaf(&[("a", 1)], None), leaf(&[("d", 4)], None)],
            false,
        ),
        (
            "malformed limits and a leaf with kids",
            kids(&[10, 12]),
            vec![
                dict(vec![
                    (
                        "Names",
                        Object::Array(vec![
                            Object::String(b"e".to_vec()),
                            Object::Array(vec![Object::Integer(5)]),
                        ]),
                    ),
                    ("Limits", Object::Array(vec![Object::Integer(1)])),
                ]),
                leaf(&[("e", 7)], None),
                kids(&[11]),
            ],
            true,
        ),
    ];
    let invalid = |key: &str| {
        dict(vec![(
            "Names",
            Object::Array(vec![Object::String(key.as_bytes().to_vec()), Object::Integer(99)]),
        )])
    };
    let mut cases = cases;
    cases.push((
        "a key whose first value is no destination, a destination in the next leaf",
        kids(&[10, 11]),
        vec![invalid("a"), leaf(&[("a", 4), ("b", 2)], None)],
        true,
    ));
    cases.push((
        "a node with names and kids whose first value of a key is no destination",
        kids(&[10]),
        vec![
            dict(vec![
                ("Names", Object::Array(vec![Object::String(b"c".to_vec()), Object::Integer(1)])),
                (
                    "Kids",
                    Object::Array(vec![Object::Reference(crate::object::ObjectRef::new(11, 0))]),
                ),
            ]),
            leaf(&[("c", 3)], None),
        ],
        false,
    ));
    cases.push((
        "a node with names and kids",
        kids(&[10]),
        vec![
            dict(vec![
                (
                    "Names",
                    Object::Array(vec![
                        Object::String(b"d".to_vec()),
                        Object::Array(vec![Object::Integer(5), Object::Name("Fit".into())]),
                    ]),
                ),
                (
                    "Kids",
                    Object::Array(vec![Object::Reference(crate::object::ObjectRef::new(11, 0))]),
                ),
            ]),
            leaf(&[("d", 6), ("e", 7)], None),
        ],
        true,
    ));
    for (what, root, objects, consistent) in cases {
        let resolve = store(objects);
        let flat = flatten_name_tree(&root, &resolve);
        assert_eq!(flat.is_some(), consistent, "{what}");
        let Some(flat) = flat else { continue };
        for name in probe {
            let walked = walk_name_tree(
                &root,
                name.as_bytes(),
                &resolve,
                0,
                &mut std::collections::HashSet::new(),
            );
            let indexed = flat
                .get(name.as_bytes())
                .and_then(|v| normalize_dest_value(v, &resolve));
            assert_eq!(indexed, walked, "{what}: {name}");
        }
    }
}

/// A document's name tree is read once however many names are looked up.
#[test]
fn test_a_document_s_name_tree_is_read_once_for_every_lookup() {
    let doc = named_dest_doc();
    for _ in 0..50 {
        assert_eq!(doc.resolve_named_destination("A3").unwrap(), Some(1));
        assert_eq!(doc.resolve_named_destination("missing").unwrap(), None);
    }
    assert_eq!(
        doc.name_tree_flattens
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );
}

/// A document whose named destinations are keyed `A3` as written in
/// UTF-16BE with a byte order mark, and `é1` in PDFDocEncoding; both go
/// to page 2, the second with an /XYZ view.
fn named_dest_doc() -> crate::document::PdfDocument {
    let utf16 = "FEFF00410033";
    let objects = [
        format!(
            "<< /Type /Catalog /Pages 2 0 R /Names << /Dests << /Names \
                 [<{utf16}> [4 0 R /Fit] <E931> [4 0 R /XYZ 10 null 2]] >> >> >>"
        ),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_string(),
    ];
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
    crate::document::PdfDocument::from_bytes(pdf).unwrap()
}

/// §7.9.6: keys compare as bytes; a name given as text is tried as it
/// reads and in the encodings a text string is written in (§7.9.2.2).
#[test]
fn test_named_destination_found_by_its_text() {
    let doc = named_dest_doc();
    assert_eq!(doc.resolve_named_destination("A3").unwrap(), Some(1), "UTF-16BE key");
    assert_eq!(doc.resolve_named_destination("é1").unwrap(), Some(1), "PDFDocEncoding key");
    assert_eq!(doc.resolve_named_destination("B3").unwrap(), None);
}

/// An outline whose two entries go to page 1: one to a position, one to
/// a rectangle around an object.
fn outline_doc() -> crate::document::PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Outlines 4 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>",
        "<< /Type /Outlines /First 5 0 R /Last 6 0 R /Count 2 >>",
        "<< /Title (Scope) /Parent 4 0 R /Next 6 0 R /Dest [3 0 R /XYZ 0 90 0] >>",
        "<< /Title (R5) /Parent 4 0 R /Prev 5 0 R /Dest [3 0 R /FitR 10 10 20 20] >>",
    ];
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
    crate::document::PdfDocument::from_bytes(pdf).unwrap()
}

#[test]
fn test_an_entry_framing_a_rectangle_is_kept_for_no_heading() {
    let doc = outline_doc();
    let kept = doc
        .outline_headings_for_page(0)
        .expect("the page has an entry");
    let titles: Vec<&str> = kept.iter().map(|(t, _, _)| t.as_str()).collect();
    assert_eq!(titles, ["scope"]);
    assert_eq!(kept[0].2, 90.0);
}

/// Table 151: the view of an explicit destination reached by name.
#[test]
fn test_destination_view_follows_names() {
    let doc = named_dest_doc();
    let view = doc
        .destination_view(&Object::String(vec![0xE9, b'1']), 0)
        .expect("a view");
    assert_eq!(view.fit_type, "XYZ");
    assert_eq!(view.params, vec![Some(10.0), None, Some(2.0)]);
}

/// A document of `pages` pages whose outline has one bookmark per page,
/// each going to its page by an explicit destination.
fn one_bookmark_per_page_doc(pages: usize) -> crate::document::PdfDocument {
    let first_page = 4;
    let first_item = first_page + pages;
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R /Outlines 3 0 R >>".to_string(),
        format!(
            "<< /Type /Pages /Kids [{}] /Count {pages} >>",
            (0..pages)
                .map(|i| format!("{} 0 R", first_page + i))
                .collect::<Vec<_>>()
                .join(" ")
        ),
        format!(
            "<< /Type /Outlines /First {first_item} 0 R /Last {} 0 R /Count {pages} >>",
            first_item + pages - 1
        ),
    ];
    for _ in 0..pages {
        objects.push("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_string());
    }
    for i in 0..pages {
        let next = if i + 1 < pages {
            format!(" /Next {} 0 R", first_item + i + 1)
        } else {
            String::new()
        };
        objects.push(format!(
            "<< /Title (Section {i}) /Parent 3 0 R{next} /Dest [{} 0 R /Fit] >>",
            first_page + i
        ));
    }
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
    crate::document::PdfDocument::from_bytes(pdf).unwrap()
}

/// Reading the outline walks the page tree once, not once per bookmark,
/// and every bookmark still goes to its own page.
#[test]
fn test_reading_an_outline_walks_the_page_tree_once() {
    let pages = 120;
    let doc = one_bookmark_per_page_doc(pages);
    let outline = doc.get_outline().unwrap().expect("an outline");
    assert_eq!(outline.len(), pages);
    for (i, item) in outline.iter().enumerate() {
        assert!(
            matches!(item.dest, Some(Destination::PageIndex(p)) if p == i),
            "bookmark {i} goes to page {i}: {:?}",
            item.dest
        );
    }
    let walks = doc
        .all_page_ref_walks
        .load(std::sync::atomic::Ordering::Relaxed);
    assert!(walks <= 1, "page tree walks for {pages} bookmarks: {walks}");
}
use std::collections::HashMap;

fn s(b: &str) -> Object {
    Object::String(b.as_bytes().to_vec())
}
fn arr_dest(page_obj: u32) -> Object {
    Object::Array(vec![
        Object::Reference(crate::object::ObjectRef::new(page_obj, 0)),
        Object::Name("Fit".to_string()),
    ])
}
fn no_resolve() -> impl Fn(crate::object::ObjectRef) -> Option<Object> {
    |_r| None
}

#[test]
fn test_outline_item_creation() {
    let item = OutlineItem::new("Chapter 1".to_string(), Some(Destination::PageIndex(0)), vec![]);

    assert_eq!(item.title, "Chapter 1");
    assert!(matches!(item.dest, Some(Destination::PageIndex(0))));
    assert!(item.children.is_empty());
}

#[test]
fn test_outline_hierarchy() {
    let child =
        OutlineItem::new("Section 1.1".to_string(), Some(Destination::PageIndex(1)), vec![]);

    let parent =
        OutlineItem::new("Chapter 1".to_string(), Some(Destination::PageIndex(0)), vec![child]);

    assert_eq!(parent.children.len(), 1);
    assert_eq!(parent.children[0].title, "Section 1.1");
}

// ---- pure named-destination resolver -------------------

/// Catalog `/Dests` dict, value is the destination array directly.
#[test]
fn dests_dict_direct_array() {
    let mut dests = HashMap::new();
    dests.insert("chap1".to_string(), arr_dest(7));
    let mut cat = HashMap::new();
    cat.insert("Dests".to_string(), Object::Dictionary(dests));
    let r = no_resolve();
    let got = lookup_named_dest(&cat, b"chap1", &r, 0).expect("found");
    assert_eq!(got.as_array().unwrap()[0].as_reference().unwrap().id, 7);
    assert!(lookup_named_dest(&cat, b"missing", &r, 0).is_none());
}

/// Step A compares the `/Dests` dictionary's keys as **bytes**, like the
/// name tree in step B.
///
/// An earlier report's second, milder instance. This path is keyed by name objects
/// rather than text strings, so it is far less likely to carry a key a
/// lossy decode would damage — but the decode is wrong either way, and it
/// is one line away from the tree walk that gets it right.
///
/// **Making this discriminate takes some care.** A `/Dests` key is a
/// `String`, so it is always valid UTF-8, and for any such key a lossy
/// comparison and a byte comparison agree — an assertion built from an
/// ordinary key passes however the comparison is written, which is no test
/// at all. The two disagree only where lossy decoding is *lossy*: the key
/// below is `caf` followed by U+FFFD (`63 61 66 EF BF BD`, which a producer
/// writes as `/caf#EF#BF#BD`), and the target is `caf` followed by the lone
/// byte `E9` (`/Dest (caf\351)`). Those are two different names. Decoding
/// the target first turns `E9` into U+FFFD and makes them equal, so the
/// lossy spelling resolves a destination the file never named.
#[test]
fn dests_dict_keys_are_compared_by_bytes() {
    let mut dests = HashMap::new();
    // Key bytes: 63 61 66 EF BF BD.
    let key = "caf\u{FFFD}".to_string();
    dests.insert(key.clone(), arr_dest(11));
    let mut cat = HashMap::new();
    cat.insert("Dests".to_string(), Object::Dictionary(dests));
    let r = no_resolve();

    // The premise: the key's own bytes find it, so a miss below means the
    // comparison rejected that target and not that the entry is missing.
    let got = lookup_named_dest(&cat, key.as_bytes(), &r, 0).expect("the exact bytes match");
    assert_eq!(got.as_array().unwrap()[0].as_reference().unwrap().id, 11);

    // A different name that only *decodes* to the same text. Byte-compared
    // it misses, which is correct; lossy-compared it hits.
    assert!(
        lookup_named_dest(&cat, &[b'c', b'a', b'f', 0xE9], &r, 0).is_none(),
        "`caf` + byte E9 is not the name `caf` + U+FFFD. Decoding the target \
             before comparing conflates them and resolves a destination the file \
             never named."
    );
}

/// `/Dests` value is a `<< /D [...] >>` wrapper (must unwrap /D).
#[test]
fn dests_dict_d_wrapper() {
    let mut inner = HashMap::new();
    inner.insert("D".to_string(), arr_dest(9));
    let mut dests = HashMap::new();
    dests.insert("c".to_string(), Object::Dictionary(inner));
    let mut cat = HashMap::new();
    cat.insert("Dests".to_string(), Object::Dictionary(dests));
    let got = lookup_named_dest(&cat, b"c", &no_resolve(), 0).expect("found");
    assert_eq!(got.as_array().unwrap()[0].as_reference().unwrap().id, 9);
}

/// `/Names` → `/Dests` flat-`/Names`-array leaf.
#[test]
fn names_tree_flat_leaf() {
    let dests_root = Object::Dictionary(HashMap::from([(
        "Names".to_string(),
        Object::Array(vec![
            s("a"),
            arr_dest(1),
            s("b"),
            arr_dest(4),
            s("c"),
            arr_dest(6),
        ]),
    )]));
    let names = Object::Dictionary(HashMap::from([("Dests".to_string(), dests_root)]));
    let cat = HashMap::from([("Names".to_string(), names)]);
    let r = no_resolve();
    assert_eq!(
        lookup_named_dest(&cat, b"b", &r, 0)
            .unwrap()
            .as_array()
            .unwrap()[0]
            .as_reference()
            .unwrap()
            .id,
        4
    );
    assert!(lookup_named_dest(&cat, b"z", &r, 0).is_none());
}

/// `/Kids` intermediate node with `/Limits`-guided descent, the
/// child nodes reached through indirect references (exercises the
/// injected `resolve`).
#[test]
fn names_tree_kids_with_limits_and_indirection() {
    use crate::object::ObjectRef;
    // obj 100 = left leaf [a,b], obj 101 = right leaf [m,z]
    let leaf_l = Object::Dictionary(HashMap::from([
        ("Limits".to_string(), Object::Array(vec![s("a"), s("b")])),
        (
            "Names".to_string(),
            Object::Array(vec![s("a"), arr_dest(1), s("b"), arr_dest(2)]),
        ),
    ]));
    let leaf_r = Object::Dictionary(HashMap::from([
        ("Limits".to_string(), Object::Array(vec![s("m"), s("z")])),
        (
            "Names".to_string(),
            Object::Array(vec![s("m"), arr_dest(3), s("z"), arr_dest(4)]),
        ),
    ]));
    let resolve = move |rf: ObjectRef| match rf.id {
        100 => Some(leaf_l.clone()),
        101 => Some(leaf_r.clone()),
        _ => None,
    };
    let root = Object::Dictionary(HashMap::from([(
        "Kids".to_string(),
        Object::Array(vec![
            Object::Reference(ObjectRef::new(100, 0)),
            Object::Reference(ObjectRef::new(101, 0)),
        ]),
    )]));
    let names = Object::Dictionary(HashMap::from([("Dests".to_string(), root)]));
    let cat = HashMap::from([("Names".to_string(), names)]);
    assert_eq!(
        lookup_named_dest(&cat, b"z", &resolve, 0)
            .unwrap()
            .as_array()
            .unwrap()[0]
            .as_reference()
            .unwrap()
            .id,
        4
    );
    assert_eq!(
        lookup_named_dest(&cat, b"a", &resolve, 0)
            .unwrap()
            .as_array()
            .unwrap()[0]
            .as_reference()
            .unwrap()
            .id,
        1
    );
    // Out of every child's Limits → not found, no panic.
    assert!(lookup_named_dest(&cat, b"c", &resolve, 0).is_none());
}

/// Cyclic `/Kids` must terminate via the depth guard (no panic /
/// stack overflow) — adversarial-input safety (foundation §6.3).
#[test]
fn names_tree_cyclic_kids_is_bounded() {
    use crate::object::ObjectRef;
    // obj 200's Kids points back at obj 200 forever.
    let resolve = |rf: ObjectRef| {
        if rf.id == 200 {
            Some(Object::Dictionary(HashMap::from([(
                "Kids".to_string(),
                Object::Array(vec![Object::Reference(ObjectRef::new(200, 0))]),
            )])))
        } else {
            None
        }
    };
    let names = Object::Dictionary(HashMap::from([(
        "Dests".to_string(),
        Object::Reference(ObjectRef::new(200, 0)),
    )]));
    let cat = HashMap::from([("Names".to_string(), names)]);
    // Must return None (bounded), not hang or overflow.
    assert!(lookup_named_dest(&cat, b"x", &resolve, 0).is_none());
}

/// No /Dests and no /Names → cleanly None.
#[test]
fn no_dests_no_names_is_none() {
    let cat = HashMap::from([("Type".to_string(), Object::Name("Catalog".to_string()))]);
    assert!(lookup_named_dest(&cat, b"anything", &no_resolve(), 0).is_none());
}
fn item_dict(entries: &[(&str, Object)]) -> std::collections::HashMap<String, Object> {
    entries
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect()
}

fn action(kind: &str) -> Object {
    Object::Dictionary(item_dict(&[
        ("S", Object::Name(kind.to_string())),
        ("D", Object::String(b"intro".to_vec())),
    ]))
}

#[test]
fn test_outline_local_destination_is_only_a_dest_or_a_goto_action() {
    let doc = named_dest_doc();
    for kind in ["GoToR", "GoToE", "Thread", "URI", "Launch"] {
        let dict = item_dict(&[("A", action(kind))]);
        assert!(doc.outline_local_destination(&dict).unwrap().is_none(), "{kind}");
    }
    let goto = item_dict(&[("A", action("GoTo"))]);
    assert!(doc.outline_local_destination(&goto).unwrap().is_some());
    let dest = item_dict(&[("Dest", Object::String(b"intro".to_vec()))]);
    assert!(doc.outline_local_destination(&dest).unwrap().is_some());
}

#[test]
fn test_outline_action_is_remote_for_file_actions_and_threads_of_a_file_only() {
    let doc = named_dest_doc();
    for (kind, remote) in [
        ("GoToR", true),
        ("GoToE", true),
        ("GoTo", false),
        ("URI", false),
    ] {
        let dict = item_dict(&[("A", action(kind))]);
        assert_eq!(doc.outline_action_is_remote(&dict), remote, "{kind}");
    }
    let mut thread = action("Thread");
    let in_this_file = item_dict(&[("A", thread.clone())]);
    assert!(!doc.outline_action_is_remote(&in_this_file));
    if let Object::Dictionary(d) = &mut thread {
        d.insert("F".to_string(), Object::String(b"other.pdf".to_vec()));
    }
    let in_a_file = item_dict(&[("A", thread.clone())]);
    assert!(doc.outline_action_is_remote(&in_a_file));
    let with_dest = item_dict(&[("A", thread), ("Dest", Object::String(b"intro".to_vec()))]);
    assert!(!doc.outline_action_is_remote(&with_dest));
}
