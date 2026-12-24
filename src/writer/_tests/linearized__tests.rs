use super::*;

#[test]
fn test_bits_for_counts_the_bits_a_value_needs() {
    assert_eq!(bits_for(0), 0);
    assert_eq!(bits_for(1), 1);
    assert_eq!(bits_for(2), 2);
    assert_eq!(bits_for(255), 8);
    assert_eq!(bits_for(256), 9);
}

#[test]
fn test_each_hint_column_starts_on_a_byte_boundary() {
    let mut w = BitWriter::default();
    w.column([1, 0, 1], 1);
    w.column([3], 2);
    assert_eq!(w.bytes, vec![0b1010_0000, 0b1100_0000]);
}

#[test]
fn test_a_reference_to_a_missing_object_or_generation_becomes_null() {
    let map = HashMap::from([(5, (0, 1)), (7, (2, 3))]);
    let object = Object::Array(vec![
        Object::Reference(ObjectRef::new(5, 0)),
        Object::Reference(ObjectRef::new(6, 0)),
        Object::Reference(ObjectRef::new(7, 2)),
        Object::Reference(ObjectRef::new(7, 0)),
    ]);
    assert_eq!(
        renumber(&object, &map),
        Object::Array(vec![
            Object::Reference(ObjectRef::new(1, 0)),
            Object::Null,
            Object::Reference(ObjectRef::new(3, 0)),
            Object::Null,
        ])
    );
}

#[test]
fn test_a_page_inherits_its_media_box_from_the_tree() {
    let node = Object::Dictionary(HashMap::from([
        ("Type".to_string(), Object::Name("Pages".into())),
        (
            "MediaBox".to_string(),
            Object::Array(vec![Object::Integer(0), Object::Integer(0)]),
        ),
    ]));
    let page = Object::Dictionary(HashMap::from([
        ("Type".to_string(), Object::Name("Page".into())),
        ("Parent".to_string(), Object::Reference(ObjectRef::new(1, 0))),
    ]));
    let mut objects = BTreeMap::from([(1, node), (2, page)]);
    push_down_inherited(&mut objects, &[2]);
    assert!(dict_of(&objects[&2]).unwrap().contains_key("MediaBox"));
}

#[test]
fn test_a_page_closure_stops_at_other_pages_and_starts_with_contents() {
    let page = |contents: u32, other: u32| {
        Object::Dictionary(HashMap::from([
            ("Contents".to_string(), Object::Reference(ObjectRef::new(contents, 0))),
            ("Annots".to_string(), Object::Reference(ObjectRef::new(other, 0))),
        ]))
    };
    let objects = BTreeMap::from([
        (1, page(3, 4)),
        (2, page(3, 4)),
        (3, Object::Integer(0)),
        (4, Object::Array(vec![Object::Reference(ObjectRef::new(2, 0))])),
    ]);
    let order = closure(&objects, 1, &HashSet::from([2]), true);
    assert_eq!(order, vec![1, 3, 4]);
}

/// The catalog lies outside the page tree (Table 28). Where it is a node or a
/// page of its own tree, the parts of the file cannot be told apart.
#[test]
fn test_a_catalog_in_its_own_page_tree_is_refused() {
    let refer = |id| Object::Reference(ObjectRef::new(id, 0));
    let dict = |kind: &str, entries: Vec<(&str, Object)>| {
        let mut dict = HashMap::from([("Type".to_string(), Object::Name(kind.into()))]);
        dict.extend(entries.into_iter().map(|(k, v)| (k.to_string(), v)));
        (0, Object::Dictionary(dict))
    };
    let kids = |ids: &[u32]| ("Kids", Object::Array(ids.iter().map(|&id| refer(id)).collect()));
    let page = || dict("Page", vec![]);
    let written = |objects: Vec<(u32, (u16, Object))>| {
        let document = WholeDocument {
            version: (1, 7),
            objects: BTreeMap::from_iter(objects),
            root: ObjectRef::new(1, 0),
            info: None,
            id: None,
        };
        write_linearized(&document, None, false)
    };
    let catalog = |pages| dict("Catalog", vec![("Pages", refer(pages))]);
    let sound = written(vec![
        (1, catalog(2)),
        (2, dict("Pages", vec![kids(&[3])])),
        (3, page()),
    ]);
    assert!(sound.is_ok(), "{sound:?}");

    let as_the_root = dict("Catalog", vec![("Pages", refer(1)), kids(&[3])]);
    let as_a_page = dict("Pages", vec![kids(&[3, 1])]);
    for objects in [
        vec![(1, as_the_root), (3, page())],
        vec![(1, catalog(2)), (2, as_a_page), (3, page())],
    ] {
        let refused = written(objects).unwrap_err();
        assert_eq!(
            refused.to_string(),
            "Invalid PDF: the catalog is part of its own page tree (Table 28): the parts of a \
             linearized file cannot be told apart"
        );
    }
}

/// What a page draws is reached from its contents and resources: not its
/// annotations, nor what stands beyond another page. A resource that leads
/// back to the page itself, as a link in it does, goes on through it.
#[test]
fn test_what_a_page_draws_is_told_from_the_rest_of_it() {
    let refer = |id| Object::Reference(ObjectRef::new(id, 0));
    let page = |entries: &[(&str, u32)]| {
        let entries = entries.iter().map(|&(k, id)| (k.to_string(), refer(id)));
        Object::Dictionary(entries.collect())
    };
    let objects = BTreeMap::from([
        (1, page(&[("Contents", 3), ("Resources", 4), ("Annots", 7)])),
        (2, page(&[("Contents", 8)])),
        (3, Object::Integer(0)),
        (4, Object::Array(vec![refer(5), refer(2), refer(9), refer(4)])),
        (5, refer(6)),
        (6, Object::Integer(0)),
        (7, Object::Integer(0)),
        (8, Object::Integer(0)),
    ]);
    let stop = HashSet::from([1, 2]);
    assert_eq!(content_closure(&objects, 1, &stop), HashSet::from([3, 4, 5, 6]));
    assert_eq!(content_closure(&objects, 2, &stop), HashSet::from([8]));
}

/// A node is told by its `/Type`, and by its `/Kids` where it has none.
#[test]
fn test_the_pages_of_a_tree_are_its_leaves_in_order() {
    let node = |kind: Option<&str>, kids: Option<&[u32]>| {
        let mut dict = HashMap::new();
        if let Some(kind) = kind {
            dict.insert("Type".to_string(), Object::Name(kind.into()));
        }
        if let Some(kids) = kids {
            let refer = |&id: &u32| Object::Reference(ObjectRef::new(id, 0));
            dict.insert("Kids".to_string(), Object::Array(kids.iter().map(refer).collect()));
        }
        Object::Dictionary(dict)
    };
    let objects = BTreeMap::from([
        (1, node(Some("Pages"), Some(&[5, 2, 7, 8, 1]))),
        (2, node(None, Some(&[4, 3]))),
        (3, node(Some("Page"), None)),
        (4, node(None, None)),
        (5, node(Some("Page"), Some(&[6]))),
        (6, node(Some("Page"), None)),
        (7, node(Some("Pages"), None)),
    ]);
    assert_eq!(page_tree(&objects, 1), [5, 4, 3]);
}
