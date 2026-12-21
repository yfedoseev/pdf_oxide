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
