use super::*;

/// Gives numbers from 100 on, and `source` where the content is not known.
fn maker(
    next: &mut u32,
    source: Dictionary,
) -> impl FnMut(Option<Dictionary>) -> (u32, Dictionary) + '_ {
    move |known| {
        *next += 1;
        (*next + 99, known.unwrap_or_else(|| source.clone()))
    }
}

fn names(count: usize) -> Dictionary {
    let entry = |i| (format!("N{i}"), Object::Reference(ObjectRef::new(1, 0)));
    (0..count).map(entry).collect()
}

fn reference(id: u32) -> Object {
    Object::Reference(ObjectRef::new(id, 0))
}

/// A page's own copy is its own, and refers to the one object of what is large in it.
#[test]
fn test_copies_of_single_pages_have_their_large_parts_in_common() {
    let mut extended = ExtendedResources::default();
    let source = Dictionary::from([
        ("Font".to_string(), Object::Dictionary(names(100))),
        ("XObject".to_string(), Object::Dictionary(names(1))),
    ]);
    let (shared, mut next) = (ObjectRef::new(7, 0), 0);
    let mut copies = Vec::new();
    for _ in 0..2 {
        extended.next_page(true);
        let mut make = maker(&mut next, source.clone());
        let copy = extended.copy_of(shared, &NamedObjects::new(), &mut make);
        // What is added to the page later goes into the same.
        let named = vec![("F".to_string(), 5)];
        assert_eq!(extended.copy_of(ObjectRef::new(copy, 0), &named, &mut make), copy);
        copies.push(copy);
    }
    assert_eq!(copies, [100, 102]);
    let written: BTreeMap<u32, Object> = extended.into_objects().collect();
    let copy = Object::Dictionary(Dictionary::from([
        ("Font".to_string(), reference(101)),
        ("XObject".to_string(), Object::Dictionary(names(1))),
    ]));
    let expected = [
        (100, copy.clone()),
        (101, Object::Dictionary(names(100))),
        (102, copy),
    ];
    assert_eq!(written, BTreeMap::from(expected));
}

/// Without room for more copies the pages share one again.
#[test]
fn test_pages_share_a_copy_when_there_is_no_room_for_their_own() {
    let mut extended = ExtendedResources {
        room: 3 * names(50).iter().map(size_of_entry).sum::<usize>() / 2,
        ..ExtendedResources::default()
    };
    let (shared, mut next) = (ObjectRef::new(7, 0), 0);
    let mut make = maker(&mut next, names(50));
    let mut copies = Vec::new();
    for _ in 0..4 {
        extended.next_page(true);
        copies.push(extended.copy_of(shared, &NamedObjects::new(), &mut make));
    }
    assert_eq!(copies, [100, 101, 102, 102]);
    assert!(extended.is_full());
}

/// Resources written in two nodes are an object each, also where pages of both alternate.
#[test]
fn test_resources_of_a_node_are_one_object() {
    let mut extended = ExtendedResources::default();
    let mut next = 0;
    let mut of = |node: u32, count: usize| {
        let mut resources = Object::Dictionary(names(count));
        let known = extended.share_inherited(Some(ObjectRef::new(node, 0)), &mut resources, || {
            next += 1;
            next
        });
        (known, resources)
    };
    let read = [of(3, 1), of(4, 2), of(3, 1), of(4, 2), of(4, 5)];
    let expected = [
        (false, reference(1)),
        (false, reference(2)),
        (true, reference(1)),
        (true, reference(2)),
        (false, reference(3)),
    ];
    assert_eq!(read, expected);
}
