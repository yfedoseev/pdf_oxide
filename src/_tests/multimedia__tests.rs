use super::*;

fn dict(entries: &[(&str, Object)]) -> Object {
    Object::Dictionary(
        entries
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect(),
    )
}

fn name_obj(n: &str) -> Object {
    Object::Name(n.to_string())
}

/// A resolver over numbered objects.
fn table(objects: Vec<(u32, Object)>) -> impl Fn(&Object) -> Option<Object> {
    let map: HashMap<u32, Object> = objects.into_iter().collect();
    move |o| match o {
        Object::Reference(r) => map.get(&r.id).cloned(),
        other => Some(other.clone()),
    }
}

#[test]
fn test_sound_params_take_the_table_defaults() {
    let resolve = table(vec![]);
    let d = dict(&[("R", Object::Integer(44100))]);
    let p = sound_params(d.as_dict().unwrap(), &resolve);
    assert_eq!(
        (p.rate, p.channels, p.bits, p.encoding.as_str(), p.compression),
        (Some(44100.0), 1, 8, "Raw", None)
    );
}

#[test]
fn test_a_movie_activation_false_is_none_and_true_is_the_defaults() {
    let resolve = table(vec![]);
    assert_eq!(movie_activation(Some(Object::Boolean(false)), &resolve), None);
    let a = movie_activation(Some(Object::Boolean(true)), &resolve).unwrap();
    assert_eq!(
        (a.rate, a.volume, a.mode.as_str(), a.floating_window_position),
        (1.0, 1.0, "Once", (0.5, 0.5))
    );
}

/// A selector listing itself through a reference is read once; the
/// self-reference is cut and the reason kept.
#[test]
fn test_a_rendition_tree_cuts_a_reference_back_to_its_own_path() {
    let me = Object::Reference(ObjectRef::new(5, 0));
    let resolve = table(vec![(
        5,
        dict(&[
            ("S", name_obj("SR")),
            ("R", Object::Array(vec![me.clone()])),
        ]),
    )]);
    let mut tree = TreeReader::new(&resolve);
    let Some(Rendition::Selector { renditions, .. }) = tree.rendition(&me) else {
        panic!("not a selector");
    };
    assert!(renditions.is_empty());
    assert!(tree.cut.as_deref().unwrap_or("").contains("refers back"), "{:?}", tree.cut);
}

/// The same rendition listed twice under one selector is not a cycle: both
/// are read.
#[test]
fn test_a_rendition_listed_twice_beside_itself_is_read_twice() {
    let media = Object::Reference(ObjectRef::new(6, 0));
    let resolve =
        table(vec![(6, dict(&[("S", name_obj("MR")), ("N", Object::String(b"M".to_vec()))]))]);
    let sel = dict(&[
        ("S", name_obj("SR")),
        ("R", Object::Array(vec![media.clone(), media])),
    ]);
    let mut tree = TreeReader::new(&resolve);
    let Some(Rendition::Selector { renditions, .. }) = tree.rendition(&sel) else {
        panic!("not a selector");
    };
    assert_eq!(renditions.len(), 2);
    assert!(tree.cut.is_none());
}

/// Inline selectors nested past the bound are cut there: depth counts
/// every node, not only those reached through a reference.
#[test]
fn test_inline_nesting_is_bounded_like_nesting_by_reference() {
    let mut node = dict(&[("S", name_obj("MR"))]);
    for _ in 0..(MAX_RENDITION_DEPTH + 8) {
        node = dict(&[("S", name_obj("SR")), ("R", Object::Array(vec![node]))]);
    }
    let resolve = table(vec![]);
    let mut tree = TreeReader::new(&resolve);
    let mut depth = 0;
    let mut at = tree.rendition(&node);
    while let Some(Rendition::Selector { renditions, .. }) = at {
        depth += 1;
        at = renditions.into_iter().next();
    }
    assert_eq!(depth, MAX_RENDITION_DEPTH);
    assert!(tree.cut.as_deref().unwrap_or("").contains("deeper"), "{:?}", tree.cut);
}

/// More nodes than the bound end the read, however shallow the tree.
#[test]
fn test_a_rendition_tree_is_bounded_in_nodes() {
    let media = dict(&[("S", name_obj("MR"))]);
    let sel = dict(&[
        ("S", name_obj("SR")),
        ("R", Object::Array(vec![media; MAX_RENDITION_NODES + 10])),
    ]);
    let resolve = table(vec![]);
    let mut tree = TreeReader::new(&resolve);
    let Some(Rendition::Selector { renditions, .. }) = tree.rendition(&sel) else {
        panic!("not a selector");
    };
    assert_eq!(renditions.len(), MAX_RENDITION_NODES - 1, "the selector is one of the nodes");
    assert!(tree.cut.as_deref().unwrap_or("").contains("more than"), "{:?}", tree.cut);
}
