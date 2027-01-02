use super::*;

fn js() -> Object {
    let mut d = Dict::new();
    d.insert("S".into(), Object::Name("JavaScript".into()));
    Object::Dictionary(d)
}

fn types(action: &Object, load: Load<'_>) -> Vec<String> {
    ActionReader::new(load).types(action)
}

fn action(s: &str, next: Option<Object>) -> Object {
    let mut d = Dict::new();
    d.insert("S".into(), Object::Name(s.into()));
    if let Some(n) = next {
        d.insert("Next".into(), n);
    }
    Object::Dictionary(d)
}

#[test]
fn test_action_types_follow_next_dictionaries_and_arrays() {
    let none = |_| None;
    let chain = action("GoTo", Some(Object::Array(vec![action("URI", Some(js()))])));
    assert_eq!(types(&chain, &none), ["GoTo", "URI", "JavaScript"]);
}

#[test]
fn test_a_rendition_action_with_a_script_reaches_javascript() {
    let none = |_| None;
    let mut d = Dict::new();
    d.insert("S".into(), Object::Name("Rendition".into()));
    d.insert("JS".into(), Object::String(b"x".to_vec()));
    let types = types(&Object::Dictionary(d), &none);
    assert_eq!(types, ["Rendition", "JavaScript"]);
}

#[test]
fn test_an_action_that_is_a_stream_is_seen() {
    let stream = |dict: Dict| Object::Stream {
        dict,
        data: Vec::new().into(),
    };
    let mut d = Dict::new();
    d.insert("S".into(), Object::Name("Rendition".into()));
    d.insert("JS".into(), Object::String(b"x".to_vec()));
    let direct = stream(d.clone());
    let none = |_| None;
    assert_eq!(types(&direct, &none), ["Rendition", "JavaScript"]);
    let r = ObjectRef::new(4, 0);
    let load = move |q: ObjectRef| (q == r).then(|| Arc::new(stream(d.clone())));
    assert_eq!(types(&Object::Reference(r), &load), ["Rendition", "JavaScript"]);
}

#[test]
fn test_a_destination_array_is_not_an_action() {
    let none = |_| None;
    assert!(types(&Object::Array(vec![js()]), &none).is_empty());
}

/// An action whose `/Next` refers back to itself is visited once.
#[test]
fn test_a_next_cycle_ends() {
    let r = ObjectRef::new(7, 0);
    let load =
        move |q: ObjectRef| (q == r).then(|| Arc::new(action("GoTo", Some(Object::Reference(r)))));
    assert_eq!(types(&Object::Reference(r), &load), ["GoTo"]);
}

#[test]
fn test_removing_the_last_additional_action_drops_aa() {
    let none = |_| None;
    let mut aa = Dict::new();
    aa.insert("K".into(), js());
    let mut owner = Dict::new();
    owner.insert("AA".into(), Object::Dictionary(aa));
    owner.insert("A".into(), action("URI", None));
    let found = ActionReader::new(&none).javascript_triggers(&owner);
    assert_eq!(found, [Trigger::Additional("K".into())]);
    let removed = remove_triggers(&mut owner, &found);
    assert_eq!((removed.actions, removed.shared), (vec![js()], None));
    assert_eq!(owner, Dict::from([("A".to_string(), action("URI", None))]));
}

/// Owners that share an `/AA`, entries that share an action, and actions that lead to
/// the same chain have each object read once.
#[test]
fn test_what_actions_share_is_read_once() {
    const ENTRIES: u32 = 500;
    const CHAIN: u32 = 500;
    let (aa, first) = (ObjectRef::new(1, 0), 10_000);
    let reads = std::cell::RefCell::new(HashMap::<ObjectRef, usize>::new());
    let load = |r: ObjectRef| {
        *reads.borrow_mut().entry(r).or_default() += 1;
        let object = if r == aa {
            let entry = |n: u32| (format!("E{n:03}"), Object::Reference(ObjectRef::new(10 + n, 0)));
            Object::Dictionary((0..ENTRIES).map(entry).collect())
        } else if r.id < first {
            action("GoTo", Some(Object::Reference(ObjectRef::new(first, 0))))
        } else if r.id < first + CHAIN {
            action("URI", Some(Object::Reference(ObjectRef::new(r.id + 1, 0))))
        } else {
            js()
        };
        Some(Arc::new(object))
    };
    let owner = Dict::from([("AA".to_string(), Object::Reference(aa))]);
    let mut reader = ActionReader::new(&load);
    let every: Vec<Trigger> = (0..ENTRIES)
        .map(|n| Trigger::Additional(format!("E{n:03}")))
        .collect();
    assert_eq!(reader.javascript_triggers(&owner), every);
    assert_eq!(reader.javascript_triggers(&owner), []);
    // The list, its entries, and the chain behind them.
    assert_eq!(MAX_NODES - reader.left, (ENTRIES + CHAIN + 1) as usize + ENTRIES as usize - 1);
    drop(reader);
    let reads = reads.into_inner();
    assert_eq!(reads.len(), (1 + ENTRIES + CHAIN + 1) as usize);
    assert!(reads.values().all(|&times| times == 1), "{reads:?}");
}

/// Past the limit an action is not read, and is taken for a script. It is said once.
#[test]
fn test_an_action_past_the_limit_is_taken_for_a_script() {
    crate::extractors::warnings::drain_global_warnings();
    let load = |_: ObjectRef| None;
    let mut reader = ActionReader::new(&load);
    reader.left = 2;
    let owner = |n: u32| {
        let action = action("URI", None);
        Dict::from([(
            "AA".to_string(),
            Object::Dictionary(Dict::from([(format!("E{n}"), action)])),
        )])
    };
    assert_eq!(reader.javascript_triggers(&owner(1)), []);
    assert!(!reader.is_spent());
    assert_eq!(reader.javascript_triggers(&owner(2)), []);
    assert!(reader.is_spent());
    for n in [3, 4] {
        assert_eq!(reader.javascript_triggers(&owner(n)), [Trigger::Additional(format!("E{n}"))]);
    }
    let warnings = crate::extractors::warnings::drain_global_warnings();
    let messages: Vec<String> = warnings.into_iter().map(|w| w.message).collect();
    assert_eq!(
        messages,
        [
            "the document leads to more than 1000000 actions; the later ones are not read and are \
          taken for scripts"
        ]
    );
}
