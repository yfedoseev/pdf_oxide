use super::*;
use crate::object::ObjectRef;

fn r(id: u32) -> Object {
    Object::Reference(ObjectRef::new(id, 0))
}

fn base_catalog() -> HashMap<String, Object> {
    let mut c = HashMap::new();
    c.insert("Type".to_string(), Object::Name("Catalog".to_string()));
    c.insert("Pages".to_string(), r(2));
    c.insert("Metadata".to_string(), r(10));
    c.insert("OpenAction".to_string(), r(11));
    let mut aa = HashMap::new();
    aa.insert("WC".to_string(), r(12));
    c.insert("AA".to_string(), Object::Dictionary(aa));
    c
}

#[test]
fn scrubs_metadata_and_actions_and_records_roots() {
    let cat = base_catalog();
    let scrub = sanitize_catalog(&cat, &RedactionOptions::default(), |_| None);

    assert!(!scrub.catalog.contains_key("Metadata"));
    assert!(!scrub.catalog.contains_key("OpenAction"));
    assert!(!scrub.catalog.contains_key("AA"));
    // structural keys survive
    assert!(scrub.catalog.contains_key("Pages"));
    assert!(scrub.catalog.contains_key("Type"));
    // every removed reference is recorded as an orphan root
    assert!(scrub.removed_roots.contains(&10)); // /Metadata
    assert!(scrub.removed_roots.contains(&11)); // /OpenAction
    assert!(scrub.removed_roots.contains(&12)); // /AA/WC action
    assert_eq!(scrub.counts.metadata_streams, 1);
    // OpenAction + AA == 2 javascript carriers
    assert_eq!(scrub.counts.javascript, 2);
}

#[test]
fn scrubs_names_javascript_and_embedded_files_via_resolver() {
    let mut cat = base_catalog();
    cat.insert("Names".to_string(), r(20));

    let mut names = HashMap::new();
    names.insert("JavaScript".to_string(), r(21));
    names.insert("EmbeddedFiles".to_string(), r(22));
    names.insert("Dests".to_string(), r(23)); // unrelated — must survive
    let names_clone = names.clone();

    let scrub = sanitize_catalog(&cat, &RedactionOptions::default(), move |id| {
        if id == 20 {
            Some(Object::Dictionary(names_clone.clone()))
        } else {
            None
        }
    });

    // /Names re-emitted inline, JS+EF gone, Dests preserved
    let n = match scrub.catalog.get("Names") {
        Some(Object::Dictionary(d)) => d,
        other => panic!("Names should be an inline dict, got {other:?}"),
    };
    assert!(!n.contains_key("JavaScript"));
    assert!(!n.contains_key("EmbeddedFiles"));
    assert!(n.contains_key("Dests"));
    // the old indirect /Names container + the removed subtrees are roots
    assert!(scrub.removed_roots.contains(&20));
    assert!(scrub.removed_roots.contains(&21));
    assert!(scrub.removed_roots.contains(&22));
    assert!(!scrub.removed_roots.contains(&23));
    assert_eq!(scrub.counts.embedded_files, 1);
    // OpenAction + AA + Names/JavaScript == 3
    assert_eq!(scrub.counts.javascript, 3);
}

#[test]
fn empty_names_after_scrub_is_dropped() {
    let mut cat = base_catalog();
    let mut names = HashMap::new();
    names.insert("JavaScript".to_string(), r(21));
    names.insert("EmbeddedFiles".to_string(), r(22));
    cat.insert("Names".to_string(), Object::Dictionary(names));

    let scrub = sanitize_catalog(&cat, &RedactionOptions::default(), |_| None);
    assert!(!scrub.catalog.contains_key("Names"));
}

#[test]
fn toggles_are_respected() {
    let mut cat = base_catalog();
    let mut names = HashMap::new();
    names.insert("JavaScript".to_string(), r(21));
    names.insert("EmbeddedFiles".to_string(), r(22));
    cat.insert("Names".to_string(), Object::Dictionary(names));

    let opts = RedactionOptions {
        scrub_metadata: false,
        remove_javascript: false,
        remove_embedded_files: true,
        ..RedactionOptions::default()
    };
    let scrub = sanitize_catalog(&cat, &opts, |_| None);

    // metadata + JS kept; only embedded files removed
    assert!(scrub.catalog.contains_key("Metadata"));
    assert!(scrub.catalog.contains_key("OpenAction"));
    let n = match scrub.catalog.get("Names") {
        Some(Object::Dictionary(d)) => d,
        other => panic!("Names dict expected, got {other:?}"),
    };
    assert!(n.contains_key("JavaScript"));
    assert!(!n.contains_key("EmbeddedFiles"));
    assert_eq!(
        scrub.counts,
        SanitizeCounts {
            metadata_streams: 0,
            javascript: 0,
            embedded_files: 1,
        }
    );
    assert_eq!(scrub.counts.total(), 1);
}

#[test]
fn nothing_removed_when_all_toggles_off() {
    let cat = base_catalog();
    let opts = RedactionOptions {
        scrub_metadata: false,
        remove_javascript: false,
        remove_embedded_files: false,
        ..RedactionOptions::default()
    };
    let scrub = sanitize_catalog(&cat, &opts, |_| None);
    assert_eq!(scrub.catalog.len(), cat.len());
    assert!(scrub.removed_roots.is_empty());
    assert_eq!(scrub.counts.total(), 0);
}

fn rendition_js() -> Object {
    let mut a = HashMap::new();
    a.insert("S".to_string(), Object::Name("Rendition".to_string()));
    a.insert("JS".to_string(), Object::String(b"app.alert(1)".to_vec()));
    Object::Dictionary(a)
}

fn goto(next: Option<Object>) -> Object {
    let mut a = HashMap::new();
    a.insert("S".to_string(), Object::Name("GoTo".to_string()));
    if let Some(n) = next {
        a.insert("Next".to_string(), n);
    }
    Object::Dictionary(a)
}

fn page_with_annot_action(action: Object) -> HashMap<String, Object> {
    let mut annot = HashMap::new();
    annot.insert("Subtype".to_string(), Object::Name("Link".to_string()));
    annot.insert("A".to_string(), action);
    let mut page = HashMap::new();
    page.insert("Annots".to_string(), Object::Array(vec![Object::Dictionary(annot)]));
    page
}

fn first_annot(page: &HashMap<String, Object>) -> HashMap<String, Object> {
    match page.get("Annots") {
        Some(Object::Array(a)) => a[0].as_dict().cloned().expect("inline annotation"),
        other => panic!("Annots: {other:?}"),
    }
}

#[test]
fn test_a_rendition_action_with_a_script_is_dropped() {
    let page = page_with_annot_action(rendition_js());
    let scrub = sanitize_page(&page, &RedactionOptions::default(), |_| None);
    assert!(!first_annot(&scrub.page).contains_key("A"));
    assert_eq!(scrub.counts.javascript, 1);
}

#[test]
fn test_a_scripted_next_is_cut_and_the_harmless_action_stays() {
    let page = page_with_annot_action(goto(Some(rendition_js())));
    let scrub = sanitize_page(&page, &RedactionOptions::default(), |_| None);
    let a = first_annot(&scrub.page);
    let action = a.get("A").and_then(|o| o.as_dict()).expect("action kept");
    assert_eq!(action.get("S").and_then(|s| s.as_name()), Some("GoTo"));
    assert!(!action.contains_key("Next"));
}

#[test]
fn test_a_next_cycle_between_actions_ends() {
    let mut a = HashMap::new();
    a.insert("S".to_string(), Object::Name("GoTo".to_string()));
    a.insert("Next".to_string(), r(9));
    let a2 = a.clone();
    let page = page_with_annot_action(Object::Dictionary(a));
    let scrub = sanitize_page(&page, &RedactionOptions::default(), move |id| {
        (id == 9).then(|| Object::Dictionary(a2.clone()))
    });
    assert!(first_annot(&scrub.page).contains_key("A"));
}

/// A scripted action listed twice, or reached by two routes, is removed
/// each time it is reached.
#[test]
fn test_a_scripted_action_reached_twice_is_removed_both_times() {
    let resolve = |id: u32| match id {
        9 => Some(rendition_js()),
        8 => Some(goto(Some(r(9)))),
        _ => None,
    };
    let twice = goto(Some(Object::Array(vec![r(9), r(9)])));
    let scrub =
        sanitize_page(&page_with_annot_action(twice), &RedactionOptions::default(), resolve);
    let a = first_annot(&scrub.page);
    let action = a.get("A").and_then(|o| o.as_dict()).expect("action kept");
    assert!(!action.contains_key("Next"), "both entries are gone: {action:?}");
    let diamond = goto(Some(Object::Array(vec![r(8), r(9)])));
    let scrub =
        sanitize_page(&page_with_annot_action(diamond), &RedactionOptions::default(), resolve);
    let a = first_annot(&scrub.page);
    let action = a.get("A").and_then(|o| o.as_dict()).expect("action kept");
    match action.get("Next") {
        Some(Object::Array(a)) => {
            assert_eq!(a.len(), 1);
            assert!(!a[0].as_dict().expect("inline").contains_key("Next"));
        },
        other => panic!("Next: {other:?}"),
    }
}

#[test]
fn test_media_annotations_are_removed_with_embedded_files() {
    let mut annots = Vec::new();
    for st in ["Sound", "Movie", "Screen", "RichMedia", "3D", "Text"] {
        let mut d = HashMap::new();
        d.insert("Subtype".to_string(), Object::Name(st.to_string()));
        annots.push(Object::Dictionary(d));
    }
    let mut page = HashMap::new();
    page.insert("Annots".to_string(), Object::Array(annots));
    let scrub = sanitize_page(&page, &RedactionOptions::default(), |_| None);
    let kept = match scrub.page.get("Annots") {
        Some(Object::Array(a)) => a.len(),
        _ => 0,
    };
    assert_eq!(kept, 1, "only the Text annotation stays");
    assert_eq!(scrub.counts.embedded_files, 5);
}

#[test]
fn test_name_trees_of_renditions_and_presentations_are_removed() {
    let mut cat = base_catalog();
    let mut names = HashMap::new();
    names.insert("Renditions".to_string(), r(31));
    names.insert("AlternatePresentations".to_string(), r(32));
    names.insert("Dests".to_string(), r(33));
    cat.insert("Names".to_string(), Object::Dictionary(names));
    let scrub = sanitize_catalog(&cat, &RedactionOptions::default(), |_| None);
    let n = scrub
        .catalog
        .get("Names")
        .and_then(|o| o.as_dict())
        .expect("Names");
    assert!(!n.contains_key("Renditions") && !n.contains_key("AlternatePresentations"));
    assert!(n.contains_key("Dests"));
    assert!(scrub.removed_roots.contains(&31) && scrub.removed_roots.contains(&32));
}

/// An object may be a reference to another (§7.3.10), and the names behind two of them are
/// taken out as those behind one. What cannot be read is not kept either.
#[test]
fn test_names_behind_two_references_are_scrubbed() {
    let catalog = HashMap::from([("Names".to_string(), r(5))]);
    let names = HashMap::from([
        ("JavaScript".to_string(), r(7)),
        ("Dests".to_string(), r(8)),
    ]);
    let read = |names: Object| {
        let objects = HashMap::from([(5, r(6)), (6, names)]);
        sanitize_catalog(&catalog, &RedactionOptions::default(), |id| objects.get(&id).cloned())
            .catalog
    };
    let left = HashMap::from([("Dests".to_string(), r(8))]);
    assert_eq!(
        read(Object::Dictionary(names)),
        HashMap::from([("Names".to_string(), Object::Dictionary(left))])
    );
    assert_eq!(read(r(5)), HashMap::new());
    assert_eq!(read(Object::Null), HashMap::new());
}
