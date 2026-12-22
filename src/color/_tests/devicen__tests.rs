use super::*;
use std::collections::HashMap;

fn name(s: &str) -> Object {
    Object::Name(s.to_string())
}

fn dict(entries: Vec<(&str, Object)>) -> Object {
    Object::Dictionary(
        entries
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    )
}

fn none(_: &Object) -> Option<Object> {
    None
}

fn space(attrs: Object) -> Object {
    Object::Array(vec![
        name("DeviceN"),
        Object::Array(vec![name("Cyan"), name("Spot1")]),
        name("DeviceCMYK"),
        Object::Null,
        attrs,
    ])
}

#[test]
fn colorants_process_and_mixing_hints_are_read() {
    let separation = Object::Array(vec![name("Separation"), name("Spot1")]);
    let attrs = dict(vec![
        ("Subtype", name("NChannel")),
        ("Colorants", dict(vec![("Spot1", separation.clone())])),
        (
            "Process",
            dict(vec![
                ("ColorSpace", name("DeviceCMYK")),
                ("Components", Object::Array(vec![name("Cyan")])),
            ]),
        ),
        (
            "MixingHints",
            dict(vec![
                (
                    "Solidities",
                    dict(vec![
                        ("Spot1", Object::Real(1.0)),
                        ("Default", Object::Real(0.25)),
                        ("Bad", Object::Real(7.0)),
                    ]),
                ),
                ("PrintingOrder", Object::Array(vec![name("Cyan"), name("Spot1")])),
            ]),
        ),
    ]);
    let a = DeviceNAttributes::from_space(&space(attrs), &none).expect("attributes");
    assert_eq!(a.subtype, DeviceNSubtype::NChannel);
    assert_eq!(a.colorants.get("Spot1"), Some(&separation));
    let process = a.process.as_ref().expect("process");
    assert_eq!(process.components, vec!["Cyan".to_string()]);
    let hints = a.mixing_hints.as_ref().expect("hints");
    assert_eq!(hints.printing_order, vec!["Cyan".to_string(), "Spot1".to_string()]);
    assert_eq!(a.solidity("Spot1"), 1.0);
    assert_eq!(a.solidity("Cyan"), 0.25, "the Default entry covers a colorant not named");
    assert_eq!(a.solidity("Bad"), 1.0, "a solidity is a number from 0 to 1");
}

#[test]
fn without_a_default_a_colorant_not_named_is_transparent() {
    let attrs = dict(vec![(
        "MixingHints",
        dict(vec![("Solidities", dict(vec![("Spot1", Object::Real(0.5))]))]),
    )]);
    let a = DeviceNAttributes::from_space(&space(attrs), &none).expect("attributes");
    assert_eq!(a.subtype, DeviceNSubtype::DeviceN);
    assert_eq!(a.solidity("Other"), 0.0);
}

#[test]
fn a_space_that_is_not_devicen_or_has_no_attributes_has_none() {
    assert!(DeviceNAttributes::from_space(&name("DeviceCMYK"), &none).is_none());
    let bare = Object::Array(vec![
        name("DeviceN"),
        Object::Array(vec![name("A")]),
        name("DeviceGray"),
        Object::Null,
    ]);
    assert!(DeviceNAttributes::from_space(&bare, &none).is_none());
    let other = Object::Array(vec![name("Separation"), name("A")]);
    assert!(DeviceNAttributes::from_space(&other, &none).is_none());
}

#[test]
fn references_are_followed_once_and_a_dangling_one_drops_the_entry() {
    let target = Object::Reference(crate::object::ObjectRef::new(9, 0));
    let resolve = |o: &Object| -> Option<Object> {
        match o {
            Object::Reference(r) if r.id == 9 => Some(dict(vec![("Spot1", Object::Null)])),
            _ => None,
        }
    };
    let attrs = dict(vec![
        ("Colorants", target.clone()),
        ("MixingHints", Object::Reference(crate::object::ObjectRef::new(10, 0))),
    ]);
    let a = DeviceNAttributes::from_space(&space(attrs), &resolve).expect("attributes");
    assert!(a.colorants.contains_key("Spot1"));
    assert!(a.mixing_hints.is_none());
}

#[test]
fn the_entries_read_from_a_dictionary_are_bounded() {
    let mut big: HashMap<String, Object> = HashMap::new();
    for i in 0..(MAX_ENTRIES + 500) {
        big.insert(format!("C{i:05}"), Object::Null);
    }
    let attrs = dict(vec![("Colorants", Object::Dictionary(big))]);
    let a = DeviceNAttributes::from_space(&space(attrs), &none).expect("attributes");
    assert_eq!(a.colorants.len(), MAX_ENTRIES);
    assert!(a.colorants.contains_key("C00000"), "the first names by sort order are kept");
}
