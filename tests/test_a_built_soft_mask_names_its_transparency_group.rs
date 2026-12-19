//! A soft mask built by `ExtGStateBuilder` names its transparency group.
//!
//! ISO 32000-1:2008 §11.6.5.2, Table 144: a soft-mask dictionary requires
//! `/S` and `/G`, the transparency group XObject the mask is computed from;
//! `/TR` is a function or the name `/Identity`. A dictionary without `/G` is
//! not a soft mask, so a group that is not an object reference leaves
//! `/SMask` out rather than writing one.

use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::{ExtGStateBuilder, SoftMask, SoftMaskSubtype};

fn soft_mask(group_ref: &str, transfer: Option<&str>) -> Object {
    ExtGStateBuilder::new()
        .soft_mask(SoftMask::Group {
            group_ref: group_ref.to_string(),
            subtype: SoftMaskSubtype::Luminosity,
            backdrop: None,
            transfer: transfer.map(str::to_string),
        })
        .build()
}

#[test]
fn test_a_built_soft_mask_carries_its_group_and_transfer() {
    let state = soft_mask("12 0 R", Some("Identity"));
    let smask = state
        .as_dict()
        .and_then(|d| d.get("SMask"))
        .and_then(Object::as_dict)
        .expect("a soft mask dictionary");
    assert_eq!(smask.get("G"), Some(&Object::Reference(ObjectRef::new(12, 0))));
    assert_eq!(smask.get("TR"), Some(&Object::Name("Identity".to_string())));
    assert_eq!(smask.get("S"), Some(&Object::Name("Luminosity".to_string())));
}

#[test]
fn test_a_soft_mask_whose_group_is_not_a_reference_is_left_out() {
    let state = soft_mask("nonsense", None);
    let dict = state.as_dict().expect("an ExtGState dictionary");
    assert!(!dict.contains_key("SMask"), "{dict:?}");
}
