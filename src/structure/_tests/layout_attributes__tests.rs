use super::*;
use crate::structure::StructType;
use std::collections::HashMap;

fn elem(attrs: &[(&str, Object)]) -> StructElem {
    let mut e = StructElem::new(StructType::P);
    e.attributes = attrs
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect::<HashMap<_, _>>();
    e
}
fn name(s: &str) -> Object {
    Object::Name(s.to_string())
}
fn nums(v: &[f64]) -> Object {
    Object::Array(v.iter().map(|x| Object::Real(*x)).collect())
}

#[test]
fn test_defaults_are_the_specifications() {
    let a = LayoutAttributes::resolve(&elem(&[]), None);
    assert_eq!(a, LayoutAttributes::default());
    assert_eq!(a.placement, Placement::Inline);
    assert_eq!(a.writing_mode, WritingMode::LrTb);
    assert_eq!(a.text_align, TextAlign::Start);
    assert_eq!(a.column_count, 1);
    assert_eq!(a.width, Dimension::Auto);
    assert_eq!(a.text_decoration, TextDecoration::None);
    assert_eq!(a.space_before, 0.0);
}

#[test]
fn test_own_values_read_with_their_types() {
    let a = LayoutAttributes::resolve(
        &elem(&[
            ("Placement", name("Block")),
            ("SpaceBefore", Object::Integer(6)),
            ("SpaceAfter", Object::Real(3.5)),
            ("BBox", nums(&[10.0, 20.0, 110.0, 220.0])),
            ("Width", Object::Integer(100)),
            ("Height", name("Auto")),
            ("BackgroundColor", nums(&[1.0, 0.0, 0.5])),
            ("BorderStyle", name("Solid")),
            ("Padding", nums(&[1.0, 2.0, 3.0, 4.0])),
            ("BaselineShift", Object::Real(4.0)),
            ("TextDecorationType", name("Underline")),
            ("ColumnCount", Object::Integer(3)),
            ("ColumnGap", Object::Integer(12)),
            ("ColumnWidths", nums(&[100.0, 120.0])),
        ]),
        None,
    );
    assert_eq!(a.placement, Placement::Block);
    assert_eq!((a.space_before, a.space_after), (6.0, 3.5));
    assert_eq!(a.bbox, Some([10.0, 20.0, 110.0, 220.0]));
    assert_eq!((a.width, a.height), (Dimension::Value(100.0), Dimension::Auto));
    assert_eq!(a.background_color, Some([1.0, 0.0, 0.5]));
    assert_eq!(a.border_style, Some(Edges::Uniform(BorderStyle::Solid)));
    assert_eq!(a.padding, Some(Edges::PerEdge([Some(1.0), Some(2.0), Some(3.0), Some(4.0)])));
    assert_eq!(a.baseline_shift, 4.0);
    assert_eq!(a.text_decoration, TextDecoration::Underline);
    assert_eq!(a.column_count, 3);
    assert_eq!(a.column_gap, vec![12.0]);
    assert_eq!(a.column_widths, vec![100.0, 120.0]);
}

#[test]
fn test_inheritable_attributes_come_from_the_parent_and_the_rest_do_not() {
    let parent = LayoutAttributes::resolve(
        &elem(&[
            ("WritingMode", name("RlTb")),
            ("TextAlign", name("Justify")),
            ("Color", nums(&[0.0, 0.0, 1.0])),
            ("TextIndent", Object::Integer(8)),
            ("Placement", name("Block")),
            ("SpaceBefore", Object::Integer(9)),
            ("TextDecorationType", name("LineThrough")),
            ("BackgroundColor", nums(&[0.5, 0.5, 0.5])),
        ]),
        None,
    );
    let child = LayoutAttributes::resolve(&elem(&[]), Some(&parent));
    assert_eq!(child.writing_mode, WritingMode::RlTb);
    assert!(child.is_right_to_left());
    assert_eq!(child.text_align, TextAlign::Justify);
    assert_eq!(child.color, Some([0.0, 0.0, 1.0]));
    assert_eq!(child.text_indent, 8.0);
    // Not inheritable: Placement, SpaceBefore, TextDecorationType, BackgroundColor.
    assert_eq!(child.placement, Placement::Inline);
    assert_eq!(child.space_before, 0.0);
    assert_eq!(child.text_decoration, TextDecoration::None);
    assert_eq!(child.background_color, None);
    // The child's own value wins over the parent's.
    let own = LayoutAttributes::resolve(&elem(&[("WritingMode", name("LrTb"))]), Some(&parent));
    assert_eq!(own.writing_mode, WritingMode::LrTb);
}

#[test]
fn test_a_value_of_the_wrong_type_is_absent() {
    let a = LayoutAttributes::resolve(
        &elem(&[
            ("SpaceBefore", name("Big")),
            ("ColumnCount", Object::Integer(0)),
            ("BackgroundColor", nums(&[2.0, 0.0, 0.0])),
            ("Placement", name("Sideways")),
        ]),
        None,
    );
    assert_eq!(a, LayoutAttributes::default());
}

#[test]
fn test_print_field_attributes() {
    let f = PrintField::of(&elem(&[
        ("Role", name("cb")),
        ("checked", name("on")),
        ("Desc", Object::String(b"Agree".to_vec())),
    ]))
    .unwrap();
    assert_eq!(f.role, Some(PrintFieldRole::CheckBox));
    assert_eq!(f.checked, CheckedState::On);
    assert_eq!(f.description.as_deref(), Some("Agree"));
    let g = PrintField::of(&elem(&[("Role", name("tv"))])).unwrap();
    assert_eq!(g.checked, CheckedState::Off);
    assert!(PrintField::of(&elem(&[])).is_none());
}
