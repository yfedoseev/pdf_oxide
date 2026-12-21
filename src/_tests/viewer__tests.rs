use super::*;

#[test]
fn test_collection_value_typing() {
    let st = |v: &str| Object::String(v.as_bytes().to_vec());
    assert_eq!(
        CollectionValue::from_object(&st("x"), Some("S")),
        Some(CollectionValue::Text("x".into()))
    );
    assert_eq!(
        CollectionValue::from_object(&st("D:2026"), Some("D")),
        Some(CollectionValue::Date("D:2026".into()))
    );
    assert_eq!(
        CollectionValue::from_object(&Object::Integer(3), Some("N")),
        Some(CollectionValue::Number(3.0))
    );
    // With no schema field the value types itself.
    assert_eq!(
        CollectionValue::from_object(&Object::Real(1.5), None),
        Some(CollectionValue::Number(1.5))
    );
    assert_eq!(CollectionValue::from_object(&Object::Null, Some("S")), None);
}
