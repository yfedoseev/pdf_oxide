use super::*;

#[test]
fn test_permission_values_round_trip() {
    for p in 1..=3 {
        assert_eq!(i64::from(DocMdpPermission::from_p(p).unwrap().p()), p);
    }
    assert_eq!(DocMdpPermission::from_p(0), None);
    assert_eq!(DocMdpPermission::from_p(4), None);
}

#[test]
fn test_the_worst_of_two_verdicts_wins() {
    use Changes::*;
    assert_eq!(Permitted.worst(Permitted), Permitted);
    assert_eq!(Permitted.worst(Unchecked), Unchecked);
    assert_eq!(Unchecked.worst(NotPermitted), NotPermitted);
    assert_eq!(NotPermitted.worst(Permitted), NotPermitted);
}

#[test]
fn test_differing_keys_lists_each_changed_key_once() {
    let old = HashMap::from([
        ("A".to_string(), Object::Integer(1)),
        ("B".to_string(), Object::Integer(2)),
    ]);
    let new = HashMap::from([
        ("A".to_string(), Object::Integer(1)),
        ("B".to_string(), Object::Integer(3)),
        ("C".to_string(), Object::Integer(4)),
    ]);
    assert_eq!(differing_keys(&old, &new), ["B", "C"]);
}

#[test]
fn test_references_are_found_in_nested_values() {
    let object = Object::Dictionary(HashMap::from([(
        "K".to_string(),
        Object::Array(vec![Object::Reference(ObjectRef::new(7, 0))]),
    )]));
    let mut found = Vec::new();
    references_in(&object, &mut found, 0);
    assert_eq!(found, [ObjectRef::new(7, 0)]);
}

/// A header read from the document's bytes is judged as it would be on
/// the whole remainder of them: past white space longer than the first
/// window, and without reading on through binary data that cannot be
/// one.
#[test]
fn test_an_object_header_is_read_from_as_much_of_the_file_as_it_needs() {
    let pdf = crate::api::Pdf::from_text("header").unwrap().into_bytes();
    let base = pdf.len() as u64;
    let mut bytes = pdf;
    let spaced = bytes.len() as u64;
    bytes.extend(std::iter::repeat_n(b' ', 1000));
    bytes.extend_from_slice(b"7 0 obj\n<< >>\nendobj\n");
    let binary = bytes.len() as u64;
    bytes.extend(std::iter::repeat_n(0xA5u8, 1 << 20));
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    assert!(header_opens_at(&doc, spaced, 7));
    assert!(!header_opens_at(&doc, spaced, 8));
    assert!(!header_opens_at(&doc, binary, 7));
    assert!(!header_opens_at(&doc, base + (2 << 20), 7), "past the end");
}
