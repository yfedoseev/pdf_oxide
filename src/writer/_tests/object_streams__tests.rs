use super::*;

fn plain(id: u32, generation: u16, object: &Object) -> Result<Vec<u8>> {
    Ok(ObjectSerializer::compact().try_serialize_indirect(id, generation, object)?)
}

#[test]
fn test_streams_and_nonzero_generations_stay_outside_object_streams() {
    let stream = Object::Stream {
        dict: HashMap::new(),
        data: bytes::Bytes::from_static(b"q Q"),
    };
    let objects = vec![
        (1, 0, Object::Integer(7)),
        (2, 0, stream),
        (3, 2, Object::Integer(8)),
        (4, 0, Object::Integer(9)),
    ];
    let mut out = Vec::new();
    let mut next = 5;
    let entries =
        write_objects_packed(&mut out, &objects, &|id| id == 4, &mut next, false, &plain).unwrap();
    assert_eq!(
        entries[&1],
        XrefEntry::Packed {
            stream: 5,
            index: 0
        }
    );
    assert!(matches!(entries[&2], XrefEntry::Offset { generation: 0, .. }));
    assert!(matches!(entries[&3], XrefEntry::Offset { generation: 2, .. }));
    assert!(matches!(entries[&4], XrefEntry::Offset { .. }), "held back by the caller");
    assert!(matches!(entries[&5], XrefEntry::Offset { .. }), "the object stream itself");
    assert_eq!(next, 6);
    let text = String::from_utf8_lossy(&out);
    assert!(text.contains("/Type /ObjStm"), "{text}");
    assert!(text.contains("stream\n1 0 7\n"), "{text}");
}

#[test]
fn test_a_signature_dictionary_is_not_packed() {
    let sig = Object::Dictionary(HashMap::from([(
        "ByteRange".to_string(),
        Object::Array(vec![Object::Integer(0)]),
    )]));
    assert!(!may_be_packed(0, &sig));
    assert!(may_be_packed(0, &Object::Dictionary(HashMap::new())));
}

#[test]
fn test_object_streams_hold_at_most_a_hundred_objects() {
    let objects: Vec<_> = (1..=250)
        .map(|id| (id, 0, Object::Integer(id as i64)))
        .collect();
    let mut out = Vec::new();
    let mut next = 251;
    let entries =
        write_objects_packed(&mut out, &objects, &|_| false, &mut next, true, &plain).unwrap();
    assert_eq!(next, 254, "three object streams");
    assert_eq!(
        entries[&100],
        XrefEntry::Packed {
            stream: 251,
            index: 99
        }
    );
    assert_eq!(
        entries[&101],
        XrefEntry::Packed {
            stream: 252,
            index: 0
        }
    );
    assert_eq!(
        entries[&250],
        XrefEntry::Packed {
            stream: 253,
            index: 49
        }
    );
}

#[test]
fn test_free_entries_form_one_ascending_list() {
    let mut entries = BTreeMap::from([(
        2,
        XrefEntry::Offset {
            offset: 9,
            generation: 0,
        },
    )]);
    add_free_entries(&mut entries, 5);
    assert_eq!(
        entries[&0],
        XrefEntry::Free {
            next: 1,
            generation: 65535
        }
    );
    assert_eq!(
        entries[&1],
        XrefEntry::Free {
            next: 3,
            generation: 65535
        }
    );
    assert_eq!(
        entries[&3],
        XrefEntry::Free {
            next: 4,
            generation: 65535
        }
    );
    assert_eq!(
        entries[&4],
        XrefEntry::Free {
            next: 0,
            generation: 65535
        }
    );
}

#[test]
fn test_a_cross_reference_stream_of_a_whole_file_has_no_index() {
    let mut entries = BTreeMap::from([(
        1,
        XrefEntry::Offset {
            offset: 15,
            generation: 0,
        },
    )]);
    add_free_entries(&mut entries, 2);
    let mut out = vec![0; 40];
    write_cross_reference_stream(&mut out, &mut entries, 2, 3, vec![], false).unwrap();
    let text = String::from_utf8_lossy(&out[40..]);
    assert!(!text.contains("/Index"), "{text}");
    assert!(text.contains("/W [1 1 2]"), "{text}");
    assert!(text.ends_with("startxref\n40\n%%EOF\n"), "{text}");
}

#[test]
fn test_a_cross_reference_stream_of_an_update_lists_its_runs() {
    let at = |offset| XrefEntry::Offset {
        offset,
        generation: 0,
    };
    let mut entries = BTreeMap::from([(3, at(100)), (4, at(120)), (9, at(140))]);
    let mut out = vec![0; 200];
    write_cross_reference_stream(&mut out, &mut entries, 10, 11, vec![], false).unwrap();
    let text = String::from_utf8_lossy(&out[200..]);
    assert!(text.contains("/Index [3 2 9 2]"), "{text}");
}

#[test]
fn test_a_cross_reference_stream_refuses_an_object_past_its_size() {
    let mut entries = BTreeMap::new();
    let err = write_cross_reference_stream(&mut Vec::new(), &mut entries, 4, 4, vec![], false)
        .unwrap_err();
    assert!(matches!(err, Error::InvalidOperation(_)), "{err:?}");
}
