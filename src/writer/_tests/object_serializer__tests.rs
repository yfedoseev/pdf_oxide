use super::*;

#[test]
fn test_serialize_null() {
    let s = ObjectSerializer::new();
    assert_eq!(s.serialize_to_string(&Object::Null).unwrap(), "null");
}

fn stream(tag: &str) -> Object {
    let mut d = HashMap::new();
    d.insert("Subtype".to_string(), Object::Name("Form".to_string()));
    Object::Stream {
        dict: d,
        data: bytes::Bytes::from(tag.to_string()),
    }
}

#[test]
fn test_hoist_appearance_stream_replaces_inline_n_with_reference() {
    // An annotation whose `/AP /N` is an inline stream must come back with
    // `/N` rewritten to an indirect reference and the stream returned for
    // separate writing -- a stream is illegal as a direct dict value.
    let mut ap = HashMap::new();
    ap.insert("N".to_string(), stream("appearance"));
    let mut annot = HashMap::new();
    annot.insert("Subtype".to_string(), Object::Name("Watermark".to_string()));
    annot.insert("AP".to_string(), Object::Dictionary(ap));

    let mut next_id = 42;
    let hoisted = hoist_appearance_streams(&mut annot, &mut next_id);

    assert_eq!(next_id, 43, "one id consumed");
    assert_eq!(hoisted.len(), 1);
    assert_eq!(hoisted[0].0, 42);
    assert!(matches!(hoisted[0].1, Object::Stream { .. }));

    let Object::Dictionary(ap) = &annot["AP"] else {
        panic!("AP not a dict")
    };
    assert_eq!(ap["N"], Object::Reference(ObjectRef::new(42, 0)));

    // And it must serialize as an indirect ref, never as an inline stream.
    let rendered = ObjectSerializer::new()
        .serialize_to_string(&annot["AP"])
        .unwrap();
    assert!(rendered.contains("42 0 R"), "got: {rendered}");
    assert!(!rendered.contains("stream"), "inline stream leaked: {rendered}");
}

#[test]
fn test_hoist_appearance_handles_named_state_substreams() {
    // `/N` may be a dict of named states (e.g. checkbox /On, /Off); each
    // state's stream must be hoisted independently.
    let mut states = HashMap::new();
    states.insert("On".to_string(), stream("on"));
    states.insert("Off".to_string(), stream("off"));
    let mut ap = HashMap::new();
    ap.insert("N".to_string(), Object::Dictionary(states));
    let mut annot = HashMap::new();
    annot.insert("AP".to_string(), Object::Dictionary(ap));

    let mut next_id = 100;
    let hoisted = hoist_appearance_streams(&mut annot, &mut next_id);

    assert_eq!(hoisted.len(), 2);
    assert_eq!(next_id, 102);
    let Object::Dictionary(ap) = &annot["AP"] else {
        panic!("AP not a dict")
    };
    let Object::Dictionary(states) = &ap["N"] else {
        panic!("N not a dict")
    };
    assert!(matches!(states["On"], Object::Reference(_)));
    assert!(matches!(states["Off"], Object::Reference(_)));
}

/// Each named appearance state gets the same object id on every run.
/// The states were hoisted in their dictionary's hash order, so which of
/// a checkbox's `/On` and `/Off` streams took the first id changed
/// between two writes of one document.
#[test]
fn test_hoisted_state_ids_are_the_same_every_run() {
    let ids = || {
        let mut states = HashMap::new();
        for name in ["On", "Off", "Mixed", "Yes", "No", "Neutral"] {
            states.insert(name.to_string(), stream(name));
        }
        let mut ap = HashMap::new();
        ap.insert("N".to_string(), Object::Dictionary(states));
        let mut annot = HashMap::new();
        annot.insert("AP".to_string(), Object::Dictionary(ap));
        let mut next_id = 100;
        hoist_appearance_streams(&mut annot, &mut next_id);
        let Object::Dictionary(ap) = &annot["AP"] else {
            panic!("AP not a dict")
        };
        let Object::Dictionary(states) = &ap["N"] else {
            panic!("N not a dict")
        };
        let mut by_name: Vec<(String, u32)> = states
            .iter()
            .map(|(k, v)| (k.clone(), v.as_reference().expect("hoisted").id))
            .collect();
        by_name.sort();
        by_name
    };
    let first = ids();
    for run in 1..24 {
        assert_eq!(ids(), first, "run {run} numbered the states differently");
    }
}

#[test]
fn test_hoist_appearance_noop_without_streams() {
    // No `/AP`, or an `/AP` without streams, must consume no ids.
    let mut annot = HashMap::new();
    annot.insert("Subtype".to_string(), Object::Name("Link".to_string()));
    let mut next_id = 7;
    assert!(hoist_appearance_streams(&mut annot, &mut next_id).is_empty());
    assert_eq!(next_id, 7);
}

#[test]
fn test_serialize_boolean() {
    let s = ObjectSerializer::new();
    assert_eq!(s.serialize_to_string(&Object::Boolean(true)).unwrap(), "true");
    assert_eq!(s.serialize_to_string(&Object::Boolean(false)).unwrap(), "false");
}

#[test]
fn test_serialize_integer() {
    let s = ObjectSerializer::new();
    assert_eq!(s.serialize_to_string(&Object::Integer(42)).unwrap(), "42");
    assert_eq!(s.serialize_to_string(&Object::Integer(-123)).unwrap(), "-123");
}

#[test]
fn test_serialize_real() {
    let s = ObjectSerializer::new();
    assert_eq!(s.serialize_to_string(&Object::Real(3.14258)).unwrap(), "3.14258");
    assert_eq!(s.serialize_to_string(&Object::Real(1.0)).unwrap(), "1");
    assert_eq!(s.serialize_to_string(&Object::Real(0.5)).unwrap(), "0.5");
}

#[test]
fn test_real_beyond_the_float_range_is_written_in_full() {
    let s = ObjectSerializer::compact();
    assert_eq!(
        s.serialize_to_string(&Object::Real(1e39)).unwrap(),
        format!("1{}.0", "0".repeat(39))
    );
    assert!(!s
        .serialize_to_string(&Object::Real(-1e300))
        .unwrap()
        .contains('e'));
}

#[test]
fn test_real_beyond_the_integer_range_is_written_as_a_real() {
    let s = ObjectSerializer::compact();
    assert_eq!(s.serialize_to_string(&Object::Real(2147483647.0)).unwrap(), "2147483647");
    assert_eq!(s.serialize_to_string(&Object::Real(1e12)).unwrap(), "1000000000000.0");
    assert_eq!(s.serialize_to_string(&Object::Real(-1e20)).unwrap(), "-100000000000000000000.0");
}

#[test]
fn test_small_reals_keep_their_significant_digits() {
    let s = ObjectSerializer::compact();
    assert_eq!(s.serialize_to_string(&Object::Real(1e-6)).unwrap(), "0.000001");
    assert_eq!(s.serialize_to_string(&Object::Real(-3e-7)).unwrap(), "-0.0000003");
    assert_eq!(s.serialize_to_string(&Object::Real(0.00012)).unwrap(), "0.00012");
    // Below the smallest magnitude Table C.1 allows, the value is zero.
    assert_eq!(s.serialize_to_string(&Object::Real(1e-39)).unwrap(), "0");
}

#[test]
fn test_unwritable_reals_are_errors() {
    let s = ObjectSerializer::compact();
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(s.try_serialize(&Object::Real(v)).is_err(), "{v}");
        assert!(s
            .try_serialize_indirect(1, 0, &Object::Array(vec![Object::Real(v)]))
            .is_err());
    }
}

#[test]
fn test_serialize_string() {
    let s = ObjectSerializer::new();
    assert_eq!(
        s.serialize_to_string(&Object::String(b"Hello".to_vec()))
            .unwrap(),
        "(Hello)"
    );
    assert_eq!(
        s.serialize_to_string(&Object::String(b"Test (parens)".to_vec()))
            .unwrap(),
        "(Test \\(parens\\))"
    );
}

#[test]
fn test_serialize_hex_string() {
    let s = ObjectSerializer::new();
    // Binary data should use hex string
    assert_eq!(
        s.serialize_to_string(&Object::String(vec![0x00, 0xFF, 0x80]))
            .unwrap(),
        "<00FF80>"
    );
}

#[test]
fn test_serialize_name() {
    let s = ObjectSerializer::new();
    assert_eq!(
        s.serialize_to_string(&Object::Name("Type".to_string()))
            .unwrap(),
        "/Type"
    );
    assert_eq!(
        s.serialize_to_string(&Object::Name("Font".to_string()))
            .unwrap(),
        "/Font"
    );
}

#[test]
fn test_serialize_name_with_special_chars() {
    let s = ObjectSerializer::new();
    assert_eq!(
        s.serialize_to_string(&Object::Name("Name With Space".to_string()))
            .unwrap(),
        "/Name#20With#20Space"
    );
}

/// §7.3.5: every delimiter, and `#`, travels as `#xx` in a written name;
/// a literal `(` or `)` ends the name and the rest of the dictionary is
/// read as other objects.
#[test]
fn test_serialize_name_escapes_every_delimiter() {
    let s = ObjectSerializer::new();
    assert_eq!(
        s.serialize_to_string(&Object::Name("On (sign) <x> [y] {z} a/b 5% #1".to_string()))
            .unwrap(),
        "/On#20#28sign#29#20#3Cx#3E#20#5By#5D#20#7Bz#7D#20a#2Fb#205#25#20#231"
    );
}

#[test]
fn test_serialize_array() {
    let s = ObjectSerializer::compact();
    let arr = Object::Array(vec![Object::Integer(1), Object::Integer(2), Object::Integer(3)]);
    assert_eq!(s.serialize_to_string(&arr).unwrap(), "[1 2 3]");
}

#[test]
fn test_serialize_dictionary() {
    let s = ObjectSerializer::compact();
    let dict = ObjectSerializer::dict(vec![
        ("Type", ObjectSerializer::name("Page")),
        ("Count", ObjectSerializer::integer(1)),
    ]);
    let result = s.serialize_to_string(&dict).unwrap();
    assert!(result.starts_with("<<"));
    assert!(result.ends_with(">>"));
    assert!(result.contains("/Type /Page"));
    assert!(result.contains("/Count 1"));
}

#[test]
fn test_serialize_reference() {
    let s = ObjectSerializer::new();
    let r = Object::Reference(ObjectRef::new(10, 0));
    assert_eq!(s.serialize_to_string(&r).unwrap(), "10 0 R");
}

#[test]
fn test_serialize_indirect() {
    let s = ObjectSerializer::new();
    let bytes = s
        .try_serialize_indirect(1, 0, &Object::Integer(42))
        .unwrap();
    let str = String::from_utf8_lossy(&bytes);
    assert!(str.contains("1 0 obj"));
    assert!(str.contains("42"));
    assert!(str.contains("endobj"));
}

#[test]
fn test_serialize_stream() {
    let s = ObjectSerializer::compact();
    let mut dict = HashMap::new();
    dict.insert("Filter".to_string(), Object::Name("FlateDecode".to_string()));

    let stream = Object::Stream {
        dict,
        data: bytes::Bytes::from_static(b"stream data"),
    };

    let result = s.serialize_to_string(&stream).unwrap();
    assert!(result.contains("/Length 11"));
    assert!(result.contains("stream\n"));
    assert!(result.contains("stream data"));
    assert!(result.contains("\nendstream"));
}

#[test]
fn test_a_stream_states_the_length_of_the_data_it_writes() {
    // A dictionary read from a damaged file can carry a /Length that
    // does not describe the data kept for it; the written stream states
    // the bytes it writes.
    let s = ObjectSerializer::compact();
    for stale in [
        Object::Integer(3),
        Object::Reference(crate::object::ObjectRef::new(9, 0)),
    ] {
        let mut dict = HashMap::new();
        dict.insert("Length".to_string(), stale);
        let stream = Object::Stream {
            dict,
            data: bytes::Bytes::from_static(b"stream data"),
        };
        let result = s.serialize_to_string(&stream).unwrap();
        assert!(result.contains("/Length 11"), "{result}");
        assert!(!result.contains("/Length 3") && !result.contains("9 0 R"), "{result}");
    }
}

#[test]
fn test_rect_helper() {
    let rect = ObjectSerializer::rect(0.0, 0.0, 612.0, 792.0);
    let s = ObjectSerializer::compact();
    assert_eq!(s.serialize_to_string(&rect).unwrap(), "[0 0 612 792]");
}
