//! Each object in an object stream is parsed once, from its own bytes.
//!
//! §7.5.7: an object stream begins with pairs of an object number and "the
//! byte offset in the decoded stream of that object", and "the offsets shall
//! be in increasing order". Every pair was parsed from its offset to the end
//! of the stream, with no check that offsets were distinct, so n pairs naming
//! one large object parsed it n times. Now each object is read from its offset
//! up to the next one, and an offset another pair already named is refused.

mod common;

use pdf_oxide::object::Object;
use pdf_oxide::objstm::parse_object_stream;
use std::collections::HashMap;
use std::time::Duration;

/// `n` pairs `k 0`, every one naming offset 0, over one `n`-element array.
fn shared_offset_stream(n: usize) -> Object {
    let pairs: String = (1..=n).map(|k| format!("{k} 0 ")).collect();
    let body = format!("[{}]", "0 ".repeat(n));
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("ObjStm".to_string()));
    dict.insert("N".to_string(), Object::Integer(n as i64));
    dict.insert("First".to_string(), Object::Integer(pairs.len() as i64));
    Object::Stream {
        dict,
        data: format!("{pairs}{body}").into_bytes().into(),
    }
}

/// Two objects at their own offsets, the first ending where the second begins.
#[test]
fn test_objects_at_increasing_offsets_are_each_read() {
    let pairs = "1 0 2 6 ";
    let body = "[1 2] (two)";
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("ObjStm".to_string()));
    dict.insert("N".to_string(), Object::Integer(2));
    dict.insert("First".to_string(), Object::Integer(pairs.len() as i64));
    let stream = Object::Stream {
        dict,
        data: format!("{pairs}{body}").into_bytes().into(),
    };
    let objects = parse_object_stream(&stream).expect("parse");
    assert_eq!(objects.len(), 2, "{objects:?}");
    assert!(matches!(objects.get(&2), Some(Object::String(s)) if s == b"two"));
}

#[test]
fn test_pairs_sharing_an_offset_parse_it_once() {
    let objects = parse_object_stream(&shared_offset_stream(1000)).expect("parse");
    assert_eq!(objects.len(), 1, "only the first pair names that offset");

    // A ratio, not a duration (see `test_page_cost_does_not_grow_with_page_count`):
    // four times the pairs is four times linear work, sixteen times quadratic.
    let cost = |n: usize| {
        let stream = shared_offset_stream(n);
        (0..3)
            .map(|_| {
                let start = common::cost::thread_cpu();
                parse_object_stream(&stream).expect("parse");
                common::cost::thread_cpu().saturating_sub(start)
            })
            .min()
            .expect("three runs")
    };
    let (single, quadruple) = common::cost::least_costs(|| cost(2000), || cost(8000));
    let ratio = quadruple.as_secs_f64() / single.as_secs_f64().max(1e-6);
    assert!(
        ratio < 8.0 || quadruple < Duration::from_millis(50),
        "2000 pairs took {single:?}, 8000 took {quadruple:?}: ratio {ratio:.1}"
    );
}
