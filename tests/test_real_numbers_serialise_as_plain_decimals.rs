//! The object serialiser must write every finite real as a plain decimal
//! that reads back as (almost) the same number, and refuse non-finite values.

use pdf_oxide::object::Object;
use pdf_oxide::parser::parse_object;
use pdf_oxide::writer::ObjectSerializer;

fn written(v: f64) -> Result<String, String> {
    ObjectSerializer::compact()
        .try_serialize(&Object::Real(v))
        .map(|b| String::from_utf8(b).unwrap())
        .map_err(|e| e.to_string())
}

fn as_number(o: &Object) -> f64 {
    match o {
        Object::Integer(i) => *i as f64,
        Object::Real(r) => *r,
        other => panic!("not a number: {other:?}"),
    }
}

#[test]
fn test_finite_reals_are_plain_decimals_that_read_back() {
    for v in [
        0.0,
        -0.0,
        1.5,
        2147483647.0,
        1e12,
        1e20,
        1e-6,
        -3e-7,
        1e-30,
        -123456.789,
    ] {
        let text = written(v).unwrap_or_else(|e| panic!("{v} failed: {e}"));
        assert!(!text.contains(['e', 'E']), "{v} -> {text}");
        assert!(!text.contains("NaN") && !text.contains("inf"), "{v} -> {text}");
        let (_, parsed) = parse_object(text.as_bytes()).unwrap_or_else(|_| panic!("{text}"));
        let back = as_number(&parsed);
        if v == 0.0 {
            assert_eq!(back, 0.0);
        } else {
            assert!(((back - v) / v).abs() < 1e-6, "{v} -> {text} -> {back}");
        }
    }
}

#[test]
fn test_non_finite_reals_are_rejected() {
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(written(v).is_err(), "{v} must not be written");
    }
}

#[test]
fn test_ordinary_reals_keep_their_exact_text() {
    for (v, text) in [
        (1.0, "1"),
        (-42.0, "-42"),
        (0.5, "0.5"),
        (3.14258, "3.14258"),
        (595.276, "595.276"),
        (-0.25, "-0.25"),
        (612.0, "612"),
        (0.12346, "0.12346"),
    ] {
        assert_eq!(written(v).unwrap(), text);
    }
}
