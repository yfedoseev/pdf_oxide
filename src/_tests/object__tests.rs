use super::*;
use std::collections::HashMap;

/// A dictionary where a stream is expected reads as an empty stream and
/// is reported with its object number.
#[test]
fn test_a_dictionary_read_as_a_stream_is_reported_with_its_object() {
    let _ = crate::extractors::warnings::drain_global_warnings();
    let dict = Object::Dictionary(HashMap::new());
    assert_eq!(dict.decode_stream_data_with_decryption(None, 7, 0).unwrap(), b"");
    let warnings = crate::extractors::warnings::drain_global_warnings();
    assert!(
        warnings
            .iter()
            .any(|w| w.message.starts_with("object 7 0 is a dictionary")),
        "{warnings:?}"
    );
}

/// An image's dictionary keeps the image filters for the image path.
#[test]
fn test_image_streams_are_recognised() {
    let d = |pairs: &[(&str, Object)]| -> HashMap<String, Object> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    };
    assert!(is_image_stream(&d(&[("Subtype", Object::Name("Image".into()))])));
    assert!(is_image_stream(&d(&[
        ("Width", Object::Integer(1)),
        ("Height", Object::Integer(1))
    ])));
    assert!(is_image_stream(&d(&[("W", Object::Integer(1)), ("H", Object::Integer(1))])));
    assert!(is_image_stream(&d(&[("ImageMask", Object::Boolean(true))])));
    assert!(!is_image_stream(&d(&[("Type", Object::Name("EmbeddedFile".into()))])));
}

/// A JBIG2 stream that is not an image is refused, not passed through.
#[test]
fn test_jbig2_on_a_stream_that_is_not_an_image_is_refused() {
    let dict: HashMap<String, Object> =
        [("Filter".to_string(), Object::Name("JBIG2Decode".into()))]
            .into_iter()
            .collect();
    let s = Object::Stream {
        dict,
        data: vec![0u8; 4].into(),
    };
    assert!(matches!(s.decode_stream_data(), Err(Error::UnsupportedFilter(_))));
}

/// Table 11: `/DamagedRowsBeforeError` is read, defaulting to 0.
#[test]
fn test_ccitt_damaged_rows_before_error_is_read() {
    let mut dict = HashMap::new();
    dict.insert("EndOfLine".to_string(), Object::Boolean(true));
    dict.insert("DamagedRowsBeforeError".to_string(), Object::Integer(3));
    let params = extract_ccitt_params(Some(&Object::Dictionary(dict))).unwrap();
    assert_eq!(params.damaged_rows_before_error, 3);
    let params = extract_ccitt_params(Some(&Object::Dictionary(HashMap::new()))).unwrap();
    assert_eq!(params.damaged_rows_before_error, 0);
}

/// Table 5: a stream whose dictionary has /F keeps its data in an
/// external file, and "the bytes between stream and endstream shall be
/// ignored". Those bytes were decoded as if they were the stream.
#[test]
fn test_an_external_file_stream_is_not_decoded_from_its_in_file_bytes() {
    let mut dict = std::collections::HashMap::new();
    dict.insert("F".to_string(), Object::String(b"data.bin".to_vec()));
    dict.insert("Length".to_string(), Object::Integer(11));
    let stream = Object::Stream {
        dict,
        data: bytes::Bytes::from_static(b"placeholder"),
    };
    match stream.decode_stream_data_with_decryption(None, 1, 0) {
        Err(crate::error::Error::Unsupported(msg)) => {
            assert!(msg.contains("external"), "{msg}")
        },
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn test_object_integer() {
    let obj = Object::Integer(42);
    assert_eq!(obj.as_integer(), Some(42));
    assert!(obj.as_name().is_none());
    assert!(!obj.is_null());
}

#[test]
fn test_object_name() {
    let obj = Object::Name("Type".to_string());
    assert_eq!(obj.as_name(), Some("Type"));
    assert!(obj.as_integer().is_none());
}

#[test]
fn test_object_bool() {
    let obj = Object::Boolean(true);
    assert_eq!(obj.as_bool(), Some(true));
}

#[test]
#[allow(clippy::approx_constant)]
fn test_object_real() {
    let obj = Object::Real(3.14);
    assert_eq!(obj.as_real(), Some(3.14));
}

#[test]
fn test_object_string() {
    let obj = Object::String(b"Hello".to_vec());
    assert_eq!(obj.as_string(), Some(&b"Hello"[..]));
}

#[test]
fn test_object_null() {
    let obj = Object::Null;
    assert!(obj.is_null());
    assert!(obj.as_integer().is_none());
}

#[test]
fn test_object_array() {
    let obj = Object::Array(vec![Object::Integer(1), Object::Integer(2)]);
    let arr = obj.as_array().unwrap();
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0].as_integer(), Some(1));
}

#[test]
fn test_object_dictionary() {
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("Page".to_string()));
    let obj = Object::Dictionary(dict);

    let d = obj.as_dict().unwrap();
    assert_eq!(d.get("Type").unwrap().as_name(), Some("Page"));
}

#[test]
fn test_object_stream_dict_access() {
    let mut dict = HashMap::new();
    dict.insert("Length".to_string(), Object::Integer(100));
    let obj = Object::Stream {
        dict,
        data: bytes::Bytes::from_static(b"stream data"),
    };

    // Stream objects should also be accessible as dictionaries
    let d = obj.as_dict().unwrap();
    assert_eq!(d.get("Length").unwrap().as_integer(), Some(100));
}

#[test]
fn test_object_reference() {
    let obj_ref = ObjectRef::new(10, 0);
    let obj = Object::Reference(obj_ref);

    assert_eq!(obj.as_reference(), Some(obj_ref));
    assert_eq!(obj_ref.id, 10);
    assert_eq!(obj_ref.gen, 0);
}

#[test]
fn test_object_ref_display() {
    let obj_ref = ObjectRef::new(10, 0);
    assert_eq!(format!("{}", obj_ref), "10 0 R");
}

#[test]
fn test_object_clone() {
    let obj = Object::Integer(42);
    let cloned = obj.clone();
    assert_eq!(obj, cloned);
}

#[test]
fn test_object_ref_hash() {
    use std::collections::HashSet;
    let mut set = HashSet::new();
    set.insert(ObjectRef::new(1, 0));
    set.insert(ObjectRef::new(2, 0));
    set.insert(ObjectRef::new(1, 0)); // Duplicate

    assert_eq!(set.len(), 2); // Should only have 2 unique refs
}

#[test]
fn test_decode_stream_no_filter() {
    let mut dict = HashMap::new();
    dict.insert("Length".to_string(), Object::Integer(5));
    let obj = Object::Stream {
        dict,
        data: bytes::Bytes::from_static(b"Hello"),
    };

    let decoded = obj.decode_stream_data().unwrap();
    assert_eq!(decoded, b"Hello");
}

#[test]
fn test_decode_stream_single_filter() {
    let mut dict = HashMap::new();
    dict.insert("Filter".to_string(), Object::Name("ASCIIHexDecode".to_string()));
    let obj = Object::Stream {
        dict,
        data: bytes::Bytes::from_static(b"48656C6C6F"), // "Hello" in hex
    };

    let decoded = obj.decode_stream_data().unwrap();
    assert_eq!(decoded, b"Hello");
}

#[test]
fn test_decode_stream_filter_array() {
    let mut dict = HashMap::new();
    // Note: filters are applied in order - first ASCII85, then what it produces
    dict.insert(
        "Filter".to_string(),
        Object::Array(vec![Object::Name("ASCIIHexDecode".to_string())]),
    );
    let obj = Object::Stream {
        dict,
        data: bytes::Bytes::from_static(b"48656C6C6F"),
    };

    let decoded = obj.decode_stream_data().unwrap();
    assert_eq!(decoded, b"Hello");
}

#[test]
fn test_decode_stream_not_a_stream() {
    let obj = Object::Integer(42);
    let result = obj.decode_stream_data();
    assert!(result.is_err());
    match result {
        Err(Error::InvalidObjectType { expected, found }) => {
            assert_eq!(expected, "Stream");
            assert_eq!(found, "Integer");
        },
        _ => panic!("Expected InvalidObjectType error"),
    }
}

#[test]
fn test_decode_dictionary_as_stream() {
    let mut dict = HashMap::new();
    dict.insert("Length".to_string(), Object::Integer(0));
    let obj = Object::Dictionary(dict);

    let decoded = obj.decode_stream_data().unwrap();
    assert!(decoded.is_empty());
}

#[test]
fn test_decode_dictionary_as_stream_with_filter() {
    let mut dict = HashMap::new();
    dict.insert("Filter".to_string(), Object::Name("ASCIIHexDecode".to_string()));
    let obj = Object::Dictionary(dict);

    // ASCIIHexDecode on empty data should produce empty output
    let decoded = obj.decode_stream_data().unwrap();
    assert!(decoded.is_empty());
}

/// A stream dictionary with `/Filter` and, optionally, `/DecodeParms`.
fn stream_dict(filter: Object, parms: Option<Object>) -> HashMap<String, Object> {
    let mut d = HashMap::new();
    d.insert("Filter".to_string(), filter);
    if let Some(p) = parms {
        d.insert("DecodeParms".to_string(), p);
    }
    d
}

fn name(n: &str) -> Object {
    Object::Name(n.to_string())
}

fn predictor(p: i64, columns: i64) -> Object {
    let mut d = HashMap::new();
    d.insert("Predictor".to_string(), Object::Integer(p));
    d.insert("Columns".to_string(), Object::Integer(columns));
    Object::Dictionary(d)
}

#[test]
fn test_filter_chain_single_name() {
    let chain = filter_chain(&stream_dict(name("FlateDecode"), None)).unwrap();
    assert_eq!(chain.len(), 1);
    assert_eq!(chain[0].0, "FlateDecode");
    assert!(chain[0].1.is_none());
}

#[test]
fn test_filter_chain_array_keeps_order() {
    let chain = filter_chain(&stream_dict(
        Object::Array(vec![name("ASCII85Decode"), name("FlateDecode")]),
        None,
    ))
    .unwrap();
    let names: Vec<&str> = chain.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, vec!["ASCII85Decode", "FlateDecode"]);
}

/// Table 5: `/Filter` is a name or an array of names; anything else is an
/// error, not an empty pipeline that would hand back the encoded bytes.
#[test]
fn test_filter_chain_refuses_a_filter_that_is_not_a_name() {
    assert!(filter_chain(&stream_dict(Object::Integer(42), None)).is_err());
    assert!(filter_chain(&stream_dict(
        Object::Array(vec![name("FlateDecode"), Object::Integer(42)]),
        None,
    ))
    .is_err());
}

#[test]
fn test_filter_chain_empty_or_null_filter_is_no_pipeline() {
    assert!(filter_chain(&stream_dict(Object::Array(vec![]), None))
        .unwrap()
        .is_empty());
    assert!(filter_chain(&stream_dict(Object::Null, None))
        .unwrap()
        .is_empty());
}

/// Table 5: an array of parameters pairs with the filters by position.
#[test]
fn test_decode_parms_array_pairs_by_position() {
    let chain = filter_chain(&stream_dict(
        Object::Array(vec![name("ASCIIHexDecode"), name("FlateDecode")]),
        Some(Object::Array(vec![Object::Dictionary(HashMap::new()), predictor(12, 5)])),
    ))
    .unwrap();
    assert_eq!(chain[0].1.as_ref().map(|p| p.predictor), Some(1));
    let flate = chain[1].1.as_ref().expect("the Flate filter's parameters");
    assert_eq!((flate.predictor, flate.columns), (12, 5));
}

#[test]
fn test_decode_parms_null_entry_is_no_parameters() {
    let chain = filter_chain(&stream_dict(
        Object::Array(vec![name("ASCII85Decode"), name("FlateDecode")]),
        Some(Object::Array(vec![Object::Null, predictor(15, 640)])),
    ))
    .unwrap();
    assert!(chain[0].1.is_none());
    assert_eq!(chain[1].1.as_ref().map(|p| p.columns), Some(640));
}

/// A single dictionary with several filters (outside Table 5) goes to the
/// filter that takes predictor parameters.
#[test]
fn test_single_decode_parms_dictionary_with_several_filters() {
    let chain = filter_chain(&stream_dict(
        Object::Array(vec![name("ASCII85Decode"), name("FlateDecode")]),
        Some(predictor(12, 5)),
    ))
    .unwrap();
    assert!(chain[0].1.is_none());
    assert_eq!(chain[1].1.as_ref().map(|p| p.predictor), Some(12));
}

#[test]
fn test_decode_parms_for_filter_finds_its_position() {
    let mut ccitt = HashMap::new();
    ccitt.insert("K".to_string(), Object::Integer(-1));
    let dict = stream_dict(
        Object::Array(vec![name("ASCII85Decode"), name("CCITTFaxDecode")]),
        Some(Object::Array(vec![
            Object::Dictionary(HashMap::new()),
            Object::Dictionary(ccitt),
        ])),
    );
    let p = decode_parms_for_filter(&dict, &["CCITTFaxDecode", "CCF"]).unwrap();
    assert_eq!(p.get("K"), Some(&Object::Integer(-1)));
    assert!(decode_parms_for_filter(&dict, &["JBIG2Decode"]).is_none());
}

// ---- Tests for type_name ----

#[test]
fn test_type_name_all_variants() {
    assert_eq!(Object::Null.type_name(), "Null");
    assert_eq!(Object::Boolean(true).type_name(), "Boolean");
    assert_eq!(Object::Integer(0).type_name(), "Integer");
    assert_eq!(Object::Real(0.0).type_name(), "Real");
    assert_eq!(Object::String(vec![]).type_name(), "String");
    assert_eq!(Object::Name("X".to_string()).type_name(), "Name");
    assert_eq!(Object::Array(vec![]).type_name(), "Array");
    assert_eq!(Object::Dictionary(HashMap::new()).type_name(), "Dictionary");
    assert_eq!(
        Object::Stream {
            dict: HashMap::new(),
            data: bytes::Bytes::new()
        }
        .type_name(),
        "Stream"
    );
    assert_eq!(Object::Reference(ObjectRef::new(1, 0)).type_name(), "Reference");
}

// ---- Tests for as_* methods returning None on wrong type ----

#[test]
fn test_as_integer_returns_none_for_non_integer() {
    assert!(Object::Null.as_integer().is_none());
    assert!(Object::Boolean(true).as_integer().is_none());
    assert!(Object::Real(1.0).as_integer().is_none());
    assert!(Object::String(vec![]).as_integer().is_none());
    assert!(Object::Name("X".to_string()).as_integer().is_none());
    assert!(Object::Array(vec![]).as_integer().is_none());
    assert!(Object::Dictionary(HashMap::new()).as_integer().is_none());
    assert!(Object::Reference(ObjectRef::new(1, 0))
        .as_integer()
        .is_none());
}

#[test]
fn test_as_name_returns_none_for_non_name() {
    assert!(Object::Null.as_name().is_none());
    assert!(Object::Integer(1).as_name().is_none());
    assert!(Object::Boolean(true).as_name().is_none());
    assert!(Object::Real(1.0).as_name().is_none());
    assert!(Object::String(vec![]).as_name().is_none());
    assert!(Object::Array(vec![]).as_name().is_none());
}

#[test]
fn test_as_dict_returns_none_for_non_dict() {
    assert!(Object::Null.as_dict().is_none());
    assert!(Object::Integer(1).as_dict().is_none());
    assert!(Object::Boolean(true).as_dict().is_none());
    assert!(Object::Real(1.0).as_dict().is_none());
    assert!(Object::String(vec![]).as_dict().is_none());
    assert!(Object::Name("X".to_string()).as_dict().is_none());
    assert!(Object::Array(vec![]).as_dict().is_none());
    assert!(Object::Reference(ObjectRef::new(1, 0)).as_dict().is_none());
}

#[test]
fn test_as_array_returns_none_for_non_array() {
    assert!(Object::Null.as_array().is_none());
    assert!(Object::Integer(1).as_array().is_none());
    assert!(Object::Dictionary(HashMap::new()).as_array().is_none());
    assert!(Object::Name("X".to_string()).as_array().is_none());
}

#[test]
fn test_as_reference_returns_none_for_non_reference() {
    assert!(Object::Null.as_reference().is_none());
    assert!(Object::Integer(1).as_reference().is_none());
    assert!(Object::Name("X".to_string()).as_reference().is_none());
    assert!(Object::Dictionary(HashMap::new()).as_reference().is_none());
}

#[test]
fn test_as_bool_returns_none_for_non_bool() {
    assert!(Object::Null.as_bool().is_none());
    assert!(Object::Integer(1).as_bool().is_none());
    assert!(Object::Real(1.0).as_bool().is_none());
    assert!(Object::String(vec![]).as_bool().is_none());
}

#[test]
fn test_as_real_returns_none_for_non_real() {
    assert!(Object::Null.as_real().is_none());
    assert!(Object::Integer(1).as_real().is_none());
    assert!(Object::Boolean(true).as_real().is_none());
    assert!(Object::String(vec![]).as_real().is_none());
}

#[test]
fn test_as_string_returns_none_for_non_string() {
    assert!(Object::Null.as_string().is_none());
    assert!(Object::Integer(1).as_string().is_none());
    assert!(Object::Boolean(true).as_string().is_none());
    assert!(Object::Real(1.0).as_string().is_none());
    assert!(Object::Name("X".to_string()).as_string().is_none());
}

#[test]
fn test_is_null_returns_false_for_non_null() {
    assert!(!Object::Integer(0).is_null());
    assert!(!Object::Boolean(false).is_null());
    assert!(!Object::Real(0.0).is_null());
    assert!(!Object::String(vec![]).is_null());
    assert!(!Object::Name("".to_string()).is_null());
    assert!(!Object::Array(vec![]).is_null());
    assert!(!Object::Dictionary(HashMap::new()).is_null());
}

// ---- Tests for ObjectRef ----

#[test]
fn test_object_ref_display_with_non_zero_gen() {
    let obj_ref = ObjectRef::new(42, 3);
    assert_eq!(format!("{}", obj_ref), "42 3 R");
}

#[test]
fn test_object_ref_equality() {
    let a = ObjectRef::new(5, 0);
    let b = ObjectRef::new(5, 0);
    let c = ObjectRef::new(5, 1);
    let d = ObjectRef::new(6, 0);
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert_ne!(a, d);
}

#[test]
fn test_object_ref_copy() {
    let a = ObjectRef::new(10, 0);
    let b = a; // Copy
    assert_eq!(a, b);
    // a is still usable after copy
    assert_eq!(a.id, 10);
}

// ---- Tests for predictor_params ----

#[test]
fn test_predictor_params_defaults() {
    let result = predictor_params(&HashMap::new()).unwrap();
    assert_eq!(result.predictor, 1);
    assert_eq!(result.columns, 1);
    assert_eq!(result.colors, 1);
    assert_eq!(result.bits_per_component, 8);
}

#[test]
fn test_predictor_params_custom_values() {
    let mut d = HashMap::new();
    d.insert("Predictor".to_string(), Object::Integer(12));
    d.insert("Columns".to_string(), Object::Integer(800));
    d.insert("Colors".to_string(), Object::Integer(3));
    d.insert("BitsPerComponent".to_string(), Object::Integer(16));
    let result = predictor_params(&d).unwrap();
    assert_eq!(result.predictor, 12);
    assert_eq!(result.columns, 800);
    assert_eq!(result.colors, 3);
    assert_eq!(result.bits_per_component, 16);
}

#[test]
fn test_decode_parms_array_shorter_than_the_filters_leaves_the_rest_bare() {
    let chain = filter_chain(&stream_dict(
        Object::Array(vec![name("ASCII85Decode"), name("FlateDecode")]),
        Some(Object::Array(vec![])),
    ))
    .unwrap();
    assert!(chain.iter().all(|(_, p)| p.is_none()));
}

#[test]
fn test_decode_parms_entries_that_are_not_dictionaries_are_no_parameters() {
    let chain = filter_chain(&stream_dict(
        Object::Array(vec![name("ASCII85Decode"), name("FlateDecode")]),
        Some(Object::Array(vec![Object::Integer(1), Object::Null])),
    ))
    .unwrap();
    assert!(chain.iter().all(|(_, p)| p.is_none()));
}

// ---- Tests for extract_ccitt_params ----

#[test]
fn test_extract_ccitt_params_none() {
    // Table 11: no /DecodeParms is every default.
    let result = extract_ccitt_params(None).unwrap();
    assert_eq!((result.k, result.columns), (0, 1728));
}

#[test]
fn test_extract_ccitt_params_defaults() {
    let dict = Object::Dictionary(HashMap::new());
    let result = extract_ccitt_params(Some(&dict)).unwrap();
    assert_eq!(result.k, 0); // ISO 32000-1 Table 11 default: Group 3, 1-D
    assert_eq!(result.columns, 1728);
    assert!(result.rows.is_none());
    assert!(!result.black_is_1);
    assert!(!result.end_of_line);
    assert!(!result.encoded_byte_align);
    assert!(result.end_of_block);
}

#[test]
fn test_extract_ccitt_params_custom_values() {
    let mut d = HashMap::new();
    d.insert("K".to_string(), Object::Integer(0));
    d.insert("Columns".to_string(), Object::Integer(1728));
    d.insert("Rows".to_string(), Object::Integer(2376));
    d.insert("BlackIs1".to_string(), Object::Boolean(true));
    d.insert("EndOfLine".to_string(), Object::Boolean(true));
    d.insert("EncodedByteAlign".to_string(), Object::Boolean(true));
    d.insert("EndOfBlock".to_string(), Object::Boolean(false));
    let dict = Object::Dictionary(d);
    let result = extract_ccitt_params(Some(&dict)).unwrap();
    assert_eq!(result.k, 0);
    assert_eq!(result.columns, 1728);
    assert_eq!(result.rows, Some(2376));
    assert!(result.black_is_1);
    assert!(result.end_of_line);
    assert!(result.encoded_byte_align);
    assert!(!result.end_of_block);
}

/// Table 11: `/Rows 0` means the height is not predetermined, as an
/// absent `/Rows` does; it is not an error.
#[test]
fn test_ccitt_rows_zero_is_not_predetermined() {
    let d = HashMap::from([
        ("K".to_string(), Object::Integer(-1)),
        ("Columns".to_string(), Object::Integer(8)),
        ("Rows".to_string(), Object::Integer(0)),
    ]);
    assert!(validate_ccitt_dimension(Some(&d), "Rows", 1, "image").is_ok());
    let result = extract_ccitt_params(Some(&Object::Dictionary(d))).unwrap();
    assert_eq!(result.rows, None);
}

#[test]
fn test_extract_ccitt_params_invalid_type() {
    // A /DecodeParms that is not a dictionary gives no parameters, so
    // each takes its Table 11 default.
    let obj = Object::Integer(42);
    let result = extract_ccitt_params(Some(&obj)).unwrap();
    assert_eq!((result.k, result.columns), (0, 1728));
}

#[test]
fn test_extract_ccitt_params_from_array() {
    let mut d = HashMap::new();
    d.insert("K".to_string(), Object::Integer(-1));
    d.insert("Columns".to_string(), Object::Integer(612));
    let dict = Object::Dictionary(d);
    let arr = Object::Array(vec![dict]);
    let result = extract_ccitt_params(Some(&arr)).unwrap();
    assert_eq!(result.k, -1);
    assert_eq!(result.columns, 612);
}

// ---- Tests for extract_ccitt_params_with_width ----

#[test]
fn test_extract_ccitt_params_with_width_override() {
    // Width override should be used when Columns is absent
    let dict = Object::Dictionary(HashMap::new());
    let result = extract_ccitt_params_with_width(Some(&dict), Some(2550)).unwrap();
    assert_eq!(result.columns, 2550);
}

#[test]
fn test_extract_ccitt_params_with_width_columns_takes_precedence() {
    // Columns in dictionary should take precedence over image_width
    let mut d = HashMap::new();
    d.insert("Columns".to_string(), Object::Integer(1000));
    let dict = Object::Dictionary(d);
    let result = extract_ccitt_params_with_width(Some(&dict), Some(2550)).unwrap();
    assert_eq!(result.columns, 1000);
}

/// Table 11: no /DecodeParms means every default, with the image's
/// width as /Columns.
#[test]
fn test_extract_ccitt_params_with_width_none_params() {
    let result = extract_ccitt_params_with_width(None, Some(200)).unwrap();
    assert_eq!(result.k, 0);
    assert_eq!(result.columns, 200);
    assert_eq!(result.rows, None);
    assert!(!result.black_is_1 && !result.end_of_line && !result.encoded_byte_align);
    assert!(result.end_of_block);
}

/// Table 11: /Columns defaults to 1728 when nothing else gives it.
#[test]
fn test_extract_ccitt_params_with_width_no_override_no_columns() {
    let dict = Object::Dictionary(HashMap::new());
    let result = extract_ccitt_params_with_width(Some(&dict), None).unwrap();
    assert_eq!(result.columns, 1728);
    assert_eq!(
        extract_ccitt_params_with_width(Some(&Object::Null), None)
            .unwrap()
            .columns,
        1728
    );
}

// ---- Tests for decode_stream_data_with_decryption ----

#[test]
fn test_decode_stream_with_decryption_no_decrypt() {
    let mut dict = HashMap::new();
    dict.insert("Length".to_string(), Object::Integer(5));
    let obj = Object::Stream {
        dict,
        data: bytes::Bytes::from_static(b"Hello"),
    };
    let decoded = obj.decode_stream_data_with_decryption(None, 0, 0).unwrap();
    assert_eq!(decoded, b"Hello");
}

#[test]
fn test_decode_stream_with_decryption_fn() {
    let mut dict = HashMap::new();
    dict.insert("Length".to_string(), Object::Integer(5));
    let obj = Object::Stream {
        dict,
        data: bytes::Bytes::from_static(b"Hello"),
    };
    // Simple identity "decryption" function
    let decrypt_fn = |data: &[u8]| -> Result<Vec<u8>> { Ok(data.to_vec()) };
    let decoded = obj
        .decode_stream_data_with_decryption(Some(&decrypt_fn), 1, 0)
        .unwrap();
    assert_eq!(decoded, b"Hello");
}

#[test]
fn test_decode_stream_with_decryption_fn_that_transforms() {
    let mut dict = HashMap::new();
    dict.insert("Length".to_string(), Object::Integer(5));
    let obj = Object::Stream {
        dict,
        data: bytes::Bytes::from_static(b"\x01\x02\x03"),
    };
    // "Decryption" that XOR-s with 0xFF
    let decrypt_fn =
        |data: &[u8]| -> Result<Vec<u8>> { Ok(data.iter().map(|b| b ^ 0xFF).collect()) };
    let decoded = obj
        .decode_stream_data_with_decryption(Some(&decrypt_fn), 1, 0)
        .unwrap();
    assert_eq!(decoded, vec![0xFE, 0xFD, 0xFC]);
}

#[test]
fn test_decode_stream_with_decryption_fn_error() {
    let mut dict = HashMap::new();
    dict.insert("Length".to_string(), Object::Integer(5));
    let obj = Object::Stream {
        dict,
        data: bytes::Bytes::from_static(b"Hello"),
    };
    let decrypt_fn =
        |_data: &[u8]| -> Result<Vec<u8>> { Err(Error::InvalidPdf("decrypt fail".into())) };
    let result = obj.decode_stream_data_with_decryption(Some(&decrypt_fn), 1, 0);
    assert!(result.is_err());
}

#[test]
fn test_decode_stream_not_a_stream_with_decryption() {
    let obj = Object::Name("NotAStream".to_string());
    let result = obj.decode_stream_data_with_decryption(None, 0, 0);
    assert!(result.is_err());
    if let Err(Error::InvalidObjectType { expected, found }) = result {
        assert_eq!(expected, "Stream");
        assert_eq!(found, "Name");
    } else {
        panic!("Expected InvalidObjectType error");
    }
}

/// Stream data must be returned verbatim. The parser already
/// consumes the single EOL that follows the `stream` keyword per
/// ISO 32000-1:2008 §7.3.8.1, so `decode_stream_data` must not
/// further strip leading CR/LF bytes — that would corrupt binary
/// streams whose first byte is legitimately 0x0A or 0x0D.
#[test]
fn test_decode_stream_preserves_leading_cr_lf() {
    let mut dict = HashMap::new();
    dict.insert("Length".to_string(), Object::Integer(7));
    let obj = Object::Stream {
        dict,
        data: bytes::Bytes::from_static(b"\r\nHello"),
    };
    let decoded = obj.decode_stream_data().unwrap();
    assert_eq!(decoded, b"\r\nHello");
}

#[test]
fn test_decode_dictionary_as_stream_empty() {
    let dict = HashMap::new();
    let obj = Object::Dictionary(dict);
    let decoded = obj.decode_stream_data().unwrap();
    assert!(decoded.is_empty());
}

#[test]
fn test_decode_stream_with_decode_params() {
    // Test stream with ASCIIHexDecode and DecodeParms (params should be ignored for ASCIIHex)
    let mut dict = HashMap::new();
    dict.insert("Filter".to_string(), Object::Name("ASCIIHexDecode".to_string()));
    let mut decode_params = HashMap::new();
    decode_params.insert("Predictor".to_string(), Object::Integer(1));
    dict.insert("DecodeParms".to_string(), Object::Dictionary(decode_params));
    let obj = Object::Stream {
        dict,
        data: bytes::Bytes::from_static(b"48656C6C6F"),
    };
    let decoded = obj.decode_stream_data().unwrap();
    assert_eq!(decoded, b"Hello");
}

// ---- Tests for Object equality ----

#[test]
fn test_object_equality() {
    assert_eq!(Object::Null, Object::Null);
    assert_eq!(Object::Boolean(true), Object::Boolean(true));
    assert_ne!(Object::Boolean(true), Object::Boolean(false));
    assert_eq!(Object::Integer(42), Object::Integer(42));
    assert_ne!(Object::Integer(42), Object::Integer(43));
    assert_eq!(Object::String(b"abc".to_vec()), Object::String(b"abc".to_vec()));
    assert_ne!(Object::String(b"abc".to_vec()), Object::String(b"def".to_vec()));
    assert_ne!(Object::Null, Object::Integer(0));
}

// ---- Tests for Object::Boolean values ----

#[test]
fn test_as_bool_false() {
    assert_eq!(Object::Boolean(false).as_bool(), Some(false));
}

// ---- Tests for as_dict on Stream ----

#[test]
fn test_as_dict_on_stream_returns_stream_dict() {
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("XObject".to_string()));
    dict.insert("Subtype".to_string(), Object::Name("Image".to_string()));
    let obj = Object::Stream {
        dict: dict.clone(),
        data: bytes::Bytes::from_static(b"image data"),
    };
    let result_dict = obj.as_dict().unwrap();
    assert_eq!(result_dict.len(), 2);
    assert_eq!(result_dict.get("Type").unwrap().as_name(), Some("XObject"));
    assert_eq!(result_dict.get("Subtype").unwrap().as_name(), Some("Image"));
}

// ---- Tests for encode_pdf_text_string / Object::text_string ----

#[test]
fn test_encode_pdf_text_string_ascii_unchanged() {
    let bytes = encode_pdf_text_string("Hello, world!");
    assert_eq!(bytes, b"Hello, world!");
}

#[test]
fn test_encode_pdf_text_string_latin1_direct_byte() {
    // é = U+00E9 → byte 0xE9 in PDFDocEncoding (same as Latin-1)
    let bytes = encode_pdf_text_string("é");
    assert_eq!(bytes, vec![0xE9_u8]);
}

#[test]
fn test_encode_pdf_text_string_portuguese_accents() {
    // "Lógico" from an earlier report
    let bytes = encode_pdf_text_string("Lógico");
    // L=0x4C  ó=0xF3  g=0x67  i=0x69  c=0x63  o=0x6F
    assert_eq!(bytes, vec![0x4C, 0xF3, 0x67, 0x69, 0x63, 0x6F]);
}

#[test]
fn test_encode_pdf_text_string_all_latin1_supplement() {
    // Every character U+00A1–U+00FF but U+00AD has the same code in
    // PDFDocEncoding (Annex D.2) and is written as that one byte.
    for cp in (0xA1_u8..=0xFF).filter(|&cp| cp != 0xAD) {
        let ch = char::from(cp);
        let s: String = ch.into();
        let bytes = encode_pdf_text_string(&s);
        assert_eq!(bytes, vec![cp], "failed for U+{:04X}", cp);
    }
}

#[test]
fn test_encode_pdf_text_string_cjk_uses_utf16be_with_bom() {
    // 中 = U+4E2D
    let bytes = encode_pdf_text_string("中");
    // BOM 0xFE 0xFF, then U+4E2D as big-endian: 0x4E 0x2D
    assert_eq!(bytes, vec![0xFE, 0xFF, 0x4E, 0x2D]);
}

#[test]
fn test_encode_pdf_text_string_mixed_triggers_utf16be() {
    // If any char is above U+00FF the whole string goes UTF-16BE
    let bytes = encode_pdf_text_string("aé中");
    assert_eq!(&bytes[..2], &[0xFE, 0xFF], "must start with BOM");
    // a=0x0061, é=0x00E9, 中=0x4E2D
    let expected = vec![0xFE, 0xFF, 0x00, 0x61, 0x00, 0xE9, 0x4E, 0x2D];
    assert_eq!(bytes, expected);
}

#[test]
fn test_encode_pdf_text_string_supplementary_plane_surrogate_pair() {
    // 𝄞 (MUSICAL SYMBOL G CLEF) = U+1D11E, encoded in UTF-16 as surrogate pair
    let bytes = encode_pdf_text_string("𝄞");
    assert_eq!(&bytes[..2], &[0xFE, 0xFF], "must start with BOM");
    // UTF-16BE surrogate pair for U+1D11E: 0xD834 0xDD1E
    assert_eq!(bytes, vec![0xFE, 0xFF, 0xD8, 0x34, 0xDD, 0x1E]);
}

#[test]
fn test_object_text_string_accepts_str() {
    match Object::text_string("hello") {
        Object::String(b) => assert_eq!(b, b"hello"),
        _ => panic!("expected String"),
    }
}

#[test]
fn test_object_text_string_accepts_owned_string() {
    let s = String::from("Ångström");
    match Object::text_string(s) {
        Object::String(b) => {
            // Å=0xC5  n=0x6E  g=0x67  s=0x73  t=0x74  r=0x72  ö=0xF6  m=0x6D
            assert_eq!(b, vec![0xC5, 0x6E, 0x67, 0x73, 0x74, 0x72, 0xF6, 0x6D]);
        },
        _ => panic!("expected String"),
    }
}

#[test]
fn test_object_text_string_empty() {
    match Object::text_string("") {
        Object::String(b) => assert!(b.is_empty()),
        _ => panic!("expected String"),
    }
}

/// A filter and its parameters take only what they can hold from where they refer to: each
/// filter has a copy of its own.
#[test]
fn test_what_is_no_filter_parameter_is_not_put_in_place() {
    let at = |id| Object::Reference(ObjectRef::new(id, 0));
    let dictionary = |entries: &[(&str, Object)]| {
        let entries = entries
            .iter()
            .map(|(key, value)| (key.to_string(), value.clone()));
        Object::Dictionary(entries.collect())
    };
    let string = || Object::String(b"long".to_vec());
    let stated = dictionary(&[
        ("Predictor", at(6)),
        ("Columns", at(7)),
        ("K", string()),
        ("JBIG2Globals", at(8)),
        ("Other", Object::Integer(1)),
    ]);
    let stream = Object::Stream {
        dict: HashMap::from([
            ("Filter".to_string(), at(4)),
            ("DecodeParms".to_string(), at(5)),
            ("Other".to_string(), at(6)),
        ]),
        data: bytes::Bytes::new(),
    };
    let held = |at: ObjectRef| {
        Some(std::sync::Arc::new(match at.id {
            4 => Object::Array(vec![Object::Name("FlateDecode".to_string()), string()]),
            5 => Object::Array(vec![stated.clone(), Object::Reference(ObjectRef::new(9, 0))]),
            6 => Object::Integer(12),
            9 => Object::Null,
            _ => string(),
        }))
    };
    let in_place = with_filters_in_place(&stream, &mut { held });
    let parameters = dictionary(&[
        ("Predictor", Object::Integer(12)),
        ("Columns", at(7)),
        ("JBIG2Globals", at(8)),
    ]);
    let expected = HashMap::from([
        (
            "Filter".to_string(),
            Object::Array(vec![Object::Name("FlateDecode".to_string()), string()]),
        ),
        ("DecodeParms".to_string(), Object::Array(vec![parameters, Object::Null])),
        ("Other".to_string(), at(6)),
    ]);
    assert_eq!(in_place.as_dict(), Some(&expected));
}
