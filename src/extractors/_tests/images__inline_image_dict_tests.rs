use super::*;
use crate::object::Object;
use std::collections::HashMap;

fn dict(pairs: &[(&str, Object)]) -> HashMap<String, Object> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect()
}

/// The decoder requires `/Subtype`, and an inline image never carries one
/// (§8.9.7 - it is implied by `BI`). Without this every inline image was
/// rejected with "XObject missing /Subtype" and silently dropped.
#[test]
fn supplies_the_implied_image_subtype() {
    let out =
        expand_inline_image_dict(dict(&[("W", Object::Integer(26)), ("H", Object::Integer(1))]));
    assert_eq!(out.get("Subtype"), Some(&Object::Name("Image".to_string())));
    assert_eq!(out.get("Width"), Some(&Object::Integer(26)));
    assert_eq!(out.get("Height"), Some(&Object::Integer(1)));
}

/// §8.9.7 Table 94: inline images abbreviate the VALUES too. Expanding only
/// the keys left the decoder looking at a colour space named "RGB".
#[test]
fn expands_abbreviated_colour_space_and_filter_values() {
    let out = expand_inline_image_dict(dict(&[
        ("CS", Object::Name("RGB".to_string())),
        ("F", Object::Name("Fl".to_string())),
    ]));
    assert_eq!(out.get("ColorSpace"), Some(&Object::Name("DeviceRGB".to_string())));
    assert_eq!(out.get("Filter"), Some(&Object::Name("FlateDecode".to_string())));
}

#[test]
fn expands_every_table_92_abbreviation() {
    for (abbr, full) in [
        ("G", "DeviceGray"),
        ("RGB", "DeviceRGB"),
        ("CMYK", "DeviceCMYK"),
        ("I", "Indexed"),
    ] {
        let out = expand_inline_image_dict(dict(&[("CS", Object::Name(abbr.to_string()))]));
        assert_eq!(
            out.get("ColorSpace"),
            Some(&Object::Name(full.to_string())),
            "colour space /{abbr}"
        );
    }
    for (abbr, full) in [
        ("AHx", "ASCIIHexDecode"),
        ("A85", "ASCII85Decode"),
        ("LZW", "LZWDecode"),
        ("Fl", "FlateDecode"),
        ("RL", "RunLengthDecode"),
        ("CCF", "CCITTFaxDecode"),
        ("DCT", "DCTDecode"),
    ] {
        let out = expand_inline_image_dict(dict(&[("F", Object::Name(abbr.to_string()))]));
        assert_eq!(out.get("Filter"), Some(&Object::Name(full.to_string())), "filter /{abbr}");
    }
}

/// A filter CHAIN, and an indexed space whose base name is itself abbreviated.
#[test]
fn expands_abbreviations_inside_arrays() {
    let out = expand_inline_image_dict(dict(&[
        (
            "F",
            Object::Array(vec![
                Object::Name("A85".to_string()),
                Object::Name("Fl".to_string()),
            ]),
        ),
        (
            "CS",
            Object::Array(vec![
                Object::Name("I".to_string()),
                Object::Name("RGB".to_string()),
                Object::Integer(255),
            ]),
        ),
    ]));
    assert_eq!(
        out.get("Filter"),
        Some(&Object::Array(vec![
            Object::Name("ASCII85Decode".to_string()),
            Object::Name("FlateDecode".to_string()),
        ]))
    );
    assert_eq!(
        out.get("ColorSpace"),
        Some(&Object::Array(vec![
            Object::Name("Indexed".to_string()),
            Object::Name("DeviceRGB".to_string()),
            Object::Integer(255),
        ]))
    );
}

/// A name we do not recognise (a `/Resources /ColorSpace` entry like `/CS0`,
/// or an already-full name) must pass through untouched.
#[test]
fn leaves_unabbreviated_and_named_spaces_alone() {
    let out = expand_inline_image_dict(dict(&[("CS", Object::Name("CS0".to_string()))]));
    assert_eq!(out.get("ColorSpace"), Some(&Object::Name("CS0".to_string())));
    let out = expand_inline_image_dict(dict(&[("CS", Object::Name("DeviceGray".to_string()))]));
    assert_eq!(out.get("ColorSpace"), Some(&Object::Name("DeviceGray".to_string())));
}

/// Both forms of one key in a dictionary assembled by a caller: the
/// abbreviated form wins, and deterministically. Before, the winner was
/// HashMap iteration order — a fresh hash seed per process — and per-page
/// image counts flapped between runs. A dictionary read from a *file* no
/// longer reaches here with both spellings: `content::parser` folds them at
/// parse time, where file order is still known.
#[test]
fn abbreviated_key_beats_its_full_twin() {
    let out = expand_inline_image_dict(dict(&[
        ("F", Object::Name("AHx".to_string())),
        ("Filter", Object::Name("A85".to_string())),
        ("W", Object::Integer(20)),
        ("Width", Object::Integer(999)),
    ]));
    assert_eq!(out.get("Filter"), Some(&Object::Name("ASCIIHexDecode".to_string())));
    assert_eq!(out.get("Width"), Some(&Object::Integer(20)));
}

/// §7.3.9 (`docs/spec/pdf.md:2007`): a null value is "equivalent to omitting
/// the entry entirely".
///
/// This test previously asserted the opposite — it fed `("DP", Null)`
/// alongside a real `/DecodeParms` and pinned the result as `Null`, so the
/// wrong behaviour was the committed contract. A null abbreviation is not a
/// value to prefer; it is an absent entry, and the spelled-out one applies.
#[test]
fn test_null_abbreviated_key_is_treated_as_absent() {
    let out = expand_inline_image_dict(dict(&[
        ("DP", Object::Null),
        ("DecodeParms", Object::Integer(15)),
    ]));
    assert_eq!(
        out.get("DecodeParms"),
        Some(&Object::Integer(15)),
        "a null /DP is an absent entry, so the real /DecodeParms applies"
    );
}

/// The mirror case: a null in the *spelled-out* spelling must not shadow a
/// real abbreviated value either. §7.3.9 does not distinguish the two.
#[test]
fn test_null_full_key_is_also_treated_as_absent() {
    let out = expand_inline_image_dict(dict(&[
        ("DP", Object::Integer(15)),
        ("DecodeParms", Object::Null),
    ]));
    assert_eq!(out.get("DecodeParms"), Some(&Object::Integer(15)));
}

/// Both spellings null means the entry really is absent — it must not come
/// back as a present `Null`, which would leave the decoder reading a value
/// where §7.3.9 says there is none.
#[test]
fn test_key_null_in_both_spellings_is_omitted() {
    let out =
        expand_inline_image_dict(dict(&[("DP", Object::Null), ("DecodeParms", Object::Null)]));
    assert_eq!(out.get("DecodeParms"), None);
}

/// The counter-case for all three: a null with no twin is still dropped
/// rather than carried through, and an ordinary value is untouched.
#[test]
fn test_lone_null_is_dropped_and_a_real_value_survives() {
    let out = expand_inline_image_dict(dict(&[("DP", Object::Null)]));
    assert_eq!(out.get("DecodeParms"), None);

    let out = expand_inline_image_dict(dict(&[("DP", Object::Integer(7))]));
    assert_eq!(out.get("DecodeParms"), Some(&Object::Integer(7)));
}
