//! CCITT streams are decoded by the crate's own decoder; the external one is
//! a test oracle only.
//!
//! ISO 32000-1:2008 §7.4.6 defines CCITTFaxDecode. A stream the crate's
//! decoder declined went to an external crate, a second decoder on the
//! untrusted-input path, used for one leniency: a stream that begins with
//! zero bytes before its first code. That leniency is the crate's own now,
//! and the external crate stays among the development dependencies.

use pdf_oxide::object::Object;

/// The `[section]` of a Cargo manifest each line belongs to.
fn sections(manifest: &str) -> Vec<(String, String)> {
    let mut section = String::new();
    manifest
        .lines()
        .filter_map(|line| {
            let t = line.trim();
            if t.starts_with('[') {
                section = t.to_string();
                return None;
            }
            Some((section.clone(), t.to_string()))
        })
        .collect()
}

#[test]
fn test_the_external_ccitt_decoder_is_a_development_dependency_only() {
    let manifest =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).unwrap();
    let declared: Vec<String> = sections(&manifest)
        .into_iter()
        .filter(|(_, line)| line.starts_with("fax ") || line.starts_with("fax="))
        .map(|(section, _)| section)
        .collect();
    assert_eq!(declared, ["[dev-dependencies]"], "fax is declared in {declared:?}");
}

#[test]
fn test_a_stream_with_leading_zero_bytes_decodes() {
    // Group 4, two all-white rows of 8 (V0 twice, "11"), after two zero
    // bytes no code begins with.
    let params = Object::Dictionary(
        [
            ("K".to_string(), Object::Integer(-1)),
            ("Columns".to_string(), Object::Integer(8)),
            ("Rows".to_string(), Object::Integer(2)),
        ]
        .into_iter()
        .collect(),
    );
    let stream = Object::Stream {
        dict: [
            ("Filter".to_string(), Object::Name("CCITTFaxDecode".to_string())),
            ("DecodeParms".to_string(), params),
        ]
        .into_iter()
        .collect(),
        data: vec![0x00, 0x00, 0xC0].into(),
    };
    // Table 11: with /BlackIs1 false a 1 bit is white.
    assert_eq!(stream.decode_stream_data().unwrap(), vec![0xFF, 0xFF]);
}
