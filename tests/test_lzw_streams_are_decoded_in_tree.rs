//! LZW streams are decoded by the crate's own decoder; the external one is a
//! test oracle only.
//!
//! ISO 32000-1:2008 §7.4.4 defines LZWDecode, with /EarlyChange (Table 8)
//! choosing when the code length grows. Every LZW stream in an untrusted file
//! was decoded first by an external crate, whose API takes no early-change
//! choice and no output budget, with the crate's own decoder as a fallback:
//! two decoders on the untrusted-input path, and one dependency more in the
//! supply chain. The crate's decoder is now the only one; the external one
//! stays among the development dependencies, as the oracle the decoder is
//! checked against.

use pdf_oxide::object::Object;

/// The `[section]` of a Cargo manifest a line belongs to, for each line.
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
fn test_the_external_lzw_decoder_is_a_development_dependency_only() {
    let manifest =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).unwrap();
    let declared: Vec<String> = sections(&manifest)
        .into_iter()
        .filter(|(_, line)| line.starts_with("weezl"))
        .map(|(section, _)| section)
        .collect();
    assert_eq!(declared, ["[dev-dependencies]"], "weezl is declared in {declared:?}");
}

#[test]
fn test_an_lzw_stream_crossing_every_code_length_decodes() {
    // Long enough for the table to reach 4,096 entries and be cleared, so
    // the 9-, 10-, 11- and 12-bit code lengths are all read.
    let data: Vec<u8> = (0..20_000u32)
        .flat_map(|i| format!("{} ", i.wrapping_mul(2_654_435_761) % 9973).into_bytes())
        .collect();
    let encoded = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
        .encode(&data)
        .unwrap();
    let stream = Object::Stream {
        dict: [("Filter".to_string(), Object::Name("LZWDecode".to_string()))]
            .into_iter()
            .collect(),
        data: encoded.into(),
    };
    assert_eq!(stream.decode_stream_data().unwrap(), data);
}
