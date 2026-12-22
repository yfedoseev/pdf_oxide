use super::*;

fn deflate(data: &[u8]) -> Vec<u8> {
    use std::io::Write;
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    e.write_all(data).unwrap();
    e.finish().unwrap()
}

/// `n` bytes no deflate can shrink (xorshift output has no repeats to
/// find), so every layer is as large as the one it expands into.
fn incompressible(n: usize) -> Vec<u8> {
    let mut state: u32 = 0x9E37_79B9;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 24) as u8
        })
        .collect()
}

/// `data` deflated `layers` times, and the chain that undoes it.
fn flate_layers(data: &[u8], layers: usize) -> (Vec<u8>, Vec<(String, Option<DecodeParams>)>) {
    let mut out = data.to_vec();
    for _ in 0..layers {
        out = deflate(&out);
    }
    (
        out,
        (0..layers)
            .map(|_| ("FlateDecode".to_string(), None))
            .collect(),
    )
}

/// A chain's intermediate layers share one budget: layers that each stay
/// under it but together exceed it fail loudly, rather than decode on.
/// Three layers of 64 KiB have two intermediate layers, 128 KiB in all,
/// over a 100 KiB budget.
#[test]
fn test_a_filter_chain_shares_one_budget_for_its_intermediate_layers() {
    let (data, chain) = flate_layers(&incompressible(65536), 3);
    let err = decode_chain_within(&data, &chain, &[], 100 * 1024)
        .expect_err("two intermediate layers of 64 KiB exceed a 100 KiB budget");
    assert!(format!("{err}").contains("budget"), "the error names the budget: {err}");
    let ok = decode_chain_within(&data, &chain, &[], 1 << 20).expect("well within budget");
    assert_eq!(ok.len(), 65536);
}

/// The output of a chain keeps the whole limit, as a single filter's
/// does: an encoded layer and the output it decodes to may together
/// exceed the limit. Two layers of 64 KiB, one intermediate, decode under
/// a 100 KiB budget.
#[test]
fn test_a_chain_output_keeps_the_whole_limit_beside_its_encoded_layer() {
    let (data, chain) = flate_layers(&incompressible(65536), 2);
    let out =
        decode_chain_within(&data, &chain, &[], 100 * 1024).expect("one 64 KiB intermediate layer");
    assert_eq!(out.len(), 65536);
}

/// The public decode functions run the same chain: its length cap holds
/// for each of them.
#[test]
fn test_every_public_decode_function_refuses_an_over_long_chain() {
    let filters: Vec<String> = (0..=MAX_FILTER_CHAIN)
        .map(|_| "FlateDecode".to_string())
        .collect();
    let data = deflate(b"x");
    for (what, r) in [
        ("decode_stream", decode_stream(&data, &filters)),
        ("decode_stream_with_params", decode_stream_with_params(&data, &filters, None)),
        (
            "decode_stream_with_options",
            decode_stream_with_options(&data, &filters, None, None),
        ),
    ] {
        let err = r.expect_err(what);
        assert!(format!("{err}").contains("longer than"), "{what}: {err}");
    }
}

/// A chain of more filters than the cap is refused before any is run;
/// one at the cap decodes. Hex-encoding a byte 17 times and naming
/// `ASCIIHexDecode` 17 times gives a chain every filter of which is valid.
#[test]
fn test_a_filter_chain_longer_than_the_cap_is_refused() {
    let hex = |d: &[u8]| -> Vec<u8> {
        let mut out: Vec<u8> = d
            .iter()
            .flat_map(|b| format!("{b:02X}").into_bytes())
            .collect();
        out.push(b'>');
        out
    };
    let mut data = b"x".to_vec();
    for _ in 0..17 {
        data = hex(&data);
    }
    let chain = |n: usize| -> Vec<(String, Option<DecodeParams>)> {
        (0..n)
            .map(|_| ("ASCIIHexDecode".to_string(), None))
            .collect()
    };
    let err = decode_chain_within(&data, &chain(17), &[], 1 << 30)
        .expect_err("17 filters exceed the cap of 16");
    assert!(format!("{err}").contains("filters"), "the error names the chain length: {err}");
    let mut sixteen = b"x".to_vec();
    for _ in 0..16 {
        sixteen = hex(&sixteen);
    }
    assert_eq!(decode_chain_within(&sixteen, &chain(16), &[], 1 << 30).unwrap(), b"x");
}

/// A single filter keeps its own limit as before: the chain budget only
/// adds a bound on the whole.
#[test]
fn test_one_filter_within_the_budget_decodes_as_before() {
    let data = vec![b'x'; 50_000];
    let chain = vec![("FlateDecode".to_string(), None)];
    let out = decode_chain_within(&deflate(&data), &chain, &[], 1 << 20).unwrap();
    assert_eq!(out, data);
}

#[test]
fn test_decode_stream_no_filters() {
    let data = b"Hello, World!";
    let result = decode_stream(data, &[]).unwrap();
    assert_eq!(result, data);
}

#[test]
fn test_decode_stream_unsupported_filter() {
    let data = b"test";
    let filters = vec!["UnsupportedFilter".to_string()];
    let result = decode_stream(data, &filters);
    assert!(result.is_err());
    match result {
        Err(crate::error::Error::UnsupportedFilter(name)) => {
            assert_eq!(name, "UnsupportedFilter");
        },
        _ => panic!("Expected UnsupportedFilter error"),
    }
}

#[test]
fn test_decode_stream_pipeline() {
    // Test with ASCIIHexDecode
    let data = b"48656C6C6F"; // "Hello" in hex
    let filters = vec!["ASCIIHexDecode".to_string()];
    let result = decode_stream(data, &filters).unwrap();
    assert_eq!(result, b"Hello");
}

#[test]
fn test_normalize_filter_abbreviations() {
    assert_eq!(normalize_filter_name("A85").unwrap(), "ASCII85Decode");
    assert_eq!(normalize_filter_name("AHx").unwrap(), "ASCIIHexDecode");
    assert_eq!(normalize_filter_name("LZW").unwrap(), "LZWDecode");
    assert_eq!(normalize_filter_name("Fl").unwrap(), "FlateDecode");
    assert_eq!(normalize_filter_name("RL").unwrap(), "RunLengthDecode");
    assert_eq!(normalize_filter_name("CCF").unwrap(), "CCITTFaxDecode");
    assert_eq!(normalize_filter_name("DCT").unwrap(), "DCTDecode");
}

#[test]
fn test_normalize_filter_case_insensitive() {
    assert_eq!(normalize_filter_name("Flatedecode").unwrap(), "FlateDecode");
    assert_eq!(normalize_filter_name("FLATEDECODE").unwrap(), "FlateDecode");
    assert_eq!(normalize_filter_name("flatedecode").unwrap(), "FlateDecode");
    assert_eq!(normalize_filter_name("ascii85decode").unwrap(), "ASCII85Decode");
    assert_eq!(normalize_filter_name("ASCIIHEXDECODE").unwrap(), "ASCIIHexDecode");
}

#[test]
fn test_normalize_filter_unknown() {
    let result = normalize_filter_name("BogusFilter");
    assert!(result.is_err());
    match result {
        Err(crate::error::Error::UnsupportedFilter(name)) => {
            assert_eq!(name, "BogusFilter");
        },
        _ => panic!("Expected UnsupportedFilter error"),
    }
}

#[test]
fn test_decode_stream_with_abbreviation() {
    let data = b"48656C6C6F"; // "Hello" in hex
    let filters = vec!["AHx".to_string()];
    let result = decode_stream(data, &filters).unwrap();
    assert_eq!(result, b"Hello");
}
