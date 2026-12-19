//! The external JBIG2 and JPEG 2000 decoders are pinned, kept out of the
//! default build, and reached by the fuzzer.
//!
//! The two most complex codecs a PDF can carry (§7.4.7 JBIG2Decode, §7.4.9
//! JPXDecode) are decoded by young, single-author crates that read
//! untrusted bytes. Writing either codec in-tree is not realistic, so the
//! risk is managed instead: an exact version, so no release arrives by a
//! routine update without review; optional features, so a default build
//! carries neither; and the rendering fuzz target built with them.

fn manifest(path: &str) -> String {
    std::fs::read_to_string(format!("{}/{path}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

/// The version requirement on a `name = { version = "…", … }` line.
fn requirement<'a>(manifest: &'a str, name: &str) -> &'a str {
    let line = manifest
        .lines()
        .find(|l| l.trim_start().starts_with(&format!("{name} ")))
        .unwrap_or_else(|| panic!("{name} is declared"));
    let after = &line[line.find("version = \"").expect("a version") + 11..];
    &after[..after.find('"').unwrap()]
}

#[test]
fn test_the_codec_decoders_are_pinned_to_one_version() {
    let m = manifest("Cargo.toml");
    for name in ["hayro-jbig2", "hayro-jpeg2000"] {
        let req = requirement(&m, name);
        assert!(req.starts_with('='), "{name} is required as {req:?}, not an exact version");
    }
}

#[test]
fn test_the_codec_decoders_are_not_in_the_default_build() {
    let m = manifest("Cargo.toml");
    let default = m
        .lines()
        .find(|l| l.trim_start().starts_with("default = "))
        .expect("a default feature set");
    for feature in ["rendering", "jpeg2000"] {
        assert!(!default.contains(&format!("\"{feature}\"")), "{default}");
    }
}

#[test]
fn test_the_fuzzer_is_built_with_the_codec_decoders() {
    let fuzz = manifest("fuzz/Cargo.toml");
    let features = fuzz
        .lines()
        .find(|l| l.trim_start().starts_with("features = "))
        .expect("the fuzz crate names its features");
    assert!(features.contains("\"rendering\""), "{features}");
}
