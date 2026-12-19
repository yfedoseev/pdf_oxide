//! Unicode passwords are prepared by the crate's own SASLprep; the external
//! implementation is a test oracle only.
//!
//! ISO 32000-2:2020 §7.6.4.3.3: a revision 5 or 6 password is a UTF-8 string
//! prepared with SASLprep (RFC 4013, a profile of stringprep, RFC 3454)
//! before it is hashed. That preparation sat on the encryption path in an
//! external crate. The crate now prepares passwords itself, from the RFC's
//! tables; the external crate stays among the development dependencies, as
//! the oracle the preparation is checked against.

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
fn test_the_external_saslprep_is_a_development_dependency_only() {
    let manifest =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).unwrap();
    let declared: Vec<String> = sections(&manifest)
        .into_iter()
        .filter(|(_, line)| line.starts_with("stringprep"))
        .map(|(section, _)| section)
        .collect();
    assert_eq!(declared, ["[dev-dependencies]"], "stringprep is declared in {declared:?}");
}
