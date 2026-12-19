//! The signature API's public items are written in this crate's own types
//! and std's. A third-party crypto crate's type in a public signature would
//! make that crate's version part of ours. The scan reads the declaration
//! lines of `pub` items (crate-visible ones are not public).

use std::path::Path;

const FOREIGN: [&str; 4] = ["rsa::", "cms::", "x509_parser::", "der::"];

fn is_public_declaration(line: &str) -> bool {
    let t = line.trim_start();
    if !t.starts_with("pub ") {
        return false;
    }
    // Re-exports are left out: they name this crate's own `cms` module.
    // `pub(crate)` and `pub(super)` do not start with "pub ", so only the
    // fully public forms remain.
    [
        "pub fn",
        "pub struct",
        "pub enum",
        "pub type",
        "pub const",
        "pub static",
    ]
    .iter()
    .any(|k| t.starts_with(k))
        || (line.starts_with("    pub ") && t.contains(':'))
}

fn scan(dir: &Path, hits: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).expect("read dir") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            scan(&path, hits);
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("read");
        let mut in_tests = false;
        for (i, line) in text.lines().enumerate() {
            if line.trim() == "mod tests {" {
                in_tests = true;
            }
            if in_tests || line.trim_start().starts_with("//") {
                continue;
            }
            if is_public_declaration(line) && FOREIGN.iter().any(|f| line.contains(f)) {
                hits.push(format!("{}:{}: {}", path.display(), i + 1, line.trim()));
            }
        }
    }
}

#[test]
fn test_public_signature_items_name_no_third_party_crypto_types() {
    let mut hits = Vec::new();
    scan(Path::new("src/signatures"), &mut hits);
    assert!(hits.is_empty(), "third-party types in public items:\n{}", hits.join("\n"));
}

/// The scan itself: it flags a public declaration and ignores a crate-visible one.
#[test]
fn test_the_scan_flags_public_declarations_only() {
    assert!(is_public_declaration("pub fn key() -> rsa::RsaPrivateKey {"));
    assert!(!is_public_declaration("pub(crate) fn key() -> rsa::RsaPrivateKey {"));
    assert!(!is_public_declaration("fn key() -> rsa::RsaPrivateKey {"));
}
