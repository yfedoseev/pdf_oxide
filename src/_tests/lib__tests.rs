use super::*;

#[test]
fn test_version() {
    // VERSION is populated from CARGO_PKG_VERSION at compile time
    assert!(VERSION.starts_with("0."));
}

#[test]
fn test_name() {
    assert_eq!(NAME, "pdf_oxide");
}
