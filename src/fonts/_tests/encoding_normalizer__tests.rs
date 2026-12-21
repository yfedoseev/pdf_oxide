use super::*;
use std::collections::HashMap;

#[test]
fn test_custom_encoding_normalization() {
    // Create custom encoding with /Differences [0x64 /rho]
    let mut mappings = HashMap::new();
    mappings.insert(0x64, 'ρ'); // Greek rho at position 0x64

    let encoding = Encoding::Custom(mappings);
    let normalizer = EncodingNormalizer::new(encoding, "CustomFont".to_string());

    // Code 0x64 should normalize to Greek rho (U+03C1)
    let normalized = normalizer.normalize(0x64);
    assert_eq!(normalized, 0x03C1, "0x64 should normalize to Greek rho");
}

#[test]
fn test_custom_encoding_no_mapping() {
    // Create custom encoding with only 0x64 mapped
    let mut mappings = HashMap::new();
    mappings.insert(0x64, 'ρ');

    let encoding = Encoding::Custom(mappings);
    let normalizer = EncodingNormalizer::new(encoding, "CustomFont".to_string());

    // Code 0x65 has no mapping - should return raw code
    let normalized = normalizer.normalize(0x65);
    assert_eq!(normalized, 0x65, "Unmapped code should return raw value");
}

#[test]
fn test_standard_encoding_passthrough() {
    // Standard encoding should pass through (for now)
    let encoding = Encoding::Standard("WinAnsiEncoding".to_string());
    let normalizer = EncodingNormalizer::new(encoding, "Helvetica".to_string());

    let normalized = normalizer.normalize(0x41); // 'A'
    assert_eq!(normalized, 0x41, "Standard encoding passes through");
}

#[test]
fn test_identity_encoding() {
    // Identity encoding should pass through as-is
    let encoding = Encoding::Identity;
    let normalizer = EncodingNormalizer::new(encoding, "CIDFont".to_string());

    let normalized = normalizer.normalize(0x80);
    assert_eq!(normalized, 0x80, "Identity encoding passes through");
}

#[test]
fn test_encoding_type_custom() {
    let encoding = Encoding::Custom(HashMap::new());
    let normalizer = EncodingNormalizer::new(encoding, "Test".to_string());

    assert_eq!(normalizer.encoding_type(), "Custom");
}

#[test]
fn test_encoding_type_standard() {
    let encoding = Encoding::Standard("WinAnsiEncoding".to_string());
    let normalizer = EncodingNormalizer::new(encoding, "Test".to_string());

    assert_eq!(normalizer.encoding_type(), "Standard(WinAnsiEncoding)");
}

#[test]
fn test_encoding_type_identity() {
    let encoding = Encoding::Identity;
    let normalizer = EncodingNormalizer::new(encoding, "Test".to_string());

    assert_eq!(normalizer.encoding_type(), "Identity");
}
