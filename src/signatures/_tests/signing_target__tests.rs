use super::*;

#[test]
fn test_a_required_flag_is_read_from_its_bit_position() {
    // Table 234: bit 1 is Filter ... bit 7 is DigestMethod.
    assert!(required(0b1, 1));
    assert!(!required(0b1, 2));
    assert!(required(0b100_0000, 7));
    assert!(!required(0, 4));
}

#[test]
fn test_digest_methods_are_named_as_the_seed_dictionary_names_them() {
    use super::super::types::DigestAlgorithm::*;
    assert_eq!(digest_method_name(Sha1), "SHA1");
    assert_eq!(digest_method_name(Sha256), "SHA256");
    assert_eq!(digest_method_name(Sha384), "SHA384");
    assert_eq!(digest_method_name(Sha512), "SHA512");
}
