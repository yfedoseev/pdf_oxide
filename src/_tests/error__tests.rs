use super::*;

#[test]
fn test_invalid_header_error() {
    let err = Error::InvalidHeader("NotAPDF".to_string());
    let msg = format!("{}", err);
    assert!(msg.contains("Invalid PDF header"));
    assert!(msg.contains("NotAPDF"));
}

#[test]
fn test_unsupported_version_error() {
    let err = Error::UnsupportedVersion("3.0".to_string());
    let msg = format!("{}", err);
    assert!(msg.contains("Unsupported PDF version"));
    assert!(msg.contains("3.0"));
}

#[test]
fn test_parse_error() {
    let err = Error::ParseError {
        offset: 1234,
        reason: "invalid token".to_string(),
    };
    let msg = format!("{}", err);
    assert!(msg.contains("1234"));
    assert!(msg.contains("invalid token"));
}

#[test]
fn test_object_not_found_error() {
    let err = Error::ObjectNotFound(10, 0);
    let msg = format!("{}", err);
    assert!(msg.contains("10 0 R"));
}

#[test]
fn test_invalid_object_type_error() {
    let err = Error::InvalidObjectType {
        expected: "Dictionary".to_string(),
        found: "Array".to_string(),
    };
    let msg = format!("{}", err);
    assert!(msg.contains("Dictionary"));
    assert!(msg.contains("Array"));
}

#[test]
fn test_error_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Error>();
}

#[test]
fn test_encrypted_pdf_error() {
    let err = Error::EncryptedPdf;
    let msg = format!("{}", err);
    assert!(msg.contains("encrypted"));
    assert!(msg.contains("password"));
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm"))]
#[test]
fn test_each_error_kind_has_its_c_abi_code() {
    assert_eq!(Error::Io(std::io::Error::other("x")).c_abi_code(), 2);
    assert_eq!(Error::InvalidPdf("x".into()).c_abi_code(), 3);
    assert_eq!(Error::UnexpectedEof.c_abi_code(), 3);
    assert_eq!(Error::LayoutAnalysis("x".into()).c_abi_code(), 4);
    assert_eq!(Error::InvalidOperation("x".into()).c_abi_code(), 1);
    assert_eq!(Error::EncryptedPdf.c_abi_code(), 1);
    assert_eq!(Error::Unsupported("x".into()).c_abi_code(), 8);
    assert_eq!(Error::Encode("x".into()).c_abi_code(), 5);
}
