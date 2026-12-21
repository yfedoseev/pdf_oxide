use super::*;

#[test]
fn rejects_non_cms_bytes() {
    let err = extract_signer_certificate_der(b"not a CMS blob").unwrap_err();
    assert!(matches!(err, Error::InvalidPdf(_)), "got {err:?}");
}

#[test]
fn rejects_empty_bytes() {
    let err = extract_signer_certificate_der(&[]).unwrap_err();
    assert!(matches!(err, Error::InvalidPdf(_)), "got {err:?}");
}
