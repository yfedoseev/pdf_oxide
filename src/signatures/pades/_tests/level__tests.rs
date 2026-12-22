use super::*;
use crate::signatures::pades::VriEntry;

fn sig_with(contents: Option<Vec<u8>>) -> SignatureInfo {
    SignatureInfo {
        signer_name: None,
        signing_time: None,
        reason: None,
        location: None,
        contact_info: None,
        sub_filter: None,
        covers_whole_document: false,
        byte_range: vec![],
        certificate_cn: None,
        certificate_issuer: None,
        valid_from: None,
        valid_to: None,
        contents,
        ..Default::default()
    }
}

#[test]
fn no_contents_is_bb() {
    assert_eq!(classify_pades_level(&sig_with(None), None), PadesLevel::BB);
}

#[test]
fn malformed_cms_is_bb_not_a_panic() {
    let s = sig_with(Some(b"definitely not a CMS blob".to_vec()));
    assert_eq!(classify_pades_level(&s, None), PadesLevel::BB);
    // Even with a DSS present, garbage stays BB (no over-claim).
    let dss = DocumentSecurityStore::default();
    assert_eq!(classify_pades_level(&s, Some(&dss)), PadesLevel::BB);
}

#[test]
fn vri_key_is_uppercase_hex_sha1_of_contents() {
    // SHA-1("") = da39a3ee5e6b4b0d3255bfef95601890afd80709.
    let key = vri_key(b"").expect("provider supports SHA-1");
    assert_eq!(key, "DA39A3EE5E6B4B0D3255BFEF95601890AFD80709");
    // SHA-1("abc") = a9993e364706816aba3e25717850c26c9cd0d89d.
    assert_eq!(vri_key(b"abc").unwrap(), "A9993E364706816ABA3E25717850C26C9CD0D89D");
}

#[test]
fn bt_requires_real_timestamp_attr_not_just_dss() {
    // A bogus CMS never reaches BT, so a DSS/VRI match cannot
    // spuriously upgrade it to B-LT (BT is a hard prerequisite).
    let contents = b"\x30\x03\x02\x01\x00".to_vec(); // trivial DER, not CMS
    let s = sig_with(Some(contents.clone()));
    let mut dss = DocumentSecurityStore::default();
    if let Some(k) = vri_key(&contents) {
        dss.vri.push(VriEntry {
            signature_digest: k,
            ..VriEntry::default()
        });
    }
    // No valid B-T attr ⇒ BB even though a VRI entry "matches".
    assert_eq!(classify_pades_level(&s, Some(&dss)), PadesLevel::BB);
}
