use super::*;

#[test]
fn level_codes_are_frozen_and_round_trip() {
    // The C ABI / every binding depends on these exact values.
    assert_eq!(PadesLevel::BB.code(), 0);
    assert_eq!(PadesLevel::BT.code(), 1);
    assert_eq!(PadesLevel::BLt.code(), 2);
    assert_eq!(PadesLevel::BLta.code(), 3);
    for lvl in [
        PadesLevel::BB,
        PadesLevel::BT,
        PadesLevel::BLt,
        PadesLevel::BLta,
    ] {
        assert_eq!(PadesLevel::from_code(lvl.code()), Some(lvl));
    }
    assert_eq!(PadesLevel::from_code(4), None);
    assert_eq!(PadesLevel::from_code(-1), None);
}

#[test]
fn level_ordering_is_superset_chain() {
    assert!(PadesLevel::BB < PadesLevel::BT);
    assert!(PadesLevel::BT < PadesLevel::BLt);
    assert!(PadesLevel::BLt < PadesLevel::BLta);
}

#[test]
fn revocation_material_is_empty() {
    assert!(RevocationMaterial::default().is_empty());
    let m = RevocationMaterial {
        certificates: vec![vec![0x30, 0x82]],
        ..RevocationMaterial::default()
    };
    assert!(!m.is_empty());
}

#[test]
fn dss_empty_and_vri_lookup() {
    let mut dss = DocumentSecurityStore::default();
    assert!(dss.is_empty());
    assert!(dss.vri_for("ABCD").is_none());
    dss.vri.push(VriEntry {
        signature_digest: "ABCD1234".to_string(),
        ..VriEntry::default()
    });
    assert!(!dss.is_empty());
    assert_eq!(dss.vri_for("ABCD1234").map(|e| e.signature_digest.as_str()), Some("ABCD1234"));
    assert!(dss.vri_for("nope").is_none());
}
