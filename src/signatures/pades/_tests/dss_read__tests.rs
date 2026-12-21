use super::*;
use std::collections::HashMap;

fn stream(body: &[u8]) -> Object {
    Object::Stream {
        dict: HashMap::new(),
        data: body.to_vec().into(),
    }
}
fn refr(id: u32) -> Object {
    Object::Reference(ObjectRef { id, gen: 0 })
}
fn dict(pairs: &[(&str, Object)]) -> Object {
    Object::Dictionary(
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect(),
    )
}

#[test]
fn parses_doc_level_material_via_indirect_streams() {
    // objects: 10=cert DER, 11=crl DER, 12=ocsp DER
    let mut objs: HashMap<u32, Object> = HashMap::new();
    objs.insert(10, stream(b"\x30\x82CERT"));
    objs.insert(11, stream(b"\x30\x82CRL"));
    objs.insert(12, stream(b"\x30\x82OCSP"));
    let resolve = |r: ObjectRef| objs.get(&r.id).cloned();

    let dss = dict(&[
        ("Type", Object::Name("DSS".into())),
        ("Certs", Object::Array(vec![refr(10)])),
        ("CRLs", Object::Array(vec![refr(11)])),
        ("OCSPs", Object::Array(vec![refr(12)])),
    ]);
    let s = parse_dss(&dss, &resolve);
    assert_eq!(s.certificates, vec![b"\x30\x82CERT".to_vec()]);
    assert_eq!(s.crls, vec![b"\x30\x82CRL".to_vec()]);
    assert_eq!(s.ocsp_responses, vec![b"\x30\x82OCSP".to_vec()]);
    assert!(s.vri.is_empty());
    assert!(!s.is_empty());
}

#[test]
fn parses_vri_keyed_by_signature_digest() {
    let mut objs: HashMap<u32, Object> = HashMap::new();
    objs.insert(20, stream(b"VRICERT"));
    let resolve = |r: ObjectRef| objs.get(&r.id).cloned();

    let vri = dict(&[
        ("Type", Object::Name("VRI".into())), // must be skipped as a key
        (
            "ABCDEF0123456789",
            dict(&[
                ("Type", Object::Name("VRI".into())),
                ("Cert", Object::Array(vec![refr(20)])),
                ("TU", Object::String(b"D:20260516120000Z".to_vec())),
            ]),
        ),
    ]);
    let dss = dict(&[("Type", Object::Name("DSS".into())), ("VRI", vri)]);
    let s = parse_dss(&dss, &resolve);
    assert_eq!(s.vri.len(), 1, "the /Type key must not become a VRI entry");
    let e = s.vri_for("ABCDEF0123456789").expect("VRI entry by key");
    assert_eq!(e.certificates, vec![b"VRICERT".to_vec()]);
    assert_eq!(e.timestamp.as_deref(), Some("D:20260516120000Z"));
}

#[test]
fn dangling_refs_and_non_streams_are_skipped_not_panic() {
    let resolve = |_r: ObjectRef| None; // every ref dangles
    let dss = dict(&[
        ("Certs", Object::Array(vec![refr(99), Object::Integer(5)])),
        ("OCSPs", Object::Array(vec![refr(98)])),
    ]);
    let s = parse_dss(&dss, &resolve);
    assert!(s.is_empty());
}

#[test]
fn non_dict_dss_is_empty() {
    let resolve = |_r: ObjectRef| None;
    assert!(parse_dss(&Object::Null, &resolve).is_empty());
    assert!(parse_dss(&Object::Integer(7), &resolve).is_empty());
}

#[test]
fn direct_inline_streams_also_work() {
    // /Certs element given directly (not via indirect ref).
    let resolve = |_r: ObjectRef| None;
    let dss = dict(&[("Certs", Object::Array(vec![stream(b"INLINE")]))]);
    let s = parse_dss(&dss, &resolve);
    assert_eq!(s.certificates, vec![b"INLINE".to_vec()]);
}

/// `/VRI` is a dictionary, and a dictionary's entries carry no order
/// (ISO 32000-1:2008 §7.3.7); the entries were pushed in `HashMap`
/// iteration order, so the same DSS listed its VRI differently per
/// parse. They come out by signature digest.
#[test]
fn test_vri_entries_come_out_in_digest_order() {
    let digests = ["C3C3", "A1A1", "D4D4", "B2B2", "E5E5"];
    let parse = || {
        let vri: Vec<(&str, Object)> = digests.iter().map(|d| (*d, dict(&[]))).collect();
        let dss = dict(&[("VRI", dict(&vri))]);
        let resolve = |_: ObjectRef| None;
        parse_dss(&dss, &resolve)
            .vri
            .into_iter()
            .map(|e| e.signature_digest)
            .collect::<Vec<_>>()
    };
    for _ in 0..8 {
        assert_eq!(parse(), vec!["A1A1", "B2B2", "C3C3", "D4D4", "E5E5"]);
    }
}
