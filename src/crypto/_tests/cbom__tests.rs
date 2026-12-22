use super::*;
use crate::crypto::record_algorithm_use;

#[test]
fn cbom_is_well_formed_cyclonedx_listing_exercised_algorithms() {
    // Exercise two algorithms so the inventory is non-empty.
    record_algorithm_use(AlgorithmId::HashSha256);
    record_algorithm_use(AlgorithmId::HashMd5);

    let json = cbom_json();
    let v: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
    assert_eq!(v["bomFormat"], "CycloneDX");
    assert_eq!(v["specVersion"], "1.6");
    assert_eq!(v["metadata"]["tools"]["components"][0]["name"], "pdf_oxide");

    let comps = v["components"].as_array().expect("components array");
    let by_name = |n: &str| {
        comps
            .iter()
            .find(|c| c["name"] == n)
            .unwrap_or_else(|| panic!("{n} present"))
            .clone()
    };

    // SHA-256 was exercised → present, FIPS-approved, hash primitive.
    let sha = by_name("sha256");
    assert_eq!(sha["type"], "cryptographic-asset");
    assert_eq!(sha["cryptoProperties"]["algorithmProperties"]["primitive"], "hash");
    assert_eq!(
        sha["cryptoProperties"]["algorithmProperties"]["certificationLevel"][0],
        "fips140-3"
    );

    // MD5 was exercised → present, NOT FIPS-approved.
    let md5 = by_name("md5");
    assert_eq!(md5["cryptoProperties"]["algorithmProperties"]["certificationLevel"][0], "none");

    // Every component round-trips the documented shape.
    for c in comps {
        assert_eq!(c["cryptoProperties"]["assetType"], "algorithm");
        assert!(c["bom-ref"]
            .as_str()
            .unwrap()
            .starts_with("crypto/algorithm/"));
    }
}
