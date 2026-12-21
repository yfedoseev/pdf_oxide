//! The wheel smoke test on Debian 11 installs pip from the Debian archive.
//!
//! Debian 11 left LTS on 2026-08-31. Its last `bullseye-security` Release
//! file was valid only until 2026-09-07; after that `apt-get update` refuses
//! the repository with exit 100, and the debian-11 smoke cell dies before pip
//! runs. The workflow must read bullseye from `archive.debian.org`, and accept
//! that its Release files are past their validity window.

use std::path::PathBuf;

#[test]
fn test_bullseye_reads_archive_debian_org_without_the_validity_check() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".github/workflows/bindings.yml");
    let wf = std::fs::read_to_string(&path).unwrap();
    let at = wf
        .find("ubuntu|debian)")
        .expect("bindings.yml has no debian branch in its smoke test");
    let branch = &wf[at..];
    let branch = &branch[..branch.find(";;").expect("unterminated case branch")];
    for needle in [
        "bullseye",
        "deb http://archive.debian.org/debian bullseye main",
        "Acquire::Check-Valid-Until=false",
    ] {
        assert!(branch.contains(needle), "the debian smoke branch lacks `{needle}`");
    }
    let update = branch.find("update -qq").expect("no apt-get update");
    let switch = branch.find("archive.debian.org").unwrap();
    assert!(switch < update, "the archive mirror must be set before apt-get update");
}
