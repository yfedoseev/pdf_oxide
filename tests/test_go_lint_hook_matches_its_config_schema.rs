//! The Go pre-commit hook runs the golangci-lint major version whose schema
//! `go/.golangci.yml` is written in.
//!
//! The config declares `version: "2"`. golangci-lint 1.x rejects that file,
//! so a 1.x hook fails on every commit that touches Go, and only the CI job
//! lints. The hook's `rev` major must equal the config's schema version.

use std::path::PathBuf;

fn read(rel: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

#[test]
fn test_golangci_hook_major_version_matches_the_config_schema() {
    let config = read("go/.golangci.yml");
    let schema = config
        .lines()
        .find_map(|l| l.strip_prefix("version:"))
        .map(|v| v.trim().trim_matches('"').to_string())
        .expect("go/.golangci.yml declares no `version:`");
    let hooks = read("go/.pre-commit-config.yaml");
    let at = hooks
        .find("repo: https://github.com/golangci/golangci-lint")
        .expect("go/.pre-commit-config.yaml has no golangci-lint hook");
    let rev = hooks[at..]
        .lines()
        .find_map(|l| l.trim().strip_prefix("rev:"))
        .map(str::trim)
        .expect("the golangci-lint hook has no rev");
    let major = rev.trim_start_matches('v').split('.').next().unwrap_or("");
    assert_eq!(
        major, schema,
        "the golangci-lint hook is {rev}, but go/.golangci.yml is schema version {schema}"
    );
}
