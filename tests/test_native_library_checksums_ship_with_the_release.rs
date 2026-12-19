//! The release publishes a checksum manifest for the native-library archives.
//!
//! The PHP, Dart and Julia packages carry no native library. Their installers
//! download `libpdf_oxide-<tag>-<platform>.tar.gz` from the GitHub Release and
//! must refuse it unless its SHA-256 matches `native-manifest.json`, published
//! next to it. A manifest that no job writes means every install either skips
//! verification or cannot install at all, so the wiring is asserted here:
//!
//! - `create-release` runs `scripts/generate_native_manifest.py` over the
//!   collected archives, after they are collected and before the release is
//!   created, and writes the manifest into the directory that is uploaded;
//! - the generator requires an archive for exactly the platforms the release
//!   packages, so a platform cannot ship without a hash, and a hash cannot be
//!   demanded for a platform that never ships.
//!
//! These tests read the YAML; the installers' behaviour against a manifest
//! (match, mismatch, missing, wrong version) is tested in each binding's own
//! packaging suite.

use std::collections::BTreeSet;
use std::path::PathBuf;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(rel: &str) -> String {
    let path = repo().join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

/// The text of the top-level job `name` in a workflow: from its `  name:` line
/// to the next line that opens another job at the same indent.
fn job_block<'a>(yaml: &'a str, name: &str) -> &'a str {
    let header = format!("\n  {name}:\n");
    let start = yaml
        .find(&header)
        .unwrap_or_else(|| panic!("job `{name}` not found"))
        + header.len();
    let mut end = yaml.len();
    let mut offset = start;
    for line in yaml[start..].split_inclusive('\n') {
        let opens_job = line.starts_with("  ")
            && !line.starts_with("   ")
            && !line.trim_start().starts_with('#')
            && line.trim_end().ends_with(':');
        if opens_job {
            end = offset;
            break;
        }
        offset += line.len();
    }
    &yaml[start..end]
}

/// The platform keys `release.yml` packages native archives for: the
/// `php_key=…` assignments of its `Package PHP native asset` step.
fn packaged_platforms(release: &str) -> BTreeSet<String> {
    let step = release
        .find("name: Package PHP native asset")
        .expect("release.yml no longer has the `Package PHP native asset` step");
    let step = &release[step..];
    let step = &step[..step.find("\n      - name:").unwrap_or(step.len())];
    let keys: BTreeSet<String> = step
        .match_indices("php_key=")
        .map(|(i, _)| {
            step[i + "php_key=".len()..]
                .split(|c: char| c.is_whitespace() || c == ';')
                .next()
                .unwrap()
                .to_string()
        })
        .filter(|k| !k.starts_with('$'))
        .collect();
    assert!(keys.len() >= 5, "found only {keys:?} — the parse drifted");
    keys
}

/// The `PLATFORMS` tuple of the manifest generator.
fn generator_platforms(script: &str) -> BTreeSet<String> {
    let start = script
        .find("PLATFORMS = (")
        .expect("generate_native_manifest.py has no `PLATFORMS = (` tuple");
    let body = &script[start + "PLATFORMS = (".len()..];
    let body = &body[..body.find(')').expect("unterminated PLATFORMS tuple")];
    body.split(',')
        .map(|s| s.trim().trim_matches('"').to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

#[test]
fn test_create_release_generates_the_manifest_into_the_uploaded_files() {
    let release = read(".github/workflows/release.yml");
    let job = job_block(&release, "create-release");

    let generate = job
        .find("scripts/generate_native_manifest.py")
        .expect("create-release does not run scripts/generate_native_manifest.py");
    let line_end = job[generate..]
        .find('\n')
        .map_or(job.len(), |n| generate + n);
    let invocation = &job[generate..line_end];
    assert!(
        invocation.contains("--dir release-files"),
        "the manifest must be written into release-files/, the directory the release uploads: {invocation}"
    );
    assert!(
        job.contains("files: release-files/*"),
        "create-release no longer uploads release-files/*"
    );

    let organize = job
        .find("name: Organize release files")
        .expect("create-release has no `Organize release files` step");
    let create = job
        .find("name: Create release")
        .expect("create-release has no `Create release` step");
    assert!(
        organize < generate && generate < create,
        "the manifest must be generated after the archives are collected and before the release is created"
    );
}

#[test]
fn test_manifest_covers_exactly_the_platforms_the_release_packages() {
    let release = read(".github/workflows/release.yml");
    let script = read("scripts/generate_native_manifest.py");
    assert_eq!(
        generator_platforms(&script),
        packaged_platforms(&release),
        "generate_native_manifest.py PLATFORMS and the packaged archives disagree"
    );
}
