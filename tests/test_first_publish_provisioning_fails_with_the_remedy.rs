//! A publish job whose registry is not provisioned yet stops before it
//! publishes, and names the one-time step that is missing.
//!
//! Three registries refused the first real tag, each for a reason no re-run
//! can fix:
//!
//! - npm answers an unauthorised `PUT` with `E404`, not `403`, so the log
//!   reads like a missing package.
//! - Clojars refuses any deploy into a group nobody has registered.
//! - pub.dev refuses an automated upload of a package's first version.
//!
//! Each job now checks its own precondition first. When the check fails, the
//! job fails with an `::error::` that names the remedy, and the runbook
//! lists every one-time step in one place. These tests read the YAML and the
//! runbook. The registries' answers are post-tag facts that no offline test
//! can reach.

use std::path::PathBuf;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(rel: &str) -> String {
    let path = repo().join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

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

fn code_lines(block: &str) -> String {
    block
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Byte offset of the step named `name` in `job`.
fn step(job: &str, name: &str) -> usize {
    job.find(&format!("- name: {name}"))
        .unwrap_or_else(|| panic!("step `{name}` not found"))
}

#[test]
fn test_clojure_deploy_first_checks_the_group_and_the_version() {
    let release = read(".github/workflows/release.yml");
    let job = code_lines(job_block(&release, "publish-clojure"));
    let group = step(&job, "Check the Clojars group is registered");
    let version = step(&job, "Check the Clojure version is the release version");
    let deploy = step(&job, "Deploy to Clojars");
    assert!(group < deploy && version < deploy, "the checks must run before the deploy");
    let check = &job[group..version.max(group)];
    assert!(
        check.contains("clojars.org/api/groups/fyi.oxide"),
        "the group check does not ask Clojars"
    );
    let deploy_text = &job[deploy..];
    assert!(
        deploy_text.contains("Deploy group does not exist")
            && deploy_text.contains("::error::")
            && deploy_text.contains("register the group fyi.oxide"),
        "a refused deploy into an unregistered group must fail with the registration remedy"
    );
    let version_check = &job[version..deploy];
    for file in ["clojure/build.clj", "clojure/deps.edn"] {
        assert!(version_check.contains(file), "the version check does not read {file}");
    }
}

#[test]
fn test_dart_publish_stops_with_the_manual_first_upload_remedy() {
    let release = read(".github/workflows/release.yml");
    let job = code_lines(job_block(&release, "publish-dart"));
    let check = step(&job, "Check pub.dev has the package and not this version");
    let publish = step(&job, "Publish to pub.dev");
    assert!(check < publish, "the pub.dev check must run before the publish");
    let check = &job[check..publish];
    assert!(
        check.contains("pub.dev/api/packages/pdf_oxide"),
        "the check does not ask pub.dev"
    );
    assert!(
        check.contains("404"),
        "the check does not tell a missing package from an outage"
    );
    assert!(
        check.contains("::error::")
            && check.contains("dart pub publish")
            && check.contains("by hand"),
        "a missing package must fail naming the manual first upload"
    );
    assert!(
        !check.contains("| grep -q \"\\\"version\\\""),
        "the version check greps raw JSON; parse it"
    );
}

#[test]
fn test_npm_publish_checks_its_credential_and_explains_a_refusal() {
    let release = read(".github/workflows/release.yml");
    for name in ["publish-npm", "publish-npm-native"] {
        let job = code_lines(job_block(&release, name));
        let check = step(&job, "Check the npm publish credential");
        let publish = step(&job, "Publish to npm");
        assert!(check < publish, "{name}: the credential check must run before the publish");
        let check_text = &job[check..publish];
        assert!(check_text.contains("npm whoami"), "{name}: the token is never tried");
        assert!(check_text.contains("::error::"), "{name}: a bad token does not fail loudly");
        let publish_text = &job[publish..];
        for code in ["E404", "E403", "E401"] {
            assert!(
                publish_text.contains(code),
                "{name}: a refused publish ({code}) is not explained"
            );
        }
        assert!(
            publish_text.contains("publish rights"),
            "{name}: the refusal message does not name the missing publish rights"
        );
    }
}

#[test]
fn test_runbook_lists_every_one_time_registry_step() {
    let runbook = read("docs/RELEASING-bindings.md");
    let start = runbook
        .find("## One-time registry setup")
        .expect("docs/RELEASING-bindings.md has no `## One-time registry setup` section");
    let section = &runbook[start..];
    let section = &section[..section[3..].find("\n## ").map_or(section.len(), |n| n + 3)];
    for needle in [
        "NPM_TOKEN",
        "E404",
        "fyi.oxide",
        "Clojars",
        "pub.dev",
        "dart pub publish",
        "Packagist",
        "pdf-oxide-php",
        "PHP_SPLIT_DEPLOY_KEY",
        "re-run",
    ] {
        assert!(section.contains(needle), "the one-time setup section does not cover `{needle}`");
    }
}
