//! The Java and Kotlin artifacts are released on Maven Central the same way,
//! and the release workflow says so.
//!
//! The Java pom publishes automatically (`autoPublish=true`,
//! `waitUntil=published`). The Kotlin build had `automaticRelease = false`,
//! so its tag job succeeded while leaving the deployment VALIDATED in the
//! Portal, waiting for a manual Publish click nobody made. The release
//! workflow's step names and notices still described the Java job as staged.
//! These tests hold the two builds to one mode and the labels to the truth.

use std::path::PathBuf;

fn read(rel: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel);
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
        if line.starts_with("  ")
            && !line.starts_with("   ")
            && !line.trim_start().starts_with('#')
            && line.trim_end().ends_with(':')
        {
            end = offset;
            break;
        }
        offset += line.len();
    }
    &yaml[start..end]
}

#[test]
fn test_java_and_kotlin_both_release_automatically() {
    let pom = read("java/pom.xml");
    assert!(
        pom.contains("<autoPublish>true</autoPublish>"),
        "the Java pom no longer publishes automatically"
    );
    let kotlin = read("kotlin/build.gradle.kts");
    assert!(
        kotlin.contains("publishToMavenCentral(automaticRelease = true)"),
        "the Kotlin build does not release automatically, unlike the Java pom"
    );
    assert!(
        !kotlin.contains("SonatypeHost"),
        "the Kotlin build still names a Sonatype host; the publish plugin targets the Central Portal only"
    );
}

#[test]
fn test_release_workflow_does_not_describe_a_manual_publish_step() {
    let release = read(".github/workflows/release.yml");
    for job in ["publish-maven", "publish-kotlin"] {
        let block = job_block(&release, job);
        for stale in [
            "(staged)",
            "VALIDATED",
            "flip Publish",
            "flips Publish",
            "autoPublish=false",
            "automaticRelease=false",
        ] {
            assert!(
                !block.contains(stale),
                "{job} still says `{stale}`, but the deploy publishes automatically"
            );
        }
    }
}
