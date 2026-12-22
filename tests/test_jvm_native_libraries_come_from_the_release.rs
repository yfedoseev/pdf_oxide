//! The JVM natives ship as release assets, and the published jar carries no
//! native library.
//!
//! The five platform JNI libraries made the Java jar about 52 MB. Every
//! release published that jar to Maven Central, and Central's free tier counts
//! bytes per month. The jar now carries only the classes and a table of the
//! natives' SHA-256 digests. On first use `NativeLoader` downloads the
//! library for its own version from the GitHub Release, checks it against
//! that table, and caches it.
//!
//! The wiring this file asserts, all read from the repository's files:
//!
//! - `scripts/stage_jvm_natives.py` turns the CI-built natives into the release
//!   assets, the digest table that goes into the jar, and the per-platform
//!   classifier jars. All three come from the same bytes in the same job.
//! - `package-java-jar` builds the jar without staging any native into
//!   `src/main/resources`, and checks that none got in.
//! - `create-release` uploads the assets with their checksum file and attests
//!   them.
//! - `publish-maven` deploys the thin jar under a size budget. The classifier
//!   jars go to Central only on a minor release (`X.Y.0`) or when the
//!   maintainer asks for them.
//! - The loader and the stage script agree on every platform, asset name and
//!   resource path.
//! - Every JVM binding's CI runs one example through the download path, over
//!   a `file://` copy of the release, with the path override pointing
//!   nowhere.
//!
//! The loader's behaviour (checksum mismatch, offline, cache reuse, concurrent
//! publishing) is tested in Java, in `NativeLoaderDownloadTest`.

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

/// The YAML lines of a job, comments dropped, so prose cannot satisfy a check.
fn code_lines(block: &str) -> String {
    block
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n")
}

const RESOURCE_DIR: &str = "java/src/main/resources/fyi/oxide/pdf/native";

/// `(OS dir, ARCH dir, classifier)` for each entry of the stage script's
/// `PLATFORMS` table.
fn script_platforms() -> BTreeSet<(String, String, String)> {
    let script = read("scripts/stage_jvm_natives.py");
    let start = script
        .find("PLATFORMS = (")
        .expect("stage_jvm_natives.py has no `PLATFORMS = (` table");
    let body = &script[start..];
    let body = &body[..body.find("\n)").expect("unterminated PLATFORMS table")];
    let rows: BTreeSet<(String, String, String)> = body
        .lines()
        .filter_map(|l| {
            let fields: Vec<&str> = l.split('"').skip(1).step_by(2).collect();
            (fields.len() >= 3)
                .then(|| (fields[0].to_string(), fields[1].to_string(), fields[2].to_string()))
        })
        .collect();
    assert_eq!(rows.len(), 5, "expected five platforms in the stage script, found {rows:?}");
    rows
}

/// The same triples from `NativeLoader.PLATFORMS`.
fn loader_platforms() -> BTreeSet<(String, String, String)> {
    let java = read("java/src/main/java/fyi/oxide/pdf/internal/NativeLoader.java");
    let start = java
        .find("PLATFORMS = {")
        .expect("NativeLoader has no `PLATFORMS = {` table");
    let body = &java[start..];
    let body = &body[..body.find("};").expect("unterminated PLATFORMS table")];
    let rows: BTreeSet<(String, String, String)> = body
        .lines()
        .filter_map(|l| {
            let fields: Vec<&str> = l.split('"').skip(1).step_by(2).collect();
            (fields.len() == 3)
                .then(|| (fields[0].to_string(), fields[1].to_string(), fields[2].to_string()))
        })
        .collect();
    assert_eq!(rows.len(), 5, "expected five platforms in NativeLoader, found {rows:?}");
    rows
}

#[test]
fn test_loader_and_stage_script_agree_on_every_platform() {
    assert_eq!(
        loader_platforms(),
        script_platforms(),
        "NativeLoader.PLATFORMS and stage_jvm_natives.py PLATFORMS disagree: a platform would \
         download an asset the release does not carry"
    );
}

#[test]
fn test_loader_agrees_with_the_script_on_asset_names_and_the_digest_table() {
    let java = read("java/src/main/java/fyi/oxide/pdf/internal/NativeLoader.java");
    let script = read("scripts/stage_jvm_natives.py");
    for (what, needle) in [
        ("the asset name prefix", "pdf_oxide_jni-"),
        ("the digest table's name", "natives.sha256"),
        ("the checksum asset's name", "pdf_oxide_jni.sha256"),
    ] {
        assert!(script.contains(needle), "stage_jvm_natives.py does not name {what} `{needle}`");
        assert!(java.contains(needle), "NativeLoader does not name {what} `{needle}`");
    }
    assert!(
        java.contains("https://github.com/yfedoseev/pdf_oxide/releases/download"),
        "NativeLoader's default download base is not this repository's releases"
    );
    assert!(
        java.contains("\"/v\" + VERSION + \"/\""),
        "NativeLoader must build the asset URL from its own VERSION, never from `latest`"
    );
    for prop in [
        "fyi.oxide.pdf.offline",
        "fyi.oxide.pdf.cache.dir",
        "fyi.oxide.pdf.download.url",
    ] {
        assert!(java.contains(prop), "NativeLoader does not read `{prop}`");
    }
    assert!(java.contains("SHA-256"), "NativeLoader does not verify a SHA-256 digest");
    assert!(
        java.contains("ATOMIC_MOVE"),
        "NativeLoader must publish a download into the cache with an atomic move"
    );
}

#[test]
fn test_package_java_jar_builds_a_jar_with_no_native_library() {
    let release = read(".github/workflows/release.yml");
    let job = code_lines(job_block(&release, "package-java-jar"));
    assert!(
        !job.contains(&format!("path: {RESOURCE_DIR}/\n")),
        "package-java-jar still downloads natives into {RESOURCE_DIR}, so the published jar \
         carries every platform's library"
    );
    let stage = job
        .find("scripts/stage_jvm_natives.py")
        .expect("package-java-jar does not run scripts/stage_jvm_natives.py");
    let invocation = &job[stage..];
    let invocation = &invocation[..invocation.find("\n\n").unwrap_or(invocation.len())];
    for flag in [
        "--require-all",
        "--digests",
        "--assets",
        "--classifier-jars",
    ] {
        assert!(invocation.contains(flag), "the stage script runs without {flag}: {invocation}");
    }
    assert!(
        invocation.contains(&format!("{RESOURCE_DIR}/natives.sha256")),
        "the digest table is not written into the jar's resources: {invocation}"
    );
    let package = job
        .find("mvn -B")
        .expect("package-java-jar no longer runs mvn");
    assert!(stage < package, "the digest table must be staged before the jar is built");
    assert!(
        job.contains("natives.sha256") && job.contains("no native library"),
        "package-java-jar does not check the built jar for natives and the digest table"
    );
    for artifact in ["jvm-release-assets", "java-native-classifiers"] {
        assert!(
            job.contains(&format!("name: {artifact}")),
            "package-java-jar does not upload {artifact}"
        );
    }
}

#[test]
fn test_create_release_uploads_and_attests_the_jvm_natives() {
    let release = read(".github/workflows/release.yml");
    let raw = job_block(&release, "create-release");
    let job = code_lines(raw);
    let needs = job
        .lines()
        .find(|l| l.trim_start().starts_with("needs:"))
        .unwrap_or("");
    assert!(
        needs.contains("package-java-jar"),
        "create-release does not wait for package-java-jar: {needs}"
    );
    assert!(
        job.contains("artifacts/jvm-release-assets/") && job.contains("release-files/"),
        "create-release does not copy the JVM natives into release-files/"
    );
    let attest = job
        .find("actions/attest-build-provenance@")
        .expect("create-release does not attest the release assets");
    let after = &job[attest..];
    assert!(
        after[..after.find("\n      - ").unwrap_or(after.len())]
            .contains("release-files/pdf_oxide_jni"),
        "the attestation does not cover the JVM natives"
    );
    for perm in ["id-token: write", "attestations: write"] {
        assert!(job.contains(perm), "create-release lacks `{perm}` for the attestation");
    }
}

#[test]
fn test_publish_maven_deploys_the_thin_jar_under_a_size_budget() {
    let release = read(".github/workflows/release.yml");
    let job = code_lines(job_block(&release, "publish-maven"));
    assert!(
        !job.contains("pattern: java-native-*"),
        "publish-maven re-stages every platform native before `mvn deploy`, so the deployed jar is fat"
    );
    assert!(
        job.contains("name: jvm-natives-digest") || job.contains("natives.sha256"),
        "publish-maven does not stage the digest table the thin jar must carry"
    );
    let budget = job
        .find("size budget")
        .expect("publish-maven has no size budget step");
    let deploy = job
        .find(" deploy")
        .expect("publish-maven no longer runs mvn deploy");
    assert!(budget < deploy, "the size budget must be checked before the deploy");
    assert!(
        job.contains("-Pnative-classifiers") || job.contains("native-classifiers"),
        "publish-maven never publishes the native classifier jars"
    );
    assert!(
        job.contains(r"^[0-9]+\.[0-9]+\.0$"),
        "the classifier jars must be gated on a minor release (X.Y.0)"
    );
}

#[test]
fn test_pom_keeps_natives_out_of_the_sources_jar_and_attaches_classifiers() {
    let pom = read("java/pom.xml");
    let source = pom
        .find("<artifactId>maven-source-plugin</artifactId>")
        .expect("pom.xml has no maven-source-plugin");
    let source = &pom[source..];
    let source = &source[..source.find("</plugin>").unwrap()];
    assert!(
        source.contains("<excludeResources>true</excludeResources>"),
        "maven-source-plugin sweeps src/main/resources into the sources jar"
    );
    let profile = pom
        .find("<id>native-classifiers</id>")
        .expect("pom.xml has no native-classifiers profile");
    let profile = &pom[profile..];
    let profile = &profile[..profile.find("</profile>").unwrap()];
    for (_, _, classifier) in script_platforms() {
        assert!(
            profile.contains(&format!("<classifier>{classifier}</classifier>")),
            "the native-classifiers profile does not attach `{classifier}`"
        );
    }
}

#[test]
fn test_every_jvm_binding_ci_runs_through_the_download_path() {
    let workflow = code_lines(&read(".github/workflows/bindings.yml"));
    for binding in ["java", "kotlin", "scala", "clojure"] {
        let action = format!(".github/actions/test-{binding}");
        // Linux and macOS, at least: the loader picks a file per platform.
        for job in ["linux-jvm", "mac-python-jvm"] {
            assert!(
                job_block(&workflow, job).contains(&format!("uses: ./{action}\n")),
                "bindings.yml `{job}` does not run `{action}`"
            );
        }
        let steps = code_lines(&read(&format!("{action}/action.yml")));
        let stage = steps
            .find("scripts/stage_jvm_natives.py")
            .unwrap_or_else(|| {
                panic!("`{action}` does not stage a digest table for the download path")
            });
        let after = &steps[stage..];
        assert!(
            after.contains("-DskipTests install") || after.contains("-DskipTests package"),
            "`{action}`: the jar must be built after the digest table is staged"
        );
        for needle in [
            "-Dfyi.oxide.pdf.download.url=file://",
            "-Dfyi.oxide.pdf.cache.dir=",
            "download path",
        ] {
            assert!(
                steps.contains(needle),
                "`{action}` has no download-path step using `{needle}`"
            );
        }
    }
}

#[test]
fn test_java_readme_documents_how_the_native_is_found() {
    let readme = read("java/README.md");
    for needle in [
        "fyi.oxide.pdf.lib.path",
        "fyi.oxide.pdf.offline",
        "fyi.oxide.pdf.cache.dir",
        "fyi.oxide.pdf.download.url",
        "classifier",
        "SHA-256",
    ] {
        assert!(readme.contains(needle), "java/README.md does not explain `{needle}`");
    }
}
