//! The Composer package is published from a split of `php/`, and the monorepo
//! hides nothing from `git archive`.
//!
//! Packagist builds a package's dist from GitHub's archive of a tag. To keep
//! that dist small, `.gitattributes` once marked every directory except `php/`
//! `export-ignore`. GitHub's source tarballs, "Download ZIP" and every tool
//! that reads the repository through them then saw no `src/`, no workflows and
//! no fuzz targets. The package is now cut on its own side:
//!
//! - `scripts/split_php_package.sh` splits `php/` with `git subtree`, adds the
//!   license and notice files on top, and leaves a branch. Its `composer.json`
//!   is `php/composer.json`, whose paths are relative to `php/`.
//! - `publish-php-split` in `release.yml` pushes that branch and the release
//!   tag to the read-only package repository.
//! - Every PHP path that locates the package root (the installer script, the
//!   Composer plugin, the FFI loader) stays inside `php/`, so the same files
//!   work in the split tree and in the monorepo.
//! - Until the package repository is set up and Packagist points at it, the
//!   package still publishes from this repository: the root `composer.json`
//!   stays, as the same package as `php/composer.json` with its paths under
//!   `php/`, and the split job skips with a warning while its deploy key is
//!   missing rather than failing the release.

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

#[test]
fn test_gitattributes_hides_nothing_from_git_archive() {
    let attrs = read(".gitattributes");
    let rules: Vec<&str> = attrs
        .lines()
        .filter(|l| !l.trim_start().starts_with('#') && l.contains("export-ignore"))
        .collect();
    assert!(
        rules.is_empty(),
        "`export-ignore` hides paths from every GitHub source archive; slim the Composer package \
         on its own side instead: {rules:?}"
    );
}

#[test]
fn test_no_nested_gitattributes_hides_anything_either() {
    let out = std::process::Command::new("git")
        .args(["ls-files", "*.gitattributes", "**/.gitattributes"])
        .current_dir(repo())
        .output()
        .expect("git ls-files");
    for file in String::from_utf8_lossy(&out.stdout).lines() {
        let text = read(file);
        assert!(
            !text
                .lines()
                .any(|l| !l.trim_start().starts_with('#') && l.contains("export-ignore")),
            "{file} carries an `export-ignore` rule"
        );
    }
}

/// Packagist publishes the package from this repository's root
/// `composer.json` until it is repointed at the split, so the root package
/// stays and stays the same package as `php/composer.json`: the same name,
/// type, license and requirements, and the same autoload paths under `php/`.
#[test]
fn test_the_root_composer_package_is_the_php_package_under_php() {
    let json = |rel: &str| -> serde_json::Value {
        serde_json::from_str(&read(rel)).unwrap_or_else(|e| panic!("{rel} is not JSON: {e}"))
    };
    let root = json("composer.json");
    let php = json("php/composer.json");
    for key in ["name", "type", "license", "require"] {
        assert_eq!(root[key], php[key], "the root composer.json differs from php/'s in `{key}`");
    }
    let psr4 = |v: &serde_json::Value| v["autoload"]["psr-4"].clone();
    let (root_map, php_map) = (psr4(&root), psr4(&php));
    let php_map = php_map
        .as_object()
        .expect("php/composer.json maps psr-4 namespaces");
    for (namespace, path) in php_map {
        let path = path.as_str().expect("a psr-4 path");
        assert_eq!(
            root_map[namespace].as_str(),
            Some(format!("php/{path}").as_str()),
            "the root package maps {namespace} elsewhere than php/{path}"
        );
    }
}

/// The Composer plugin finds the installer in both packages: the split's
/// `scripts/` and the monorepo root package's `php/scripts/`.
#[test]
fn test_the_composer_plugin_finds_the_installer_in_both_package_layouts() {
    let plugin = read("php/composer-plugin/NativeLibraryPlugin.php");
    for path in [
        "'scripts/download-native-lib.php'",
        "'php/scripts/download-native-lib.php'",
    ] {
        assert!(plugin.contains(path), "the plugin does not look for the installer at {path}");
    }
}

/// While the split's deploy key is not set up, the split job says so and
/// skips; it does not fail a release that still publishes from this
/// repository.
#[test]
fn test_the_split_skips_with_a_warning_while_its_key_is_missing() {
    let release = read(".github/workflows/release.yml");
    let job = job_block(&release, "publish-php-split");
    let missing = job
        .split("if [ -z \"${DEPLOY_KEY}\" ]; then")
        .nth(1)
        .and_then(|rest| rest.split("fi").next())
        .expect("publish-php-split checks for its deploy key");
    assert!(missing.contains("::warning::"), "a missing key is not reported: {missing}");
    assert!(missing.contains("exit 0"), "a missing key fails the release: {missing}");
    assert!(!missing.contains("exit 1"), "a missing key fails the release: {missing}");
}

#[test]
fn test_php_paths_resolve_inside_the_php_package() {
    let loader = read("php/src/FFI/NativeLibrary.php");
    assert!(
        !loader.contains("dirname(__DIR__, 3)"),
        "NativeLibrary.php climbs above php/ to find the package root; in the split tree that \
         directory is outside the package"
    );
    let installer = read("php/scripts/download-native-lib.php");
    assert!(
        !installer.contains("dirname(__DIR__, 2)"),
        "download-native-lib.php climbs above php/ to find the package root"
    );
    // The plugin looks for the installer at the split tree's path first; the
    // monorepo root package's `php/` path is its second place to look
    // (`test_the_composer_plugin_finds_the_installer_in_both_package_layouts`).
    let plugin = read("php/composer-plugin/NativeLibraryPlugin.php");
    let split = plugin.find("'scripts/download-native-lib.php'");
    let monorepo = plugin.find("'php/scripts/download-native-lib.php'");
    assert!(
        matches!((split, monorepo), (Some(s), Some(m)) if s < m),
        "the Composer plugin must look for the installer at the split tree's path first"
    );
    let composer = read("php/composer.json");
    assert!(
        composer.contains("\"PdfOxide\\\\\": \"src/\""),
        "php/composer.json must map PdfOxide\\ to src/, relative to php/"
    );
}

#[test]
fn test_split_script_adds_the_license_files_to_the_split() {
    let script = read("scripts/split_php_package.sh");
    assert!(
        script.contains("git subtree split --prefix=php"),
        "the split is not a subtree split of php/"
    );
    for file in ["LICENSE-MIT", "LICENSE-APACHE", "NOTICE"] {
        assert!(script.contains(file), "the split does not carry {file}");
    }
}

#[test]
fn test_release_pushes_the_split_with_the_release_tag() {
    let release = read(".github/workflows/release.yml");
    let job = job_block(&release, "publish-php-split");
    let code: String = job
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n");
    let needs = code
        .lines()
        .find(|l| l.trim_start().starts_with("needs:"))
        .unwrap_or("");
    assert!(
        needs.contains("create-release"),
        "the split must follow the GitHub Release: {needs}"
    );
    let gate = code
        .lines()
        .find(|l| l.trim_start().starts_with("if:"))
        .unwrap_or("");
    for clause in [
        "github.event_name != 'pull_request'",
        "!contains(needs.validate.outputs.version, '-')",
    ] {
        assert!(gate.contains(clause), "publish-php-split runs without `{clause}`: {gate}");
    }
    assert!(code.contains("fetch-depth: 0"), "a subtree split needs the full history");
    assert!(
        code.contains("scripts/split_php_package.sh"),
        "publish-php-split does not run the split script"
    );
    assert!(
        code.contains("secrets.PHP_SPLIT_DEPLOY_KEY"),
        "publish-php-split has no push credential"
    );
    assert!(
        code.contains("pdf-oxide-php"),
        "publish-php-split does not push to the package repository"
    );
    assert!(code.contains("refs/tags/v"), "publish-php-split does not push the release tag");

    let guard = job_block(&release, "release-guard");
    assert!(
        guard.contains("- publish-php-split"),
        "release-guard does not watch publish-php-split"
    );
}

/// Runs `git` in `dir`, panicking with its stderr on failure.
#[cfg(unix)]
fn git(dir: &std::path::Path, args: &[&str]) -> String {
    let out = std::process::Command::new("git")
        .args([
            "-c",
            "user.name=split test",
            "-c",
            "user.email=split@test.invalid",
        ])
        .args(args)
        .current_dir(dir)
        .env("GIT_AUTHOR_DATE", "2026-01-02T03:04:05Z")
        .env("GIT_COMMITTER_DATE", "2026-01-02T03:04:05Z")
        .output()
        .expect("git");
    assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The split script, run on a small synthetic monorepo: the package branch
/// holds `php/` at its root plus the three root files, nothing else, and
/// splitting the same commit twice gives the same commit.
#[cfg(unix)]
#[test]
fn test_split_script_cuts_php_and_the_license_files_reproducibly() {
    let probe = std::process::Command::new("git")
        .args(["subtree", "-h"])
        .output();
    let has_subtree = probe.is_ok_and(|o| {
        String::from_utf8_lossy(&o.stdout).contains("subtree")
            || String::from_utf8_lossy(&o.stderr).contains("subtree")
    });
    assert!(has_subtree, "`git subtree` is not installed; the release's split job needs it");

    let dir = std::env::temp_dir().join(format!("pdf_oxide_split_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for (path, text) in [
        ("php/composer.json", "{\"name\": \"example/pkg\"}\n"),
        ("php/src/Example.php", "<?php\n"),
        ("src/lib.rs", "// not part of the package\n"),
        ("LICENSE-MIT", "mit\n"),
        ("LICENSE-APACHE", "apache\n"),
        ("NOTICE", "notice\n"),
    ] {
        let p = dir.join(path);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }
    git(&dir, &["init", "-q"]);
    git(&dir, &["add", "."]);
    git(&dir, &["commit", "-q", "-m", "synthetic monorepo"]);

    let script = repo().join("scripts/split_php_package.sh");
    let run = |branch: &str| {
        let out = std::process::Command::new("bash")
            .arg(&script)
            .args([branch, "HEAD"])
            .current_dir(&dir)
            .output()
            .expect("bash");
        assert!(out.status.success(), "split failed: {}", String::from_utf8_lossy(&out.stderr));
        git(&dir, &["rev-parse", branch]).trim().to_string()
    };
    let first = run("pkg-a");
    let second = run("pkg-b");
    let tree = git(&dir, &["ls-tree", "--name-only", "pkg-a"]);
    let _ = std::fs::remove_dir_all(&dir);

    let names: Vec<&str> = tree.lines().collect();
    assert_eq!(
        names,
        [
            "LICENSE-APACHE",
            "LICENSE-MIT",
            "NOTICE",
            "composer.json",
            "src"
        ]
    );
    assert_eq!(first, second, "splitting the same commit twice gave two commits");
}
