//! Every published binding declares the version in `Cargo.toml`.
//!
//! The Clojure binding attempted to deploy `fyi.oxide:pdf-oxide-clojure:0.3.69`
//! — nine releases stale — while depending on 0.3.79 of the core, because
//! `scripts/sync_version.py` listed `clojure/deps.edn`'s *dependency* line and
//! not `clojure/build.clj`'s `(def version …)`. Kotlin and Scala carry both
//! lines; Clojure carried one.
//!
//! **`--check` reported "all bindings in sync ✓" the whole time.** A guard
//! cannot catch a file it does not list, and a check that passes without
//! examining the thing it names is the same defect as a validator that declares
//! a rule and never evaluates it — it reports success as
//! evidence of correctness.
//!
//! It went nine releases unnoticed because the Clojars job has never completed:
//! the group it deploys into does not exist. Two independent failures
//! masked each other, so the stale coordinate was never actually published.
//!
//! **Ordering matters and is why this is worth a test rather than a one-line
//! edit.** Clojars does not allow re-publishing a version, so the first
//! successful deploy into a newly created `fyi.oxide` group would put 0.3.69
//! there permanently. This must hold *before* an earlier report creates that group.
//!
//! The test shells out to the script rather than re-listing the bindings. A
//! second copy of the rules would be a second answer to one question, which is
//! the defect an earlier report is about — and the copy in a test is the one that would
//! drift, because nothing releases from it.

use std::path::PathBuf;
use std::process::Command;

fn crate_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn test_every_binding_declares_the_release_version() {
    let script = crate_root().join("scripts/sync_version.py");
    assert!(
        script.exists(),
        "premise: scripts/sync_version.py must exist — it is the single source \
         of truth this test defers to"
    );

    // The check is the script's; a machine that cannot run it has not checked
    // the versions, and a pass would claim it had.
    let out = Command::new("python3")
        .arg(&script)
        .arg("--check")
        .current_dir(crate_root())
        .output()
        .unwrap_or_else(|e| panic!("python3 runs scripts/sync_version.py --check: {e}"));

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "a binding declares a version other than the one in Cargo.toml. A \
         published artifact naming a version it does not contain is a name that \
         is not true of the code, and Clojars will not let it be republished \
        :\n{stdout}{stderr}"
    );
}

#[test]
fn test_clojure_artifact_version_is_covered_by_the_sync_script() {
    // The specific omission, pinned by name. The general check above would go
    // green again if this rule were dropped, because it would stop looking.
    let script = std::fs::read_to_string(crate_root().join("scripts/sync_version.py"))
        .expect("read sync_version.py");
    assert!(
        script.contains("clojure/build.clj"),
        "scripts/sync_version.py must list clojure/build.clj — the artifact's \
         own version, not just its dependency on the core in deps.edn. Without \
         it the version check passes while the binding is stale."
    );

    let build_clj =
        std::fs::read_to_string(crate_root().join("clojure/build.clj")).expect("read build.clj");
    let cargo = std::fs::read_to_string(crate_root().join("Cargo.toml")).expect("read Cargo.toml");
    let want = cargo
        .lines()
        .find_map(|l| l.strip_prefix("version = \""))
        .and_then(|r| r.split('"').next())
        .expect("Cargo.toml must declare a version");
    assert!(
        build_clj.contains(&format!("(def version \"{want}\")")),
        "clojure/build.clj must declare {want}"
    );
}
