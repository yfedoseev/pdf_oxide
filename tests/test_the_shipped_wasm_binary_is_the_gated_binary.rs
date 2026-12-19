//! The WebAssembly binary that ships to npm is the one CI measures and tests.
//!
//! Three builds had drifted apart: the size gate measured a `wasm-opt`'d
//! build with one feature set, the release shipped a plain `--release` build
//! with another and never ran `wasm-opt`, and the Node consumer suite ran
//! against a third, the debug build. A size ceiling or a passing suite then
//! said nothing about the package users install. The documented build recipe
//! could not work either: the crate's `[lib] crate-type` is `rlib`, so
//! `cargo build --lib --target wasm32-unknown-unknown` (and `wasm-pack`) emit
//! no `.wasm`; only `cargo rustc --crate-type cdylib` does.
//!
//! One script, `scripts/build_wasm_release.sh`, now owns the feature set, the
//! build, `wasm-opt` and the size ceiling, and both workflows call it. These
//! tests read the YAML, the script and the docs; the script itself is run by
//! the `wasm-build` CI job.

use std::path::PathBuf;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(rel: &str) -> String {
    let path = repo().join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

const SCRIPT: &str = "scripts/build_wasm_release.sh";
const SHIPPED: &str = "target/wasm32-unknown-unknown/release/pdf_oxide.opt.wasm";

/// The text of the top-level job `name`: from its header to the next line
/// that opens another job at the same indent.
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

/// The non-comment lines of a YAML block.
fn code_lines(block: &str) -> Vec<&str> {
    block
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .collect()
}

/// Every `wasm-bindgen` call in `block`, continuation lines joined.
fn wasm_bindgen_commands(block: &str) -> Vec<String> {
    let lines = code_lines(block);
    let mut inputs = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if !line.trim_start().starts_with("wasm-bindgen ") {
            continue;
        }
        let mut cmd = line.trim().to_string();
        let mut j = i;
        while cmd.ends_with('\\') {
            cmd.pop();
            j += 1;
            cmd.push(' ');
            cmd.push_str(lines[j].trim());
        }
        inputs.push(cmd);
    }
    inputs
}

/// Assert each call binds the shipped module and names its output
/// `pdf_oxide` (wasm-bindgen names it after the input otherwise, and the
/// package's entry points and the examples import `pdf_oxide.js`).
fn assert_binds_the_shipped_module(job: &str, what: &str) {
    let commands = wasm_bindgen_commands(job);
    assert!(!commands.is_empty(), "{what} runs no wasm-bindgen");
    for cmd in commands {
        let input = cmd.split_whitespace().last().unwrap();
        assert_eq!(input, SHIPPED, "{what} binds {input}, not the shipped optimised module");
        assert!(
            cmd.contains("--out-name pdf_oxide"),
            "{what} lets wasm-bindgen name the output after {input}: {cmd}"
        );
    }
}

#[test]
fn test_release_ships_the_optimised_binary_from_the_shared_build_script() {
    let release = read(".github/workflows/release.yml");
    let job = job_block(&release, "build-wasm");
    let code = code_lines(job).join("\n");
    assert!(code.contains(SCRIPT), "build-wasm does not build through {SCRIPT}");
    assert!(
        !code.contains("cargo rustc") && !code.contains("cargo build"),
        "build-wasm builds the module itself instead of through {SCRIPT}"
    );
    assert_binds_the_shipped_module(job, "release.yml build-wasm");
}

#[test]
fn test_ci_gates_and_tests_the_binary_the_release_ships() {
    let ci = read(".github/workflows/ci.yml");
    let job = job_block(&ci, "wasm-build");
    let code = code_lines(job).join("\n");
    assert!(
        code.contains(SCRIPT),
        "wasm-build does not run {SCRIPT}, so the size gate measures another build"
    );
    assert_binds_the_shipped_module(job, "ci.yml wasm-build (Node consumer suite)");
}

#[test]
fn test_build_script_owns_the_feature_set_the_optimiser_and_the_ceiling() {
    let script = read(SCRIPT);
    for needle in [
        "--crate-type cdylib",
        "--target wasm32-unknown-unknown",
        "--release",
        "wasm-opt -Oz",
        "pdf_oxide.opt.wasm",
        "MAX_KB=",
    ] {
        assert!(script.contains(needle), "{SCRIPT} lacks `{needle}`");
    }
    // The feature list is spelled once, in the script: no workflow builds a
    // release wasm32 module with its own list.
    for wf in [".github/workflows/ci.yml", ".github/workflows/release.yml"] {
        for line in code_lines(&read(wf)) {
            let builds_release_wasm = line.contains("cargo rustc")
                && line.contains("wasm32-unknown-unknown")
                && line.contains("--release");
            assert!(
                !builds_release_wasm,
                "{wf} builds a release wasm module outside {SCRIPT}: {line}"
            );
        }
    }
}

#[test]
fn test_documented_wasm_recipe_produces_a_module() {
    let doc = read("docs/getting-started-wasm.md");
    for cmd in shell_commands(&doc) {
        assert!(
            !(cmd.starts_with("cargo build") && cmd.contains("wasm32")),
            "docs/getting-started-wasm.md runs `cargo build` for wasm32, which emits no .wasm \
             for an rlib crate: {cmd}"
        );
        assert!(
            !cmd.contains("wasm-pack build"),
            "docs/getting-started-wasm.md uses wasm-pack, which needs a cdylib crate-type: {cmd}"
        );
    }
    let lock = read("Cargo.lock");
    let at = lock
        .find("name = \"wasm-bindgen\"\nversion = \"")
        .expect("wasm-bindgen not in Cargo.lock");
    let rest = &lock[at + "name = \"wasm-bindgen\"\nversion = \"".len()..];
    let locked = &rest[..rest.find('"').unwrap()];
    for (i, _) in doc.match_indices("wasm-bindgen-cli --version ") {
        let pinned = doc[i + "wasm-bindgen-cli --version ".len()..]
            .split_whitespace()
            .next()
            .unwrap();
        assert_eq!(
            pinned, locked,
            "the docs pin wasm-bindgen-cli {pinned}; Cargo.lock has {locked}"
        );
    }
}

/// Every line of `text`, with backslash-continued lines joined into one.
fn shell_commands(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for line in text.lines() {
        let t = line.trim();
        if let Some(head) = t.strip_suffix('\\') {
            cur.push_str(head);
            cur.push(' ');
        } else {
            cur.push_str(t);
            out.push(std::mem::take(&mut cur));
        }
    }
    out
}

#[test]
fn test_module_docs_import_the_published_package() {
    let package = read("wasm-pkg/package.json");
    let name_at = package
        .find("\"name\": \"")
        .expect("wasm-pkg/package.json has no name");
    let rest = &package[name_at + "\"name\": \"".len()..];
    let name = &rest[..rest.find('"').unwrap()];

    let wasm = read("src/wasm.rs");
    let docs: String = wasm
        .lines()
        .take_while(|l| l.starts_with("//") || l.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    let mut imports = 0;
    for (i, _) in docs.match_indices(" from '") {
        let module = &docs[i + " from '".len()..];
        let module = &module[..module.find('\'').unwrap()];
        assert_eq!(
            module, name,
            "src/wasm.rs's example imports '{module}', not the published '{name}'"
        );
        imports += 1;
    }
    assert!(imports > 0, "src/wasm.rs's module docs no longer show an import");
}

/// The `Install binaryen (wasm-opt)` step of a job, up to the next step.
fn binaryen_step<'a>(job: &'a str, what: &str) -> &'a str {
    let start = job
        .find("- name: Install binaryen")
        .unwrap_or_else(|| panic!("{what} has no `Install binaryen` step"));
    let rest = &job[start..];
    let end = rest[1..].find("\n      - ").map_or(rest.len(), |n| n + 1);
    &rest[..end]
}

#[test]
fn test_wasm_opt_download_is_checked_against_a_pinned_sha256_before_use() {
    for (wf, job_name) in [
        (".github/workflows/ci.yml", "wasm-build"),
        (".github/workflows/release.yml", "build-wasm"),
    ] {
        let yaml = read(wf);
        let job = job_block(&yaml, job_name);
        let step = binaryen_step(job, wf);
        let pinned = step
            .lines()
            .find_map(|l| l.trim().strip_prefix("BINARYEN_SHA256:"))
            .unwrap_or_else(|| panic!("{wf} {job_name}: no BINARYEN_SHA256 pinned on the step"));
        let pinned = pinned.trim().trim_matches(|c| c == '"' || c == '\'');
        assert!(
            pinned.len() == 64 && pinned.bytes().all(|b| b.is_ascii_hexdigit()),
            "{wf} {job_name}: BINARYEN_SHA256 is not a SHA-256 digest: {pinned}"
        );
        assert!(
            step.lines()
                .any(|l| l.trim().starts_with("BINARYEN_VERSION:")),
            "{wf} {job_name}: the version is not pinned beside its hash"
        );
        let check = step
            .find("sha256sum -c")
            .unwrap_or_else(|| panic!("{wf} {job_name}: the binaryen download is not checked"));
        let extract = step
            .find("tar -xzf")
            .unwrap_or_else(|| panic!("{wf} {job_name}: no binaryen extraction"));
        assert!(
            check < extract,
            "{wf} {job_name}: binaryen is extracted before its hash is checked"
        );
    }
}
