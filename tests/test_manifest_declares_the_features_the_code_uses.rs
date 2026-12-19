//! A dependency's features are declared by the crate that needs them.
//!
//! `Cargo.toml` had:
//!
//! ```toml
//! unicode-bidi = { version = "0.3", default-features = false }
//! ```
//!
//! while `src/text/bidi.rs` calls `BidiInfo::new` and names `Level` — both of
//! which live behind `unicode-bidi`'s `hardcoded-data` and `std` features. The
//! build worked anyway, because `stringprep` (an unconditional dependency, for
//! SASLprep on R≥5 passwords) pulls `unicode-bidi` with its defaults, and cargo
//! unifies features across the graph. `cargo tree -e features -i unicode-bidi`
//! showed both features reaching the crate through `stringprep` alone.
//!
//! **That is a build break waiting on an unrelated release.** A `stringprep`
//! version that drops the dependency, or declares it `default-features = false`
//! itself, and this crate stops compiling for a reason nothing in its own
//! manifest explains. It was found while reading the inherited
//! `rtl-number-affixes` analysis, which flags it as "worth acting on regardless"
//! of the bidi work it was written for — and it is: the hazard has no connection
//! to what either crate does.
//!
//! A manifest is a statement of what this crate needs. This test is here because
//! feature unification makes an *incorrect* statement compile, so nothing else
//! would notice it going wrong again.

use std::path::Path;

/// The `[dependencies]` line for `name`, with its continuation lines joined.
fn dependency_declaration(manifest: &str, name: &str) -> String {
    let mut out = String::new();
    let mut depth = 0usize;
    for line in manifest.lines() {
        let trimmed = line.trim_start();
        if depth == 0 {
            if !trimmed.starts_with(name) {
                continue;
            }
            // `unicode-bidi` must not match `unicode-bidi-something`.
            let rest = trimmed[name.len()..].trim_start();
            if !rest.starts_with('=') {
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
        depth += line.matches('[').count() + line.matches('{').count();
        depth = depth.saturating_sub(line.matches(']').count() + line.matches('}').count());
        if depth == 0 && !out.is_empty() {
            break;
        }
    }
    out
}

#[test]
fn test_unicode_bidi_features_are_declared_here_and_not_inherited() {
    let manifest =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"))
            .expect("read Cargo.toml");
    let decl = dependency_declaration(&manifest, "unicode-bidi");
    assert!(
        !decl.is_empty(),
        "no `unicode-bidi` dependency line found — if it was removed, delete \
         this test with it"
    );

    // The premise: the declaration turns defaults off, so nothing is implied.
    assert!(
        decl.contains("default-features = false"),
        "this test is about a declaration that opts out of defaults; if that \
         changed, the reasoning below needs revisiting:\n{decl}"
    );

    for feature in ["hardcoded-data", "std"] {
        assert!(
            decl.contains(feature),
            "`{feature}` is required by `BidiInfo::new` / `Level`, which \
             `src/text/bidi.rs` uses. With defaults off it must be named here, \
             not left to arrive through `stringprep`'s copy of the same \
             dependency — cargo unifies features across the graph, so an \
             incorrect declaration still compiles until the crate that was \
             carrying it changes.\n{decl}"
        );
    }
}

#[test]
fn test_code_really_does_use_the_api_behind_those_features() {
    // The control. If `src/` stopped calling into `unicode-bidi`, the assertion
    // above would be pinning a requirement that no longer exists — so this
    // fails first and says so, rather than leaving a stale rule in place.
    let bidi =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/text/bidi.rs"))
            .expect("read src/text/bidi.rs");
    assert!(
        bidi.contains("BidiInfo::new"),
        "the feature requirement above exists because this call does; if the \
         call is gone, revisit the manifest rather than this test"
    );
}
