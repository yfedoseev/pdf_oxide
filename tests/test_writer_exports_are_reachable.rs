//! The writer's exported builders are reachable from a public call.
//!
//! `LayerBuilder`, `LayerMembership`, `LinearGradientBuilder` and `XmpWriter`
//! were exported and referenced nowhere but their own `pub use` lines, so a
//! user reading the API concluded the library wrote layers, gradients and XMP
//! while nothing could put them in a file. Each now has a path to a
//! produced document; this pins that each is used by library code outside the
//! module that defines it, so the surface cannot drift back into being
//! exported and unreachable.

use std::path::Path;

fn source_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("read src") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            source_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn test_each_named_builder_is_used_outside_its_own_module() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    source_files(&root.join("src"), &mut files);
    for (name, home) in [
        ("LayerBuilder", "src/writer/layers.rs"),
        ("LayerMembership", "src/writer/layers.rs"),
        ("LinearGradientBuilder", "src/writer/shading.rs"),
        ("XmpWriter", "src/writer/xmp_metadata.rs"),
    ] {
        let users: Vec<String> = files
            .iter()
            .filter(|p| !p.ends_with(home) && !p.ends_with("src/writer/mod.rs"))
            .filter(|p| {
                std::fs::read_to_string(p)
                    .map(|s| s.contains(name))
                    .unwrap_or(false)
            })
            .map(|p| p.strip_prefix(root).unwrap().display().to_string())
            .collect();
        assert!(
            !users.is_empty(),
            "{name} is exported but no library code outside {home} uses it"
        );
    }
}
