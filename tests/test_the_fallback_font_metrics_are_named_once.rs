//! The ascent and descent given to a character whose font supplies no metrics
//! are one named pair (`DEFAULT_ASCENT_EM`, `DEFAULT_DESCENT_EM` in
//! `src/layout/text_block.rs`). Every place that builds a character box or
//! font metrics without the font's own uses that pair, so the boxes agree; a
//! copy of the numbers elsewhere would drift from it.

use std::path::Path;

fn rust_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("read src") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn test_no_source_file_writes_the_fallback_ascent_or_descent_as_a_number() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    // The fallback as a field value or an `unwrap_or` default, written out.
    let patterns = [
        "ascent: 0.95",
        "descent: -0.35",
        ".unwrap_or(0.95)",
        ".unwrap_or(-0.35)",
        "unwrap_or((0.95, -0.35))",
    ];
    let mut found = Vec::new();
    for file in &files {
        let text = std::fs::read_to_string(file).expect("read");
        for (n, line) in text.lines().enumerate() {
            if line.trim_start().starts_with("//") {
                continue;
            }
            if patterns.iter().any(|p| line.contains(p)) {
                found.push(format!("{}:{}: {}", file.display(), n + 1, line.trim()));
            }
        }
    }
    assert!(
        found.is_empty(),
        "use DEFAULT_ASCENT_EM / DEFAULT_DESCENT_EM instead of the numbers:\n{}",
        found.join("\n")
    );
}
