//! Comments in the signing code describe the work, not a plan by item number.
//!
//! A comment that cites "plan §4.1" or "TODO #7" points at a document that is
//! not in the tree, so it tells the next reader nothing; the house rules keep
//! issue and plan numbers out of source comments.

use std::path::Path;

fn sources_under(dir: &Path, found: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("read dir") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            sources_under(&path, found);
        } else if path.extension().is_some_and(|e| e == "rs") {
            found.push(path);
        }
    }
}

#[test]
fn test_signature_sources_do_not_cite_a_plan_by_item_number() {
    let mut files = Vec::new();
    sources_under(Path::new("src/signatures"), &mut files);
    files.push("tests/pades_ltv.rs".into());
    let banned = ["feature plan", "plan §", "plan Q", "TODO #"];
    let mut hits = Vec::new();
    for file in files {
        let text = std::fs::read_to_string(&file).expect("read source");
        for (n, line) in text.lines().enumerate() {
            if banned.iter().any(|b| line.contains(b)) {
                hits.push(format!("{}:{}: {}", file.display(), n + 1, line.trim()));
            }
        }
    }
    assert!(hits.is_empty(), "comments cite a plan by number:\n{}", hits.join("\n"));
}
