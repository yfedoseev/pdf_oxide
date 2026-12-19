// Locating a third-party document for a corpus-gated test.
//
// The project's regression corpora are private and are not distributed
// (CONTRIBUTING, "Prove no corpus regression"), and how they are laid out on
// any one machine is nobody's business but that machine's. A gated test
// therefore names the document — `issue9418.pdf`, the file pdf.js ships
// under that name — and nothing else: not the folder it sits in here, not
// the home directory. `PDF_OXIDE_CORPUS` names the root to look under — or
// several, separated like `PATH` — and the document is found by its file
// name wherever it is beneath them.
//
// Use with the `corpus-tests` feature gate, so the test is ignored where
// there is no corpus and **fails** — never returns quietly — where there is
// one and the document is not in it:
//
// ```ignore
// #[path = "common/corpus.rs"]
// mod corpus;
//
// #[test]
// #[cfg_attr(not(feature = "corpus-tests"), ignore)]
// fn the_reported_page_reads_in_order() {
//     let doc = PdfDocument::open(corpus::document("issue9418.pdf")).unwrap();
//     …
// }
// ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The document with this file name under `$PDF_OXIDE_CORPUS`.
///
/// Panics when the variable is unset or no file of that name exists under
/// any of its roots. When several do — the same public fixture kept in more
/// than one collection — the first in path order is returned, so the choice
/// is stable from run to run.
pub fn document(file_name: &str) -> PathBuf {
    let roots = std::env::var("PDF_OXIDE_CORPUS")
        .expect("PDF_OXIDE_CORPUS must name the corpus root(s) for corpus tests");
    match index(&roots).get(file_name) {
        Some(path) => path.clone(),
        None => panic!("corpus document missing: no {file_name} under {roots}"),
    }
}

/// Every file under the roots, by file name, indexed once per test binary.
fn index(roots: &str) -> &'static HashMap<String, PathBuf> {
    static INDEX: OnceLock<HashMap<String, PathBuf>> = OnceLock::new();
    INDEX.get_or_init(|| {
        let mut files = Vec::new();
        for root in std::env::split_paths(roots) {
            walk(&root, &mut files);
        }
        files.sort();
        let mut by_name = HashMap::new();
        for path in files {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                by_name.entry(name.to_string()).or_insert(path);
            }
        }
        by_name
    })
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let hidden = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with('.'));
        if hidden {
            continue;
        }
        if path.is_dir() {
            walk(&path, out);
        } else {
            out.push(path);
        }
    }
}
