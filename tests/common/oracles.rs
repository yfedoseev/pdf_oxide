//! Independent PDF readers (qpdf, poppler's pdftotext, mupdf's mutool) as
//! test oracles: a file the library writes is judged by another reader.
//!
//! A test asks for a tool with [`tool`]. Locally a missing tool skips the
//! check with a printed reason; with `PDF_OXIDE_ORACLES_REQUIRED=1` (set in
//! the Linux CI job, which installs them) a missing tool fails the test, so
//! CI cannot pass by skipping.

#![allow(dead_code)]

use std::path::PathBuf;

/// The path of `name` on `PATH`, or `None` when it is absent and not
/// required. Panics when it is absent and `PDF_OXIDE_ORACLES_REQUIRED=1`.
pub fn tool(name: &str) -> Option<PathBuf> {
    let found = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(name))
            .find(|candidate| candidate.is_file())
    });
    if found.is_none() {
        if std::env::var("PDF_OXIDE_ORACLES_REQUIRED").as_deref() == Ok("1") {
            panic!("the reference reader `{name}` is required here but is not on PATH");
        }
        eprintln!("skipping the `{name}` check: it is not on PATH");
    }
    found
}

/// Run `tool` with `args`, returning its exit status and standard output.
pub fn run(
    tool: &std::path::Path,
    args: &[&std::ffi::OsStr],
) -> (std::process::ExitStatus, String) {
    let out = std::process::Command::new(tool)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("could not run {}: {e}", tool.display()));
    (out.status, String::from_utf8_lossy(&out.stdout).into_owned())
}
