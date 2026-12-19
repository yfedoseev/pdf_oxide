//! A PDF the writer makes is accepted by independent readers: `qpdf --check`
//! finds no damage, `pdftotext` reads its text, and `mutool info` opens it.

mod common;

use common::oracles::{run, tool};
use pdf_oxide::writer::DocumentBuilder;
use std::ffi::OsStr;

/// The page written to a file of its own for the test named `name`: the tests
/// run in parallel threads, and a reader must not see another test's half
/// written file.
fn written(name: &str) -> std::path::PathBuf {
    let mut builder = DocumentBuilder::new();
    builder
        .a4_page()
        .font("Helvetica", 12.0)
        .at(72.0, 720.0)
        .text("Independent readers agree")
        .rect(72.0, 600.0, 200.0, 80.0)
        .done();
    let bytes = builder.build().expect("build");
    let path =
        std::env::temp_dir().join(format!("pdf_oxide_oracle_{}_{name}.pdf", std::process::id()));
    std::fs::write(&path, bytes).expect("write");
    path
}

#[test]
fn test_qpdf_finds_no_damage_in_a_written_pdf() {
    let Some(qpdf) = tool("qpdf") else { return };
    let path = written("qpdf");
    let (status, out) = run(&qpdf, &[OsStr::new("--check"), path.as_os_str()]);
    let _ = std::fs::remove_file(&path);
    assert!(status.success(), "qpdf --check: {out}");
}

#[test]
fn test_pdftotext_reads_the_text_of_a_written_pdf() {
    let Some(pdftotext) = tool("pdftotext") else {
        return;
    };
    let path = written("pdftotext");
    let (status, out) = run(&pdftotext, &[path.as_os_str(), OsStr::new("-")]);
    let _ = std::fs::remove_file(&path);
    assert!(status.success());
    assert!(out.contains("Independent readers agree"), "{out:?}");
}

#[test]
fn test_mutool_opens_a_written_pdf() {
    let Some(mutool) = tool("mutool") else { return };
    let path = written("mutool");
    let (status, out) = run(&mutool, &[OsStr::new("info"), path.as_os_str()]);
    let _ = std::fs::remove_file(&path);
    assert!(status.success(), "mutool info: {out}");
}
