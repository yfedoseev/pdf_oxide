//! A command given no `-o` writes beside its input, not into the working
//! directory.
//!
//! Most commands name a default output after the input and put it in the
//! input's directory. `metadata`, `forms --fill`, `forms --export` and `create`
//! built a bare file name instead, so `metadata /data/doc.pdf --title X` wrote
//! `doc_metadata.pdf` into whatever directory the command was run from.
//!
//! Spawns the built `pdf-oxide` binary from one temporary directory on inputs
//! in another, and checks where each output lands.

use std::path::{Path, PathBuf};
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_pdf-oxide")
}

/// One page with a single text field named `name`.
fn form(dir: &Path) -> PathBuf {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R] >>",
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /Rect [72 700 272 720] /P 3 0 R >>",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let path = dir.join("doc.pdf");
    std::fs::write(&path, pdf).unwrap();
    path
}

#[test]
fn test_default_outputs_land_beside_the_input() {
    let root = std::env::temp_dir().join(format!("pdfox_cli_beside_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (input_dir, cwd) = (root.join("input"), root.join("cwd"));
    std::fs::create_dir_all(&input_dir).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();
    let pdf = form(&input_dir);
    let notes = input_dir.join("notes.txt");
    std::fs::write(&notes, "hello").unwrap();

    let runs: [(&[&str], &Path, &str); 4] = [
        (&["metadata", "--title", "X"], &pdf, "doc_metadata.pdf"),
        (&["forms", "--fill", "name=Ada"], &pdf, "doc_filled.pdf"),
        (&["forms", "--export", "fdf"], &pdf, "doc.fdf"),
        (&["create", "--from", "text"], &notes, "notes.pdf"),
    ];
    let mut failures = Vec::new();
    for (args, input, expected) in runs {
        let res = Command::new(bin())
            .current_dir(&cwd)
            .args(args)
            .arg(input)
            .output()
            .expect("spawn pdf-oxide");
        if !res.status.success() {
            failures.push(format!("{args:?}: failed: {}", String::from_utf8_lossy(&res.stderr)));
        } else if !input_dir.join(expected).exists() {
            let in_cwd = cwd.join(expected).exists();
            failures.push(format!("{args:?}: {expected} not beside the input (in cwd: {in_cwd})"));
        }
    }
    let _ = std::fs::remove_dir_all(&root);
    assert!(failures.is_empty(), "{failures:#?}");
}
