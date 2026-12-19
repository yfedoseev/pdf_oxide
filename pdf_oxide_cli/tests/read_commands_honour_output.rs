//! Read commands write their report to `-o` when it is given.
//!
//! `-o/--output` is a global flag, but `search`, `info`, `bookmarks`, `forms`
//! (listing) and `classify` printed to stdout whatever it said: `search -j -o
//! out.json` exited 0 and created no file. Each now writes to the path, and
//! prints nothing to stdout.
//!
//! Spawns the built `pdf-oxide` binary on a synthetic one-page PDF.

use std::path::{Path, PathBuf};
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_pdf-oxide")
}

fn one_page(dir: &Path) -> PathBuf {
    let content = "BT /F1 12 Tf 72 720 Td (hello world) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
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
    let path = dir.join("one.pdf");
    std::fs::write(&path, pdf).unwrap();
    path
}

#[test]
fn test_read_commands_write_their_report_to_output() {
    let dir = std::env::temp_dir().join(format!("pdfox_cli_readout_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = one_page(&dir);
    let cases: [(&str, &[&str]); 7] = [
        ("search-json", &["-j", "search"]),
        ("search-text", &["search"]),
        ("info-json", &["-j", "info"]),
        ("info-text", &["info"]),
        ("bookmarks-json", &["-j", "bookmarks"]),
        ("forms-json", &["-j", "forms"]),
        ("classify", &["classify"]),
    ];
    let mut failures = Vec::new();
    for (name, args) in cases {
        let out = dir.join(format!("{name}.out"));
        let mut cmd = Command::new(bin());
        cmd.args(args).arg("-o").arg(&out).arg(&file);
        if name.starts_with("search") {
            cmd.arg("hello");
        }
        let res = cmd.output().expect("spawn pdf-oxide");
        let written = std::fs::read_to_string(&out).unwrap_or_default();
        if !res.status.success() {
            failures.push(format!("{name}: failed: {}", String::from_utf8_lossy(&res.stderr)));
        } else if written.trim().is_empty() {
            failures.push(format!("{name}: nothing written to -o"));
        } else if !res.stdout.is_empty() {
            failures.push(format!("{name}: also printed to stdout"));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(failures.is_empty(), "{failures:#?}");
}
