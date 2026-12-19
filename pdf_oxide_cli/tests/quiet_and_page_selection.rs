//! `--quiet` silences every status line, and `delete --pages` counts each
//! page once.
//!
//! `--quiet` is documented as "Suppress all non-essential output", but it
//! gated only the timing line; every "Saved to…" / "Deleted…" line still went
//! to stderr. And `delete` compared the requested page count, duplicates
//! included, against the document's before removing duplicates, so `--pages
//! 1,1` on a two-page file was refused as deleting every page.
//!
//! Spawns the built `pdf-oxide` binary on a synthetic two-page PDF.

use std::path::{Path, PathBuf};
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_pdf-oxide")
}

fn two_pages(dir: &Path) -> PathBuf {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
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
    let path = dir.join("two.pdf");
    std::fs::write(&path, pdf).unwrap();
    path
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("pdfox_cli_{}_{}", tag, std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn test_delete_counts_a_repeated_page_once() {
    let dir = tmp("del_dup");
    let file = two_pages(&dir);
    let res = Command::new(bin())
        .args(["delete", "--pages", "1,1", "-o"])
        .arg(dir.join("out.pdf"))
        .arg(&file)
        .output()
        .expect("spawn pdf-oxide");
    let stderr = String::from_utf8_lossy(&res.stderr).into_owned();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(res.status.success(), "delete --pages 1,1 of two pages failed: {stderr}");
}

#[test]
fn test_quiet_silences_status_lines() {
    let dir = tmp("quiet");
    let file = two_pages(&dir);
    let res = Command::new(bin())
        .args(["--quiet", "rotate", "--degrees", "90", "-o"])
        .arg(dir.join("out.pdf"))
        .arg(&file)
        .output()
        .expect("spawn pdf-oxide");
    let stderr = String::from_utf8_lossy(&res.stderr).into_owned();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(res.status.success(), "rotate failed: {stderr}");
    assert!(stderr.is_empty(), "--quiet still printed: {stderr}");
}
