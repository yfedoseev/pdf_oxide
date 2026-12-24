//! CLI integration for #482 `split --by-bookmarks`.
//!
//! Spawns the built `pdf-oxide` binary (no extra dev-deps — the plan
//! §9.7 std::process::Command fallback). Deterministic via a contract
//! disjunction on the real fixture, plus a backward-compat regression
//! that plain `split` still produces per-page files after the run()
//! signature change.

use std::path::PathBuf;
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_pdf-oxide")
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/outline.pdf")
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("pdfox_cli_{}_{}", tag, std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn split_by_bookmarks_runs_and_is_well_formed_or_specific_error() {
    let out = tmp("bm");
    let res = Command::new(bin())
        .arg("--output")
        .arg(&out)
        .arg("split")
        .arg("--by-bookmarks")
        .arg(fixture())
        .output()
        .expect("spawn pdf-oxide");

    if res.status.success() {
        let pdfs: Vec<_> = std::fs::read_dir(&out)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("pdf"))
            .collect();
        assert!(!pdfs.is_empty(), "success must write >=1 PDF");
        for p in &pdfs {
            let b = std::fs::read(p).unwrap();
            assert!(b.starts_with(b"%PDF-"), "written file is a PDF: {}", p.display());
        }
    } else {
        let err = String::from_utf8_lossy(&res.stderr);
        assert!(
            err.contains("outline") || err.contains("bookmark") || err.contains("split point"),
            "non-zero exit must explain the bookmark/outline failure; stderr: {err}"
        );
    }
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn plain_split_still_per_page_backward_compat() {
    let out = tmp("plain");
    let res = Command::new(bin())
        .arg("--output")
        .arg(&out)
        .arg("split")
        .arg(fixture())
        .output()
        .expect("spawn pdf-oxide");
    assert!(res.status.success(), "legacy per-page split must still succeed");
    let n = std::fs::read_dir(&out)
        .unwrap()
        .filter(|e| {
            e.as_ref()
                .ok()
                .and_then(|e| {
                    e.path()
                        .extension()
                        .and_then(|x| x.to_str())
                        .map(|x| x == "pdf")
                })
                .unwrap_or(false)
        })
        .count();
    assert!(n >= 1, "legacy split must produce per-page PDFs");
    let _ = std::fs::remove_dir_all(&out);
}

/// A one-page PDF whose only bookmark is titled `Report`.
fn bookmarked_pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Outlines 4 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>",
        "<< /Type /Outlines /First 5 0 R /Last 5 0 R /Count 1 >>",
        "<< /Title (Report) /Parent 4 0 R /Dest [3 0 R /Fit] >>",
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
    pdf
}

/// By default the segments land beside the input, under names the document
/// chose: a file there is replaced only with `--force`.
#[test]
fn test_split_by_bookmarks_replaces_a_file_only_with_force() {
    let dir = tmp("bm_force");
    let input = dir.join("download.pdf");
    std::fs::write(&input, bookmarked_pdf()).unwrap();
    let theirs = dir.join("Report.pdf");
    std::fs::write(&theirs, b"mine").unwrap();
    let split = |extra: &[&str]| {
        Command::new(bin())
            .args(["split", "--by-bookmarks"])
            .args(extra)
            .arg(&input)
            .output()
            .expect("spawn pdf-oxide")
    };

    let refused = split(&[]);
    let kept = std::fs::read(&theirs).unwrap();
    let forced = split(&["--force"]);
    let replaced = std::fs::read(&theirs).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let err = String::from_utf8_lossy(&refused.stderr);
    assert!(!refused.status.success(), "a file was in the way");
    assert!(err.contains("Report.pdf") && err.contains("--force"), "{err}");
    assert_eq!(kept, b"mine");
    assert!(forced.status.success(), "{}", String::from_utf8_lossy(&forced.stderr));
    assert!(replaced.starts_with(b"%PDF-"));
}
