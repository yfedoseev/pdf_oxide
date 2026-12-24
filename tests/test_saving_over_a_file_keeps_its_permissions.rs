//! Saving over a file keeps who may read it, and writes no file but its own.
//!
//! A save goes through a temporary renamed over the destination. The temporary
//! was created with the umask's mode, so a private file saved in place became
//! readable by everyone, and its name was built from the destination's and the
//! process id, so a link planted there made the save write what it points to.
#![cfg(unix)]

mod common;

use common::one_page;
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::Path;

fn page() -> Vec<u8> {
    one_page("BT /F1 12 Tf 72 720 Td (private) Tj ET")
}

fn mode(path: &Path) -> u32 {
    std::fs::metadata(path).unwrap().permissions().mode() & 0o777
}

fn write_with_mode(path: &Path, bytes: &[u8], mode: u32) {
    std::fs::write(path, bytes).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
}

#[test]
fn test_a_save_over_a_file_keeps_its_mode() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("private.pdf");
    // Two modes, so no umask gives both by itself.
    for kept in [0o600, 0o640] {
        for incremental in [false, true] {
            write_with_mode(&path, &page(), kept);
            let mut editor = DocumentEditor::open(&path).unwrap();
            let options = SaveOptions {
                incremental,
                ..SaveOptions::full_rewrite()
            };
            editor.save_with_options(&path, options).unwrap();
            assert_eq!(mode(&path), kept, "incremental: {incremental}");
        }
    }
}

#[test]
fn test_a_link_planted_at_the_old_temporary_name_is_not_written_through() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out.pdf");
    let other = dir.path().join("other");
    std::fs::write(&other, b"not a PDF").unwrap();
    symlink(
        &other,
        dir.path()
            .join(format!(".out.pdf.{}.tmp", std::process::id())),
    )
    .unwrap();

    let mut editor = DocumentEditor::from_bytes(page()).unwrap();
    editor.save(&path).unwrap();

    assert_eq!(std::fs::read(&other).unwrap(), b"not a PDF");
    assert!(std::fs::symlink_metadata(&path).unwrap().is_file());
}

#[test]
fn test_a_link_at_the_destination_is_replaced_and_its_target_kept() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("target.pdf");
    let link = dir.path().join("link.pdf");
    write_with_mode(&target, b"target", 0o600);
    symlink(&target, &link).unwrap();

    let mut editor = DocumentEditor::from_bytes(page()).unwrap();
    editor.save(&link).unwrap();

    assert_eq!(std::fs::read(&target).unwrap(), b"target");
    assert!(std::fs::symlink_metadata(&link).unwrap().is_file());
    assert_eq!(mode(&link), 0o600);
}
