//! Splitting at bookmarks replaces no file that is already there.
//!
//! The segments are named after the document's bookmarks, so the document
//! chooses the names. The split wrote each with a plain write: a file of the
//! same name in the folder, the input itself included, was silently replaced,
//! and one reached through a symbolic link was written through it.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::split_bookmarks::{
    split_by_bookmarks_to_dir, split_by_bookmarks_to_dir_replacing, SplitByBookmarksOptions,
};
use pdf_oxide::PdfDocument;
use std::path::Path;

/// Two pages, each with a top-level bookmark of the given title.
fn two_bookmarked_pages(first: &str, second: &str) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 10];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R /Outlines 7 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>");
    for (page, content) in [(3, 5), (4, 6)] {
        obj(
            &mut buf,
            &mut off,
            page,
            &format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents {content} 0 R >>"
            ),
        );
        stream(&mut buf, &mut off, content, b"10 10 50 50 re f");
    }
    obj(&mut buf, &mut off, 7, "<< /Type /Outlines /First 8 0 R /Last 9 0 R /Count 2 >>");
    obj(
        &mut buf,
        &mut off,
        8,
        &format!("<< /Title ({first}) /Parent 7 0 R /Next 9 0 R /Dest [3 0 R /Fit] >>"),
    );
    obj(
        &mut buf,
        &mut off,
        9,
        &format!("<< /Title ({second}) /Parent 7 0 R /Prev 8 0 R /Dest [4 0 R /Fit] >>"),
    );
    write_xref(&mut buf, &off);
    buf
}

fn names_in(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[test]
fn test_a_split_into_an_empty_folder_writes_each_segment() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.pdf");
    std::fs::write(&input, two_bookmarked_pages("One", "Two")).unwrap();
    let out = dir.path().join("out");
    let written =
        split_by_bookmarks_to_dir(&input, &out, &SplitByBookmarksOptions::default()).unwrap();
    assert_eq!(written, [out.join("One.pdf"), out.join("Two.pdf")]);
    for path in &written {
        assert_eq!(PdfDocument::open(path).unwrap().page_count().unwrap(), 1);
    }
}

#[test]
fn test_a_file_already_there_fails_the_split_before_anything_is_written() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.pdf");
    std::fs::write(&input, two_bookmarked_pages("One", "Two")).unwrap();
    // The second segment's name: the first must not be written either.
    let theirs = dir.path().join("Two.pdf");
    std::fs::write(&theirs, b"mine").unwrap();

    let err = split_by_bookmarks_to_dir(&input, dir.path(), &SplitByBookmarksOptions::default())
        .expect_err("a file is in the way");
    assert!(err.to_string().contains("Two.pdf"), "{err}");
    assert_eq!(std::fs::read(&theirs).unwrap(), b"mine");
    assert_eq!(names_in(dir.path()), ["Two.pdf", "input.pdf"]);

    split_by_bookmarks_to_dir_replacing(&input, dir.path(), &SplitByBookmarksOptions::default())
        .expect("asked to replace");
    assert!(std::fs::read(&theirs).unwrap().starts_with(b"%PDF-"));
    assert_eq!(names_in(dir.path()), ["One.pdf", "Two.pdf", "input.pdf"]);
}

#[test]
fn test_a_segment_named_as_the_input_never_replaces_it() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("Two.pdf");
    let bytes = two_bookmarked_pages("One", "Two");
    std::fs::write(&input, &bytes).unwrap();
    let opts = SplitByBookmarksOptions::default();
    for split in [
        split_by_bookmarks_to_dir,
        split_by_bookmarks_to_dir_replacing,
    ] {
        let err = split(&input, dir.path(), &opts).expect_err("the input is in the way");
        assert!(err.to_string().contains("input file"), "{err}");
        assert_eq!(std::fs::read(&input).unwrap(), bytes);
        assert_eq!(names_in(dir.path()), ["Two.pdf"]);
    }
}

#[cfg(unix)]
#[test]
fn test_a_link_named_as_a_segment_is_not_written_through() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.pdf");
    std::fs::write(&input, two_bookmarked_pages("One", "Two")).unwrap();
    let elsewhere = dir.path().join("elsewhere");
    std::fs::write(&elsewhere, b"mine").unwrap();
    // One link to a file, and one to a name with nothing there yet.
    std::os::unix::fs::symlink(&elsewhere, dir.path().join("One.pdf")).unwrap();
    std::os::unix::fs::symlink(dir.path().join("absent"), dir.path().join("Two.pdf")).unwrap();

    let opts = SplitByBookmarksOptions::default();
    assert!(split_by_bookmarks_to_dir(&input, dir.path(), &opts).is_err());
    split_by_bookmarks_to_dir_replacing(&input, dir.path(), &opts).unwrap();
    assert_eq!(std::fs::read(&elsewhere).unwrap(), b"mine");
    assert_eq!(names_in(dir.path()), ["One.pdf", "Two.pdf", "elsewhere", "input.pdf"]);
}

#[test]
fn test_titles_that_differ_in_case_alone_name_two_files() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.pdf");
    std::fs::write(&input, two_bookmarked_pages("Notes", "NOTES")).unwrap();
    let out = dir.path().join("out");
    split_by_bookmarks_to_dir(&input, &out, &SplitByBookmarksOptions::default()).unwrap();
    assert_eq!(names_in(&out), ["NOTES (2).pdf", "Notes.pdf"]);
}
