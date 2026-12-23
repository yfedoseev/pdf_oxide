use std::sync::atomic::{AtomicBool, Ordering};

static QUIET: AtomicBool = AtomicBool::new(false);

/// Set by `--quiet`: status lines ("Saved to …") are not printed.
pub fn set_quiet(quiet: bool) {
    QUIET.store(quiet, Ordering::Relaxed);
}

/// Whether `--quiet` is in effect.
pub fn quiet() -> bool {
    QUIET.load(Ordering::Relaxed)
}

/// Print a status line to stderr unless `--quiet` is in effect. Results,
/// warnings and errors are not status lines and are printed regardless.
macro_rules! status {
    ($($arg:tt)*) => {
        if !$crate::cli::commands::quiet() {
            eprintln!($($arg)*);
        }
    };
}

pub mod auto;
pub mod bookmarks;
pub mod classify;
pub mod compress;
pub mod create;
pub mod crop;
pub mod decrypt;
pub mod delete;
pub mod encrypt;
pub mod flatten;
pub mod forms;
pub mod html;
pub mod images;
pub mod info;
pub mod markdown;
pub mod merge;
pub mod metadata;
pub mod models;
pub mod paths;
pub mod redact;
pub mod render;
pub mod reorder;
pub mod rotate;
pub mod search;
pub mod split;
pub mod text;
pub mod watermark;

use pdf_oxide::PdfDocument;
use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// Open a PDF, optionally authenticating with a password.
pub fn open_doc(path: &Path, password: Option<&str>) -> pdf_oxide::Result<PdfDocument> {
    let doc = PdfDocument::open(path)?;
    if let Some(pw) = password {
        doc.authenticate(pw.as_bytes())?;
    }
    Ok(doc)
}

/// Open a PDF for editing, authenticating with the password first.
///
/// `DocumentEditor::open` never authenticates, so every editing command that
/// used it failed on an encrypted file however `--password` was given. The
/// editor is built from the authenticated document instead.
pub fn open_editor(
    path: &Path,
    password: Option<&str>,
) -> pdf_oxide::Result<pdf_oxide::editor::DocumentEditor> {
    pdf_oxide::editor::DocumentEditor::from_document(open_doc(path, password)?)
}

/// Parse a `--color`/`--fill` value `R,G,B` into DeviceRGB components.
///
/// Each component is a number from 0 to 1 (ISO 32000-1:2008 §8.6.4.2: "each
/// component shall be specified by a number in the range 0.0 to 1.0"). A value
/// that does not parse, or falls outside that range, is an error naming the
/// flag, never a component quietly set to 0.
pub fn parse_rgb(flag: &str, value: &str) -> pdf_oxide::Result<[f32; 3]> {
    let bad = || {
        pdf_oxide::Error::InvalidOperation(format!(
            "{flag} '{value}' must be three numbers from 0 to 1, R,G,B (e.g. '0.8,0,0')"
        ))
    };
    let parts = value
        .split(',')
        .map(|p| p.trim().parse::<f32>().map_err(|_| bad()))
        .collect::<pdf_oxide::Result<Vec<_>>>()?;
    match parts[..] {
        [r, g, b] if [r, g, b].iter().all(|c| (0.0..=1.0).contains(c)) => Ok([r, g, b]),
        _ => Err(bad()),
    }
}

/// Get page indices to process: either from --pages flag or all pages.
pub fn resolve_pages(pages_arg: Option<&str>, page_count: usize) -> pdf_oxide::Result<Vec<usize>> {
    match pages_arg {
        Some(ranges) => super::pages::parse_page_ranges(ranges, page_count)
            .map_err(pdf_oxide::Error::InvalidOperation),
        None => Ok((0..page_count).collect()),
    }
}

/// Default output path for a single-file binary command, placed beside the input.
///
/// `suffix` should include both the tag and extension, e.g. `"_watermarked.pdf"`.
/// Result lands in the same directory as `input`, never in cwd. For a bare
/// filename like `"doc.pdf"` with no parent, the result is `"doc_watermarked.pdf"`
/// in cwd (matching the input's implicit location).
pub(super) fn output_beside(input: &Path, suffix: &str) -> PathBuf {
    let dir = input
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    dir.join(format!("{stem}{suffix}"))
}

/// Default output directory for a command that writes multiple files (e.g. split).
///
/// Returns the parent directory of `input`, or `"."` for bare filenames.
pub(super) fn output_dir_beside(input: &Path) -> PathBuf {
    input
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .to_path_buf()
}

/// `text` as it is printed to stdout. Text taken from a document may hold
/// control characters, which a terminal acts on: it can be retitled, or shown
/// other text than the document has. When stdout is a terminal they are
/// dropped, newline and tab excepted; a file or a pipe gets `text` as it is.
pub fn for_stdout(text: &str) -> Cow<'_, str> {
    shown(text, is_terminal::is_terminal(std::io::stdout()))
}

fn shown(text: &str, terminal: bool) -> Cow<'_, str> {
    // `char::is_control` is C0, DEL and C1.
    let acted_on = |c: char| c.is_control() && !matches!(c, '\n' | '\t');
    if terminal && text.contains(acted_on) {
        Cow::Owned(text.chars().filter(|&c| !acted_on(c)).collect())
    } else {
        Cow::Borrowed(text)
    }
}

/// Write output to file or stdout.
pub fn write_output(content: &str, output: Option<&Path>) -> pdf_oxide::Result<()> {
    use std::io::Write;
    match output {
        Some(path) => Ok(std::fs::write(path, content)?),
        None => {
            let content = for_stdout(content);
            let stdout = std::io::stdout();
            let mut handle = stdout.lock();
            handle.write_all(content.as_bytes())?;
            // Ensure trailing newline for terminal
            if !content.ends_with('\n') {
                handle.write_all(b"\n")?;
            }
            Ok(())
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Page text can carry an escape sequence. A terminal is given the text
    /// without its control characters, anything else every byte of it.
    #[test]
    fn test_control_characters_reach_a_pipe_and_not_a_terminal() {
        let text = "a\u{1b}]0;title\u{7}\u{1b}[31mb\r\u{8}\u{7f}\u{9b}2J\tc\u{e9}\u{65e5}\n\0";
        assert_eq!(shown(text, true), "a]0;title[31mb2J\tc\u{e9}\u{65e5}\n");
        assert_eq!(shown(text, false), text);
        assert!(matches!(shown("plain\ttext\n", true), Cow::Borrowed(_)));
    }

    #[test]
    fn output_beside_subdir() {
        let p = output_beside(Path::new("/some/dir/doc.pdf"), "_watermarked.pdf");
        assert_eq!(p, PathBuf::from("/some/dir/doc_watermarked.pdf"));
    }

    #[test]
    fn output_beside_bare_filename() {
        let p = output_beside(Path::new("doc.pdf"), "_compressed.pdf");
        assert_eq!(p, PathBuf::from("./doc_compressed.pdf"));
    }

    #[test]
    fn output_beside_root_level() {
        let p = output_beside(Path::new("/doc.pdf"), "_rotated.pdf");
        assert_eq!(p, PathBuf::from("/doc_rotated.pdf"));
    }

    #[test]
    fn output_dir_beside_subdir() {
        let p = output_dir_beside(Path::new("/some/dir/doc.pdf"));
        assert_eq!(p, PathBuf::from("/some/dir"));
    }

    /// A one-page PDF encrypted with user password `user`, written to `dir`.
    fn encrypted_pdf(dir: &Path) -> PathBuf {
        use pdf_oxide::editor::{DocumentEditor, EncryptionConfig, SaveOptions};
        let content = "BT /F1 12 Tf 72 720 Td (hello) Tj ET";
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
        let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
        let bytes = editor
            .save_to_bytes_with_options(SaveOptions::with_encryption(EncryptionConfig::new(
                "user", "owner",
            )))
            .unwrap();
        let path = dir.join("locked.pdf");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// Every command that edits a file uses the `--password` it is given. The
    /// editing commands opened the file with `DocumentEditor::open`, which
    /// never authenticates — some after authenticating a throwaway document
    /// first, some after discarding the password outright — so on an
    /// encrypted file each failed with "requires a password" however the
    /// password was supplied.
    #[test]
    fn test_editing_commands_use_the_password_they_are_given() {
        let dir = std::env::temp_dir().join(format!("pdf_oxide_cli_pw_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = encrypted_pdf(&dir);
        let out = |name: &str| dir.join(name);
        let pw = Some("user");
        let results = [
            ("decrypt", decrypt::run(&file, "user", Some(&out("d.pdf")))),
            ("compress", compress::run(&file, Some(&out("c.pdf")), pw)),
            ("flatten", flatten::run(&file, true, false, Some(&out("f.pdf")), pw)),
            ("rotate", rotate::run(&file, 90, None, Some(&out("r.pdf")), pw)),
            ("reorder", reorder::run(&file, "1", Some(&out("o.pdf")), pw)),
            ("crop", crop::run(&file, "10,10,10,10", None, Some(&out("p.pdf")), pw)),
            (
                "metadata",
                metadata::run(
                    &file,
                    Some("T"),
                    None,
                    None,
                    None,
                    false,
                    Some(&out("m.pdf")),
                    pw,
                    false,
                ),
            ),
            (
                "watermark",
                watermark::run(&file, "W", 0.3, 45.0, 24.0, None, None, Some(&out("w.pdf")), pw),
            ),
        ];
        let _ = std::fs::remove_dir_all(&dir);
        let failed: Vec<String> = results
            .into_iter()
            .filter_map(|(name, r)| r.err().map(|e| format!("{name}: {e}")))
            .collect();
        assert!(failed.is_empty(), "commands ignored --password: {failed:#?}");
    }

    /// A page range past the document is refused before it is expanded: the
    /// parser pushed every page of `start..=end` into a list first, so
    /// `--pages 1-4000000000` asked for 32 GB. The range here is safe to run
    /// before the fix and far past a one-page document.
    #[test]
    fn test_a_range_past_the_document_is_refused_before_it_is_expanded() {
        // The least of three: expanding the range is slow each time, a machine
        // that stops for half a second is not.
        let least = (0..3)
            .map(|_| {
                let started = std::time::Instant::now();
                let err = match resolve_pages(Some("1-100000000"), 1) {
                    Ok(pages) => panic!("a one-page document gave {} pages", pages.len()),
                    Err(e) => e.to_string(),
                };
                assert!(err.contains("out of range"), "{err}");
                started.elapsed()
            })
            .min()
            .expect("three runs");
        assert!(
            least < std::time::Duration::from_millis(500),
            "the range was expanded before it was checked ({least:?})"
        );
    }

    /// `split --pages` naming a page the document does not have is an error.
    /// It removed every page for an index past the end and saved the result —
    /// `/Count 0 /Kids []` beside an orphaned page, a page tree the spec does
    /// not allow — and reported "Saved page 5" with exit 0.
    #[test]
    fn test_split_of_a_page_past_the_document_is_an_error() {
        let dir = std::env::temp_dir().join(format!("pdf_oxide_cli_split_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let plain = dir.join("plain.pdf");
        let file = encrypted_pdf(&dir);
        let bytes = super::decrypt::run(&file, "user", Some(&plain));
        assert!(bytes.is_ok(), "fixture: {bytes:?}");
        let result =
            split::run(&plain, Some("5"), Some(&dir), None, false, None, 1, false, false, false);
        let _ = std::fs::remove_dir_all(&dir);
        let err = result
            .expect_err("page 5 of a one-page document")
            .to_string();
        assert!(err.contains("out of range"), "{err}");
    }

    /// `crop --margins` wider than the page is an error, not an inverted
    /// `/CropBox` written with exit 0.
    #[test]
    fn test_crop_margins_wider_than_the_page_are_an_error() {
        let dir = std::env::temp_dir().join(format!("pdf_oxide_cli_crop_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = encrypted_pdf(&dir);
        let result =
            crop::run(&file, "5000,5000,5000,5000", None, Some(&dir.join("c.pdf")), Some("user"));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(result.is_err(), "an inverted crop box was written");
    }

    /// `merge --password` opens an encrypted source with the password and
    /// merges its readable page; the merged page's text is the source's.
    #[test]
    fn test_merge_uses_the_password_it_is_given() {
        let dir = std::env::temp_dir().join(format!("pdf_oxide_cli_merge_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = encrypted_pdf(&dir);
        let out = dir.join("merged.pdf");
        let result = merge::run(&[file.clone(), file], Some(&out), Some("user"));
        let text = result.and_then(|()| {
            let doc = pdf_oxide::PdfDocument::open(&out)?;
            doc.extract_text(1)
        });
        let _ = std::fs::remove_dir_all(&dir);
        assert!(text.as_ref().is_ok_and(|t| t.contains("hello")), "merged page 2: {text:?}");
    }

    /// `watermark --color` with a component that is not a number, or is
    /// outside 0..1, is an error, not a silent black.
    #[test]
    fn test_watermark_color_that_does_not_parse_is_an_error() {
        let dir = std::env::temp_dir().join(format!("pdf_oxide_cli_wmc_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = encrypted_pdf(&dir);
        let out = dir.join("w.pdf");
        let run = |color| {
            watermark::run(&file, "X", 0.3, 45.0, 48.0, Some(color), None, Some(&out), Some("user"))
        };
        let (named, too_bright, good) = (run("red,0,0"), run("2,0,0"), run("0.8,0,0"));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(named.is_err(), "'red,0,0' was accepted");
        assert!(too_bright.is_err(), "'2,0,0' was accepted");
        assert!(good.is_ok(), "'0.8,0,0' was refused: {good:?}");
    }

    #[test]
    fn output_dir_beside_bare_filename() {
        let p = output_dir_beside(Path::new("doc.pdf"));
        assert_eq!(p, PathBuf::from("."));
    }
}
