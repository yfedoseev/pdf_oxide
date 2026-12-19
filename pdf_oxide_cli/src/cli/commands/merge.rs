use std::path::Path;

/// Merge `files` into `-o`. `password` opens every file that needs one — the
/// first, which the others are appended to, and each source.
pub fn run(
    files: &[std::path::PathBuf],
    output: Option<&Path>,
    password: Option<&str>,
) -> pdf_oxide::Result<()> {
    if files.len() < 2 {
        return Err(pdf_oxide::Error::InvalidOperation(
            "Merge requires at least 2 PDF files".to_string(),
        ));
    }

    // Validate output flag up front so we fail before opening any file.
    let out_path = output.ok_or_else(|| {
        pdf_oxide::Error::InvalidOperation(
            "Merge requires -o/--output to specify the destination path \
             (e.g. -o merged.pdf). There is no single input file to anchor a default output to."
                .to_string(),
        )
    })?;

    let mut editor = super::open_editor(&files[0], password)?;

    for source in &files[1..] {
        let mut source_doc = super::open_doc(source, password)?;
        let pages_added = editor.merge_from_document(&mut source_doc)?;
        status!("Merged {} pages from {}", pages_added, source.display());
    }

    editor.save(out_path)?;
    status!("Saved to {}", out_path.display());

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn run_without_output_returns_invalid_operation() {
        let files = vec![PathBuf::from("a.pdf"), PathBuf::from("b.pdf")];
        let err = run(&files, None, None).expect_err("merge with no -o should fail");
        match err {
            pdf_oxide::Error::InvalidOperation(msg) => {
                assert!(
                    msg.contains("-o") || msg.contains("--output"),
                    "error should name the missing flag, got: {msg}"
                );
            },
            other => panic!("expected InvalidOperation, got {other:?}"),
        }
    }
}
