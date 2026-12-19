use pdf_oxide::editor::SaveOptions;
use std::path::Path;

pub fn run(file: &Path, output: Option<&Path>, password: Option<&str>) -> pdf_oxide::Result<()> {
    let mut editor = super::open_editor(file, password)?;

    let ext = file.extension().and_then(|s| s.to_str()).unwrap_or("pdf");
    let out_path = output
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| super::output_beside(file, &format!("_compressed.{ext}")));

    let original_size = std::fs::metadata(file).map(|m| m.len()).unwrap_or(0);

    editor.save_with_options(
        &out_path,
        SaveOptions {
            compress: true,
            garbage_collect: true,
            ..Default::default()
        },
    )?;

    let new_size = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);

    status!(
        "Compressed {} -> {} ({} -> {} bytes)",
        file.display(),
        out_path.display(),
        original_size,
        new_size,
    );

    Ok(())
}
