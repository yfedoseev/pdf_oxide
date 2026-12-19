use pdf_oxide::editor::SaveOptions;
use std::path::Path;

pub fn run(
    file: &Path,
    forms: bool,
    annotations: bool,
    output: Option<&Path>,
    password: Option<&str>,
) -> pdf_oxide::Result<()> {
    let mut editor = super::open_editor(file, password)?;

    // Default to annotations if neither flag is set
    let do_annotations = annotations || !forms;
    let do_forms = forms;

    if do_annotations {
        editor.flatten_all_annotations()?;
        status!("Flattened annotations");
    }

    if do_forms {
        editor.flatten_forms()?;
        status!("Flattened form fields");
    }

    let out_path = output
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| super::output_beside(file, "_flattened.pdf"));

    editor.save_with_options(
        &out_path,
        SaveOptions {
            compress: true,
            garbage_collect: true,
            ..Default::default()
        },
    )?;

    status!("Saved to {}", out_path.display());

    Ok(())
}
