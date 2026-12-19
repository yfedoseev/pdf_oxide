use std::fmt::Write as _;
use std::path::Path;

pub fn run(
    file: &Path,
    output: Option<&Path>,
    password: Option<&str>,
    json: bool,
) -> pdf_oxide::Result<()> {
    let doc = super::open_doc(file, password)?;
    let page_count = doc.page_count()?;
    let (major, minor) = doc.version();

    let mut editor = super::open_editor(file, password)?;
    let info = editor.get_info()?;

    if json {
        let json_out = serde_json::json!({
            "file": file.display().to_string(),
            "pages": page_count,
            "version": format!("{major}.{minor}"),
            "title": info.title,
            "author": info.author,
            "subject": info.subject,
            "keywords": info.keywords,
            "creator": info.creator,
            "producer": info.producer,
            "creation_date": info.creation_date,
            "mod_date": info.mod_date,
        });
        let out = serde_json::to_string_pretty(&json_out).unwrap();
        super::write_output(&out, output)?;
    } else {
        let mut out = String::new();
        let _ = writeln!(out, "File:          {}", file.display());
        let _ = writeln!(out, "PDF version:   {major}.{minor}");
        let _ = writeln!(out, "Pages:         {page_count}");
        if let Some(t) = &info.title {
            let _ = writeln!(out, "Title:         {t}");
        }
        if let Some(a) = &info.author {
            let _ = writeln!(out, "Author:        {a}");
        }
        if let Some(s) = &info.subject {
            let _ = writeln!(out, "Subject:       {s}");
        }
        if let Some(k) = &info.keywords {
            let _ = writeln!(out, "Keywords:      {k}");
        }
        if let Some(c) = &info.creator {
            let _ = writeln!(out, "Creator:       {c}");
        }
        if let Some(p) = &info.producer {
            let _ = writeln!(out, "Producer:      {p}");
        }
        if let Some(d) = &info.creation_date {
            let _ = writeln!(out, "Created:       {d}");
        }
        if let Some(d) = &info.mod_date {
            let _ = writeln!(out, "Modified:      {d}");
        }
        super::write_output(&out, output)?;
    }

    Ok(())
}
