use pdf_oxide::editor::SaveOptions;
use pdf_oxide::redaction::{OcgPolicy, RedactionOptions};
use std::path::Path;

#[allow(clippy::too_many_arguments)]
pub fn run(
    file: &Path,
    title: Option<&str>,
    author: Option<&str>,
    subject: Option<&str>,
    keywords: Option<&str>,
    strip: bool,
    output: Option<&Path>,
    password: Option<&str>,
    json: bool,
) -> pdf_oxide::Result<()> {
    let is_write =
        strip || title.is_some() || author.is_some() || subject.is_some() || keywords.is_some();

    let mut editor = super::open_editor(file, password)?;

    if !is_write {
        // Read-only: print current metadata
        let info = editor.get_info()?;

        if json {
            let json_out = serde_json::json!({
                "file": file.display().to_string(),
                "title": info.title,
                "author": info.author,
                "subject": info.subject,
                "keywords": info.keywords,
                "creator": info.creator,
                "producer": info.producer,
                "creation_date": info.creation_date,
                "mod_date": info.mod_date,
            });
            super::write_output(&serde_json::to_string_pretty(&json_out).unwrap(), None)?;
        } else {
            println!("File:          {}", file.display());
            if let Some(t) = &info.title {
                println!("Title:         {}", super::for_stdout(t));
            }
            if let Some(a) = &info.author {
                println!("Author:        {}", super::for_stdout(a));
            }
            if let Some(s) = &info.subject {
                println!("Subject:       {}", super::for_stdout(s));
            }
            if let Some(k) = &info.keywords {
                println!("Keywords:      {}", super::for_stdout(k));
            }
            if let Some(c) = &info.creator {
                println!("Creator:       {}", super::for_stdout(c));
            }
            if let Some(p) = &info.producer {
                println!("Producer:      {}", super::for_stdout(p));
            }
            if let Some(d) = &info.creation_date {
                println!("Created:       {}", super::for_stdout(d));
            }
            if let Some(d) = &info.mod_date {
                println!("Modified:      {}", super::for_stdout(d));
            }
        }
        return Ok(());
    }

    // Write mode
    if strip {
        // An empty /Info alone would leave the title and author in the XMP
        // packet, and what pages and images say of themselves.
        let mut only_metadata = RedactionOptions::default();
        only_metadata.remove_javascript = false;
        only_metadata.remove_embedded_files = false;
        only_metadata.optional_content = OcgPolicy::Keep;
        editor.sanitize_document(only_metadata)?;
        status!("Stripped the document's metadata; what is inside an image's own data stays");
    } else {
        if let Some(t) = title {
            editor.set_title(t);
        }
        if let Some(a) = author {
            editor.set_author(a);
        }
        if let Some(s) = subject {
            editor.set_subject(s);
        }
        if let Some(k) = keywords {
            editor.set_keywords(k);
        }
    }

    let out_path = output
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| super::output_beside(file, "_metadata.pdf"));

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
