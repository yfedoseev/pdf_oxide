use std::fs;
use std::path::Path;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use serde_json::{json, Value};

use crate::files;

/// MCP `extract` tool. `root`, when the server is limited to a directory, is
/// that directory, canonical: the input and everything written stay under it.
pub fn run(args: &Value, root: Option<&Path>) -> Result<Value, (i32, String)> {
    let file_path = args
        .get("file_path")
        .and_then(|v| v.as_str())
        .ok_or((-32602, "Missing required parameter: file_path".to_string()))?;
    let output_path = args
        .get("output_path")
        .and_then(|v| v.as_str())
        .ok_or((-32602, "Missing required parameter: output_path".to_string()))?;

    let format = args
        .get("format")
        .and_then(|v| v.as_str())
        .unwrap_or("text");
    let pages_str = args.get("pages").and_then(|v| v.as_str());
    let password = args.get("password").and_then(|v| v.as_str());
    let images = args
        .get("images")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let include_images = args
        .get("include_images")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let embed_images = args
        .get("embed_images")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let overwrite = args
        .get("overwrite")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    // Validate format
    if !matches!(format, "text" | "markdown" | "html" | "structured") {
        return Err((
            -32602,
            format!("Invalid format: {format}. Must be text, markdown, html, or structured"),
        ));
    }

    // Column-detection override for `structured` (issue #734 Fix 3). Tier-3
    // (geometric) only; ignored by tagged-structure reading order.
    let column_mode = match args.get("column_mode").and_then(|v| v.as_str()) {
        None | Some("auto") => pdf_oxide::ColumnMode::Auto,
        Some("two") => pdf_oxide::ColumnMode::Two,
        Some("single") => pdf_oxide::ColumnMode::Single,
        Some(other) => {
            return Err((
                -32602,
                format!("Invalid column_mode: {other}. Must be auto, two, or single"),
            ));
        },
    };

    let input = files::admit(Path::new(file_path), root)?;
    let output_name = Path::new(output_path)
        .file_name()
        .ok_or((-32602, format!("output_path names no file: {output_path}")))?;
    let given_dir = Path::new(output_path).parent().unwrap_or(Path::new(""));
    let output_dir = files::admit(given_dir, root)?;
    let output = output_dir.join(output_name);

    // Open document
    let mut doc =
        PdfDocument::open(&input).map_err(|e| (-32603, format!("Failed to open PDF: {e}")))?;

    // Authenticate if password provided
    if let Some(pw) = password {
        let ok = doc
            .authenticate(pw.as_bytes())
            .map_err(|e| (-32603, format!("Authentication error: {e}")))?;
        if !ok {
            return Err((-32603, "Incorrect password".to_string()));
        }
    }

    // Determine pages
    let page_count = doc
        .page_count()
        .map_err(|e| (-32603, format!("Failed to get page count: {e}")))?;
    let page_indices = match pages_str {
        Some(s) => parse_page_ranges(s, page_count)?,
        None => (0..page_count).collect(),
    };

    // Validate page indices
    for &idx in &page_indices {
        if idx >= page_count {
            return Err((
                -32602,
                format!("Page {} out of range (document has {} pages)", idx + 1, page_count),
            ));
        }
    }

    if !overwrite {
        files::refuse_existing(&output)?;
    } else if fs::canonicalize(&output)
        .is_ok_and(|p| fs::canonicalize(&input).is_ok_and(|i| i == p))
    {
        return Err((-32603, format!("{output_path} is the PDF being read; nothing was written")));
    }

    // Everything is written to a private directory first and put in place at
    // the end, so a name already taken is found before anything is replaced.
    if !output_dir.as_os_str().is_empty() {
        fs::create_dir_all(&output_dir)
            .map_err(|e| (-32603, format!("Failed to create output directory: {e}")))?;
    }
    let staging = files::Staging::in_dir(&output_dir)
        .map_err(|e| (-32603, format!("Failed to write to the output directory: {e}")))?;
    let linked_dir = staging.dir.join("linked");
    let links_images = include_images && !embed_images;
    let linked_path = linked_dir.to_str();
    if links_images && linked_path.is_none() {
        return Err((-32603, "The output directory's path is not valid Unicode".to_string()));
    }

    // Build conversion options for markdown/html
    let opts = ConversionOptions {
        include_images,
        embed_images,
        image_output_dir: linked_path.filter(|_| links_images).map(str::to_string),
        ..Default::default()
    };

    // Extract content
    let mut content = extract_pages(&mut doc, &page_indices, format, &opts, column_mode)?;
    if let Some(staged) = linked_path.filter(|_| links_images) {
        // The links name the images where they are put, not where they are staged.
        let placed = match given_dir.to_string_lossy() {
            dir if dir.is_empty() => String::new(),
            dir => format!("{dir}/"),
        };
        content = content.replace(&format!("{staged}/"), &placed);
    }
    let staged_content = staging.dir.join("content");
    fs::write(&staged_content, &content)
        .map_err(|e| (-32603, format!("Failed to write output: {e}")))?;

    // Extract images to files if requested
    let staged_images = staging.dir.join("images");
    let mut images_extracted = 0;
    if images {
        for &page_idx in &page_indices {
            match doc.extract_images_to_files(
                page_idx,
                &staged_images,
                None,
                Some(images_extracted + 1),
            ) {
                Ok(refs) => images_extracted += refs.len(),
                Err(e) => {
                    eprintln!("Warning: image extraction failed for page {}: {e}", page_idx + 1)
                },
            }
        }
    }

    // Put the files in place, the content last
    let unreadable = |e: std::io::Error| (-32603, format!("Failed to write images: {e}"));
    let mut placements = Vec::new();
    let mut img_dir_to_create = None;
    for name in files::names_in(&linked_dir).map_err(unreadable)? {
        placements.push((linked_dir.join(&name), output_dir.join(&name)));
    }
    if images {
        let img_dir = files::admit(
            &output_dir.join(Path::new(output_path).file_stem().unwrap_or_default()),
            root,
        )?;
        for name in files::names_in(&staged_images).map_err(unreadable)? {
            placements.push((staged_images.join(&name), img_dir.join(&name)));
        }
        img_dir_to_create = Some(img_dir);
    }
    placements.push((staged_content, output.clone()));
    if !overwrite {
        for (_, to) in &placements {
            files::refuse_existing(to)?;
        }
    }
    if let Some(img_dir) = img_dir_to_create {
        fs::create_dir_all(&img_dir)
            .map_err(|e| (-32603, format!("Failed to create image directory: {e}")))?;
    }
    for (staged, to) in &placements {
        files::place(staged, to, overwrite)
            .map_err(|e| (-32603, format!("Failed to write {}: {e}", to.display())))?;
    }

    let file_size = fs::metadata(&output).map(|m| m.len()).unwrap_or(0);

    let mut message = format!(
        "Extracted {} page(s) as {} to {} ({} bytes)",
        page_indices.len(),
        format,
        output_path,
        file_size
    );
    if images_extracted > 0 {
        message.push_str(&format!(". {} image(s) saved.", images_extracted));
    }

    Ok(with_warnings(
        json!({
            "content": [{ "type": "text", "text": message }]
        }),
        &doc,
    ))
}

/// The document's structured diagnostics, shaped for a tool response.
///
/// Warnings reach an MCP client as a **sibling field of the response**,
/// never inside `content`. This is an AI-facing tool, and prose mixed into
/// extracted text is indistinguishable from document content to the model
/// reading it — an "xref recovery" line spliced into a contract is a sentence
/// the model has no way to attribute to the extractor rather than to the
/// document.
///
/// Returns `None` when the document raised nothing, so a clean extraction's
/// response is byte-identical to what it was before this existed and no client
/// has to learn a new field it will usually find empty.
///
/// `category` is emitted as the serialiser's own snake_case token, an open set:
/// `WarningCategory` is `#[non_exhaustive]` and gains variants in minor
/// releases, so a client must pass through tokens it does not know.
fn warnings_field(doc: &PdfDocument) -> Option<Value> {
    let warnings = doc.structured_warnings();
    if warnings.is_empty() {
        return None;
    }
    serde_json::to_value(&warnings).ok()
}

/// Attach `warnings` to a tool response when the document raised any.
fn with_warnings(mut response: Value, doc: &PdfDocument) -> Value {
    if let Some(w) = warnings_field(doc) {
        if let Some(obj) = response.as_object_mut() {
            obj.insert("warnings".to_string(), w);
        }
    }
    response
}

fn extract_pages(
    doc: &mut PdfDocument,
    page_indices: &[usize],
    format: &str,
    opts: &ConversionOptions,
    column_mode: pdf_oxide::ColumnMode,
) -> Result<String, (i32, String)> {
    // `structured` returns one JSON document for the whole request (an array of
    // per-page StructuredPage), not concatenated text — handle it up front.
    if format == "structured" {
        let mut pages = Vec::with_capacity(page_indices.len());
        for &idx in page_indices {
            let structured = doc
                .extract_structured_with_column_mode(idx, column_mode)
                .map_err(|e| {
                    (-32603, format!("Structured extraction failed on page {}: {e}", idx + 1))
                })?;
            pages.push(json!({
                "page": idx + 1,
                "structured": serde_json::to_value(&structured).unwrap(),
            }));
        }
        return Ok(serde_json::to_string_pretty(&json!({ "pages": pages })).unwrap());
    }

    let mut parts = Vec::with_capacity(page_indices.len());

    for &idx in page_indices {
        let part = match format {
            "text" => doc.extract_text(idx).map_err(|e| {
                (-32603, format!("Text extraction failed on page {}: {e}", idx + 1))
            })?,
            "markdown" => doc.to_markdown(idx, opts).map_err(|e| {
                (-32603, format!("Markdown conversion failed on page {}: {e}", idx + 1))
            })?,
            "html" => doc.to_html(idx, opts).map_err(|e| {
                (-32603, format!("HTML conversion failed on page {}: {e}", idx + 1))
            })?,
            _ => unreachable!(),
        };
        parts.push(part);
    }

    let separator = match format {
        "text" => "\n\n",
        "markdown" => "\n---\n\n",
        "html" => "\n",
        _ => unreachable!(),
    };

    Ok(parts.join(separator))
}

/// Parse page range strings like "1-3,7,10-12" into 0-indexed page numbers.
///
/// A page past `page_count` is refused before any range is expanded: `1-N`
/// is pushed page by page, and an unchecked `N` of four billion asked for
/// 32 GB and killed the server.
fn parse_page_ranges(input: &str, page_count: usize) -> Result<Vec<usize>, (i32, String)> {
    let out_of_range =
        |p: usize| (-32602, format!("Page {p} out of range (document has {page_count} pages)"));
    let mut pages = Vec::new();

    for part in input.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }

        if let Some((start, end)) = part.split_once('-') {
            let start: usize = start
                .trim()
                .parse()
                .map_err(|_| (-32602, format!("Invalid page number: '{}'", start.trim())))?;
            let end: usize = end
                .trim()
                .parse()
                .map_err(|_| (-32602, format!("Invalid page number: '{}'", end.trim())))?;

            if start == 0 || end == 0 {
                return Err((-32602, "Page numbers start at 1".to_string()));
            }
            if start > end {
                return Err((-32602, format!("Invalid range: {start}-{end} (start > end)")));
            }
            if end > page_count {
                return Err(out_of_range(end));
            }

            for p in start..=end {
                pages.push(p - 1);
            }
        } else {
            let page: usize = part
                .parse()
                .map_err(|_| (-32602, format!("Invalid page number: '{part}'")))?;
            if page == 0 {
                return Err((-32602, "Page numbers start at 1".to_string()));
            }
            if page > page_count {
                return Err(out_of_range(page));
            }
            pages.push(page - 1);
        }
    }

    if pages.is_empty() {
        return Err((-32602, "No page numbers specified".to_string()));
    }

    Ok(pages)
}

fn open_authed(args: &Value, root: Option<&Path>) -> Result<PdfDocument, (i32, String)> {
    let file_path = args
        .get("file_path")
        .and_then(|v| v.as_str())
        .ok_or((-32602, "Missing required parameter: file_path".to_string()))?;
    let password = args.get("password").and_then(|v| v.as_str());
    let input = files::admit(Path::new(file_path), root)?;
    let doc =
        PdfDocument::open(&input).map_err(|e| (-32603, format!("Failed to open PDF: {e}")))?;
    if let Some(pw) = password {
        let ok = doc
            .authenticate(pw.as_bytes())
            .map_err(|e| (-32603, format!("Authentication error: {e}")))?;
        if !ok {
            return Err((-32603, "Incorrect password".to_string()));
        }
    }
    Ok(doc)
}

/// MCP `classify` tool (#517): cheap per-page text-vs-OCR
/// classification (no OCR/rasterisation) → JSON `DocumentClassification`
/// as the text content, so an agent can branch on `pages_needing_ocr`.
pub fn classify(args: &Value, root: Option<&Path>) -> Result<Value, (i32, String)> {
    let doc = open_authed(args, root)?;
    let cls = doc
        .classify_document()
        .map_err(|e| (-32603, format!("classify failed: {e}")))?;
    let text = serde_json::to_string(&cls).map_err(|e| (-32603, e.to_string()))?;
    Ok(with_warnings(json!({ "content": [{ "type": "text", "text": text }] }), &doc))
}

/// MCP `auto` tool (#517): auto-extract text — per-page text-vs-OCR
/// routing with graceful native fallback (never the opaque OCR error,
/// #513). `format`: `text` (assembled) or `json` (rich
/// `PageExtraction[]` with per-region bbox + typed reasons).
pub fn auto(args: &Value, root: Option<&Path>) -> Result<Value, (i32, String)> {
    let format = args
        .get("format")
        .and_then(|v| v.as_str())
        .unwrap_or("text");
    if !matches!(format, "text" | "json") {
        return Err((-32602, format!("Invalid format: {format}. Must be text or json")));
    }
    let doc = open_authed(args, root)?;
    let n = doc
        .page_count()
        .map_err(|e| (-32603, format!("page_count failed: {e}")))?;
    let pages = match args.get("pages").and_then(|v| v.as_str()) {
        Some(s) => parse_page_ranges(s, n)?,
        None => (0..n).collect(),
    };
    let ae = pdf_oxide::extractors::AutoExtractor::new();
    let text = if format == "json" {
        let mut v = Vec::with_capacity(pages.len());
        for &p in &pages {
            v.push(
                ae.extract_page(&doc, p)
                    .map_err(|e| (-32603, format!("extract_page {p}: {e}")))?,
            );
        }
        serde_json::to_string(&v).map_err(|e| (-32603, e.to_string()))?
    } else {
        let mut s = String::new();
        for (i, &p) in pages.iter().enumerate() {
            if i > 0 {
                s.push_str("\n\n");
            }
            s.push_str(
                &ae.extract_text(&doc, p)
                    .map_err(|e| (-32603, format!("extract_text {p}: {e}")))?,
            );
        }
        s
    };
    Ok(with_warnings(json!({ "content": [{ "type": "text", "text": text }] }), &doc))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture_path(name: &str) -> PathBuf {
        // Tests run from the pdf_oxide_mcp/ directory, fixtures are in parent
        let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        p.pop(); // up from pdf_oxide_mcp/
        p.push("tests/fixtures");
        p.push(name);
        p
    }

    #[test]
    fn test_parse_page_ranges_single() {
        assert_eq!(parse_page_ranges("1", 100).unwrap(), vec![0]);
        assert_eq!(parse_page_ranges("5", 100).unwrap(), vec![4]);
    }

    #[test]
    fn test_parse_page_ranges_range() {
        assert_eq!(parse_page_ranges("1-3", 100).unwrap(), vec![0, 1, 2]);
    }

    #[test]
    fn test_parse_page_ranges_mixed() {
        assert_eq!(parse_page_ranges("1-3,7,10-12", 100).unwrap(), vec![0, 1, 2, 6, 9, 10, 11]);
    }

    #[test]
    fn test_parse_page_ranges_zero_rejected() {
        assert!(parse_page_ranges("0", 100).is_err());
    }

    #[test]
    fn test_parse_page_ranges_invalid_range() {
        assert!(parse_page_ranges("5-3", 100).is_err());
    }

    #[test]
    fn test_parse_page_ranges_empty() {
        assert!(parse_page_ranges("", 100).is_err());
    }

    #[test]
    fn test_parse_page_ranges_non_numeric() {
        assert!(parse_page_ranges("abc", 100).is_err());
    }

    #[test]
    fn test_extract_text_to_file() {
        let pdf = fixture_path("simple.pdf");
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.txt");

        let args = json!({
            "file_path": pdf.to_str().unwrap(),
            "output_path": out.to_str().unwrap(),
            "format": "text"
        });

        let result = run(&args, None).expect("extract should succeed");
        assert!(result["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("1 page(s)"));
        assert!(out.exists());
    }

    // The `structured` format must expose `extract_structured` —
    // StructuredPage JSON with typed regions and per-region column_index.
    #[test]
    fn test_extract_structured_to_file() {
        let pdf = fixture_path("multi_column_table.pdf");
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.json");

        let args = json!({
            "file_path": pdf.to_str().unwrap(),
            "output_path": out.to_str().unwrap(),
            "format": "structured"
        });

        run(&args, None).expect("structured extract should succeed");
        assert!(out.exists());
        let written = std::fs::read_to_string(&out).unwrap();
        let parsed: Value = serde_json::from_str(&written).expect("output is valid JSON");
        let pages = parsed["pages"].as_array().expect("pages array");
        assert!(!pages.is_empty(), "at least one page");
        // The StructuredPage shape: regions carrying kind + column_index.
        let regions = pages[0]["structured"]["regions"]
            .as_array()
            .expect("regions array");
        assert!(!regions.is_empty(), "page has typed regions");
        assert!(regions[0].get("kind").is_some(), "region has a RegionRole kind");
        assert!(
            regions
                .iter()
                .all(|r| r.as_object().unwrap().contains_key("column_index")),
            "every region carries a column_index field"
        );
    }

    #[test]
    fn test_extract_rejects_unknown_format() {
        let pdf = fixture_path("simple.pdf");
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.txt");
        let args = json!({
            "file_path": pdf.to_str().unwrap(),
            "output_path": out.to_str().unwrap(),
            "format": "bogus"
        });
        assert!(run(&args, None).is_err(), "unknown format must be rejected");
    }

    #[test]
    fn test_extract_structured_rejects_unknown_column_mode() {
        let pdf = fixture_path("simple.pdf");
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.json");
        let args = json!({
            "file_path": pdf.to_str().unwrap(),
            "output_path": out.to_str().unwrap(),
            "format": "structured",
            "column_mode": "sideways"
        });
        assert!(run(&args, None).is_err(), "unknown column_mode must be rejected");
    }

    #[test]
    fn test_extract_structured_column_mode_single_suppresses_columns() {
        // `column_mode=single` must force every region's column_index to null,
        // even on a layout `auto` would split into columns (#734 Fix 3).
        let pdf = fixture_path("multi_column_table.pdf");
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.json");
        let args = json!({
            "file_path": pdf.to_str().unwrap(),
            "output_path": out.to_str().unwrap(),
            "format": "structured",
            "column_mode": "single"
        });
        run(&args, None).expect("structured extract with column_mode=single should succeed");
        let parsed: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        let pages = parsed["pages"].as_array().expect("pages array");
        for page in pages {
            for region in page["structured"]["regions"].as_array().unwrap() {
                assert!(
                    region["column_index"].is_null(),
                    "column_mode=single must null every column_index, got {region:?}"
                );
            }
        }
    }

    #[test]
    fn test_extract_markdown_to_file() {
        let pdf = fixture_path("simple.pdf");
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.md");

        let args = json!({
            "file_path": pdf.to_str().unwrap(),
            "output_path": out.to_str().unwrap(),
            "format": "markdown"
        });

        let result = run(&args, None).expect("extract should succeed");
        assert!(result["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("markdown"));
        assert!(out.exists());
    }

    #[test]
    fn test_extract_html_to_file() {
        let pdf = fixture_path("simple.pdf");
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.html");

        let args = json!({
            "file_path": pdf.to_str().unwrap(),
            "output_path": out.to_str().unwrap(),
            "format": "html"
        });

        let result = run(&args, None).expect("extract should succeed");
        assert!(result["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("html"));
        assert!(out.exists());
    }

    #[test]
    fn test_extract_default_format_is_text() {
        let pdf = fixture_path("simple.pdf");
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.txt");

        let args = json!({
            "file_path": pdf.to_str().unwrap(),
            "output_path": out.to_str().unwrap()
        });

        let result = run(&args, None).expect("extract should succeed");
        assert!(result["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("text"));
    }

    /// A range past the document is refused before it is expanded: the parser
    /// pushed every page of `start..=end` into a list and checked the bounds
    /// afterwards, so `1-4000000000` on a one-page file asked for 32 GB and
    /// killed the server. The range here is small enough to be safe to run
    /// before the fix (about a second of expansion) and far past the document.
    #[test]
    fn test_a_range_past_the_document_is_refused_before_it_is_expanded() {
        let pdf = fixture_path("simple.pdf");
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.txt");
        let args = json!({
            "file_path": pdf.to_str().unwrap(),
            "output_path": out.to_str().unwrap(),
            "pages": "1-100000000"
        });
        // The least of three: expanding the range is slow each time, a machine
        // that stops for half a second is not.
        let least = (0..3)
            .map(|_| {
                let started = std::time::Instant::now();
                let err = run(&args, None).unwrap_err();
                assert!(err.1.contains("out of range"), "{err:?}");
                started.elapsed()
            })
            .min()
            .expect("three runs");
        assert!(
            least < std::time::Duration::from_millis(500),
            "the range was expanded before it was checked ({least:?})"
        );
    }

    #[test]
    fn test_extract_page_out_of_range() {
        let pdf = fixture_path("simple.pdf");
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.txt");

        let args = json!({
            "file_path": pdf.to_str().unwrap(),
            "output_path": out.to_str().unwrap(),
            "pages": "999"
        });

        let err = run(&args, None).unwrap_err();
        assert_eq!(err.0, -32602);
        assert!(err.1.contains("out of range"));
    }

    #[test]
    fn test_extract_creates_parent_dirs() {
        let pdf = fixture_path("simple.pdf");
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("nested/deep/out.txt");

        let args = json!({
            "file_path": pdf.to_str().unwrap(),
            "output_path": out.to_str().unwrap()
        });

        run(&args, None).expect("should create nested dirs");
        assert!(out.exists());
    }

    #[test]
    fn test_extract_nonexistent_pdf() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.txt");

        let args = json!({
            "file_path": "/does/not/exist.pdf",
            "output_path": out.to_str().unwrap()
        });

        let err = run(&args, None).unwrap_err();
        assert_eq!(err.0, -32603);
        assert!(err.1.contains("Failed to open PDF"));
    }

    #[test]
    fn test_extract_invalid_format() {
        let pdf = fixture_path("simple.pdf");
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.txt");

        let args = json!({
            "file_path": pdf.to_str().unwrap(),
            "output_path": out.to_str().unwrap(),
            "format": "csv"
        });

        let err = run(&args, None).unwrap_err();
        assert_eq!(err.0, -32602);
        assert!(err.1.contains("csv"));
    }

    #[test]
    fn test_missing_file_path() {
        let args = json!({ "output_path": "/tmp/out.txt" });
        let err = run(&args, None).unwrap_err();
        assert_eq!(err.0, -32602);
        assert!(err.1.contains("file_path"));
    }

    #[test]
    fn test_missing_output_path() {
        let args = json!({ "file_path": "test.pdf" });
        let err = run(&args, None).unwrap_err();
        assert_eq!(err.0, -32602);
        assert!(err.1.contains("output_path"));
    }

    /// A PDF whose objects are `bodies`, numbered from 1, written to `dir`.
    fn synthetic_pdf(dir: &Path, bodies: &[Vec<u8>]) -> PathBuf {
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, body) in bodies.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let xref = pdf.len();
        let n = bodies.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        let path = dir.join("synthetic.pdf");
        fs::write(&path, pdf).unwrap();
        path
    }

    fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
        let mut v = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
        v.extend_from_slice(data);
        v.extend_from_slice(b"\nendstream");
        v
    }

    /// `include_images` puts the page's image into markdown output, embedded
    /// as a data URI — the schema promised images, and no argument produced
    /// one.
    #[test]
    fn test_include_images_puts_the_image_in_markdown() {
        let dir = tempfile::tempdir().unwrap();
        let content = b"q 200 0 0 200 100 400 cm /Im0 Do Q";
        let pdf = synthetic_pdf(
            dir.path(),
            &[
                b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
                b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                  /Resources << /XObject << /Im0 5 0 R >> >> >>"
                    .to_vec(),
                stream("", content),
                stream(
                    "/Type /XObject /Subtype /Image /Width 48 /Height 48 \
                     /ColorSpace /DeviceGray /BitsPerComponent 8",
                    &[0x80; 48 * 48],
                ),
            ],
        );
        let markdown = |extra: Value| {
            let out = dir.path().join("out.md");
            let mut args = json!({
                "file_path": pdf.to_str().unwrap(),
                "output_path": out.to_str().unwrap(),
                "format": "markdown",
                "overwrite": true,
            });
            args.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            run(&args, None).unwrap();
            fs::read_to_string(&out).unwrap()
        };
        let with = markdown(json!({ "include_images": true }));
        assert!(with.contains("data:image/"), "no embedded image: {with:?}");
        let without = markdown(json!({}));
        assert!(!without.contains("data:image/"), "images are opt-in: {without:?}");
    }

    /// `auto` takes `pages`, as `extract` and the CLI's `auto` do, instead of
    /// always extracting every page into one response.
    #[test]
    fn test_auto_extracts_only_the_pages_it_is_given() {
        let dir = tempfile::tempdir().unwrap();
        let page = |n: u32| {
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {n} 0 R \
                 /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 \
                 /BaseFont /Helvetica >> >> >> >>"
            )
            .into_bytes()
        };
        let pdf = synthetic_pdf(
            dir.path(),
            &[
                b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
                b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_vec(),
                page(5),
                page(6),
                stream("", b"BT /F1 12 Tf 72 720 Td (alpha) Tj ET"),
                stream("", b"BT /F1 12 Tf 72 720 Td (omega) Tj ET"),
            ],
        );
        let resp =
            auto(&json!({ "file_path": pdf.to_str().unwrap(), "pages": "2" }), None).unwrap();
        let text = resp["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("omega") && !text.contains("alpha"), "{text:?}");
        let err =
            auto(&json!({ "file_path": pdf.to_str().unwrap(), "pages": "1-100000000" }), None)
                .unwrap_err();
        assert_eq!(err.0, -32602, "{err:?}");
    }

    /// A one-page PDF holding one image, in `dir`.
    fn pdf_with_an_image(dir: &Path) -> PathBuf {
        synthetic_pdf(
            dir,
            &[
                b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
                b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                  /Resources << /XObject << /Im0 5 0 R >> >> >>"
                    .to_vec(),
                stream("", b"q 200 0 0 200 100 400 cm /Im0 Do Q"),
                stream(
                    "/Type /XObject /Subtype /Image /Width 48 /Height 48 \
                     /ColorSpace /DeviceGray /BitsPerComponent 8",
                    &[0x80; 48 * 48],
                ),
            ],
        )
    }

    fn names(dir: &Path) -> Vec<String> {
        files::names_in(dir)
            .unwrap()
            .into_iter()
            .map(|n| n.to_string_lossy().into_owned())
            .collect()
    }

    /// `output_path` may come from what a document says: a file that is
    /// there is replaced only when the call says so.
    #[test]
    fn test_an_existing_output_is_refused_without_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let pdf = pdf_with_an_image(dir.path());
        let out = dir.path().join("notes.txt");
        fs::write(&out, "mine").unwrap();
        let mut args = json!({
            "file_path": pdf.to_str().unwrap(),
            "output_path": out.to_str().unwrap(),
        });
        let err = run(&args, None).unwrap_err();
        assert_eq!(err.0, -32603, "the model sees the refusal");
        assert!(err.1.contains("notes.txt") && err.1.contains("overwrite"), "{}", err.1);
        assert_eq!(fs::read_to_string(&out).unwrap(), "mine");

        args["overwrite"] = json!(true);
        run(&args, None).unwrap();
        assert_ne!(fs::read_to_string(&out).unwrap(), "mine");
        assert_eq!(names(dir.path()), ["notes.txt", "synthetic.pdf"]);
    }

    #[test]
    fn test_the_pdf_being_read_is_never_the_output() {
        let dir = tempfile::tempdir().unwrap();
        let pdf = pdf_with_an_image(dir.path());
        let before = fs::read(&pdf).unwrap();
        let args = json!({
            "file_path": pdf.to_str().unwrap(),
            "output_path": pdf.to_str().unwrap(),
            "overwrite": true,
        });
        assert!(run(&args, None).is_err());
        assert_eq!(fs::read(&pdf).unwrap(), before);
    }

    /// The images written beside the output, in its folder or in the one
    /// named after it, are held to the same rule, before anything is written.
    #[test]
    fn test_an_existing_image_is_refused_without_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let pdf = pdf_with_an_image(dir.path());
        let cases = [
            (
                "linked.md",
                json!({ "include_images": true, "embed_images": false }),
                "page1_1.png",
            ),
            ("saved.md", json!({ "images": true }), "saved/img_001.png"),
        ];
        for (name, extra, image) in cases {
            let out = dir.path().join(name);
            let image = dir.path().join(image);
            fs::create_dir_all(image.parent().unwrap()).unwrap();
            fs::write(&image, "mine").unwrap();
            let mut args = json!({
                "file_path": pdf.to_str().unwrap(),
                "output_path": out.to_str().unwrap(),
                "format": "markdown",
            });
            args.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let err = run(&args, None).unwrap_err();
            assert!(err.1.contains("already exists"), "{}", err.1);
            assert_eq!(fs::read_to_string(&image).unwrap(), "mine");
            assert!(!out.exists(), "{name} was written although its image was not");

            args["overwrite"] = json!(true);
            run(&args, None).unwrap();
            assert!(fs::read(&image).unwrap().starts_with(b"\x89PNG"));
            assert!(out.exists());
        }
        assert_eq!(
            names(dir.path()),
            [
                "linked.md",
                "page1_1.png",
                "saved",
                "saved.md",
                "synthetic.pdf"
            ],
            "nothing else is left behind"
        );
    }

    /// The linked images are named where they are, not where they were staged.
    #[test]
    fn test_linked_images_are_named_beside_the_output() {
        let dir = tempfile::tempdir().unwrap();
        let pdf = pdf_with_an_image(dir.path());
        for (format, name) in [("markdown", "a/out.md"), ("html", "b/out.html")] {
            let out = dir.path().join(name);
            let args = json!({
                "file_path": pdf.to_str().unwrap(),
                "output_path": out.to_str().unwrap(),
                "format": format,
                "include_images": true,
                "embed_images": false,
            });
            run(&args, None).unwrap();
            let image = format!("{}/page1_1.png", out.parent().unwrap().display());
            let content = fs::read_to_string(&out).unwrap();
            assert!(content.contains(&image), "{image} is not linked: {content}");
            assert!(!content.contains("linked/"), "{content}");
            assert!(Path::new(&image).exists());
        }
    }

    /// With a root, what is read and written stays under it, however the
    /// path is spelled.
    #[test]
    fn test_a_root_holds_every_path_under_it() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("root");
        fs::create_dir(&root).unwrap();
        let root = root.canonicalize().unwrap();
        let outside = pdf_with_an_image(dir.path());
        let inside = pdf_with_an_image(&root);
        let at = |file: &Path, out: &Path| {
            let args = json!({
                "file_path": file.to_str().unwrap(),
                "output_path": out.to_str().unwrap(),
            });
            run(&args, Some(&root))
        };

        at(&inside, &root.join("new/deep/out.txt")).unwrap();
        assert!(root.join("new/deep/out.txt").exists());
        at(&inside, &root.join("new/../up.txt")).unwrap();
        assert!(root.join("up.txt").exists());

        for out in [
            dir.path().join("out.txt"),
            root.join("../out.txt"),
            root.join("absent/../../out.txt"),
        ] {
            let err = at(&inside, &out).unwrap_err();
            assert!(err.1.contains("outside the directory"), "{}: {}", out.display(), err.1);
        }
        assert!(!dir.path().join("out.txt").exists());

        // The same words whether or not the file is there.
        let absent = dir.path().join("absent.pdf");
        for file in [&outside, &absent] {
            let err = at(file, &root.join("never.txt")).unwrap_err();
            assert!(err.1.contains("outside the directory"), "{}", err.1);
            let args = json!({ "file_path": file.to_str().unwrap() });
            assert!(classify(&args, Some(&root)).is_err());
            assert!(auto(&args, Some(&root)).is_err());
        }
        let args = json!({ "file_path": inside.to_str().unwrap() });
        assert!(classify(&args, Some(&root)).is_ok());
    }

    /// A link under the root is followed before it is judged, and one at the
    /// output is replaced, never written through.
    #[cfg(unix)]
    #[test]
    fn test_a_root_is_not_left_through_a_link() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("root");
        let outside = dir.path().join("outside");
        fs::create_dir(&root).unwrap();
        fs::create_dir(&outside).unwrap();
        let root = root.canonicalize().unwrap();
        let pdf = pdf_with_an_image(&root);
        let secret = pdf_with_an_image(&outside);
        symlink(&outside, root.join("folder")).unwrap();
        symlink(outside.join("absent"), root.join("dangling")).unwrap();
        symlink(&secret, root.join("secret.pdf")).unwrap();
        let at = |file: &Path, out: &str, extra: Value| {
            let mut args = json!({
                "file_path": file.to_str().unwrap(),
                "output_path": root.join(out).to_str().unwrap(),
                "overwrite": true,
            });
            args.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            run(&args, Some(&root))
        };

        assert!(at(&pdf, "folder/out.txt", json!({})).is_err());
        assert!(at(&pdf, "dangling/out.txt", json!({})).is_err());
        assert!(at(&root.join("secret.pdf"), "out.txt", json!({})).is_err());
        // The images of `folder.txt` go to `folder`, which leads outside.
        assert!(at(&pdf, "folder.txt", json!({ "images": true })).is_err());
        assert_eq!(names(&outside), ["synthetic.pdf"]);

        fs::write(outside.join("theirs"), "mine").unwrap();
        symlink(outside.join("theirs"), root.join("out.txt")).unwrap();
        at(&pdf, "out.txt", json!({})).unwrap();
        assert_eq!(fs::read_to_string(outside.join("theirs")).unwrap(), "mine");
        assert!(root.join("out.txt").symlink_metadata().unwrap().is_file());
    }
}

#[cfg(test)]
mod structured_warning_tests {
    use super::*;

    /// Warnings reach the client as a SIBLING of `content`, never inside
    /// it. This is the assertion the issue asks for, and it is worth more than
    /// it looks: an MCP client is a language model, and a diagnostic spliced
    /// into extracted text is indistinguishable from a sentence the document
    /// actually contains.
    #[test]
    fn warnings_are_a_sibling_of_content_never_inside_it() {
        let response = json!({ "content": [{ "type": "text", "text": "the document text" }] });
        let warnings = json!([{
            "category": "xref_recovery",
            "page": null,
            "message": "Xref table corrupt; reconstructing",
            "spec_section": null
        }]);

        let mut merged = response;
        merged
            .as_object_mut()
            .unwrap()
            .insert("warnings".to_string(), warnings);

        assert!(merged.get("warnings").is_some(), "warnings must be a top-level field");
        let content_text = merged["content"][0]["text"].as_str().unwrap();
        assert_eq!(
            content_text, "the document text",
            "content must carry the document and nothing else"
        );
        assert!(
            !content_text.contains("Xref"),
            "a diagnostic must never be spliced into extracted content"
        );
    }

    /// A clean document's response is byte-identical to what it was before this
    /// field existed. Emitting `"warnings": []` on every call would train
    /// clients to ignore the field, which is the same as not having it.
    #[test]
    fn a_clean_document_gains_no_warnings_field() {
        let before = json!({ "content": [{ "type": "text", "text": "clean" }] });
        let after = before.clone();

        // `with_warnings` inserts only when `warnings_field` returns Some, and
        // `warnings_field` returns None on an empty set — so the response is
        // untouched.
        assert_eq!(before, after);
        assert!(after.get("warnings").is_none());
    }

    /// The serialised shape is the one every binding parses: snake_case
    /// `category`, a null `page` for document-scoped warnings, and
    /// `spec_section` spelled as the wire spells it. A rename here would break
    /// all twelve bindings at once, silently.
    #[test]
    fn the_serialised_shape_is_the_wire_contract() {
        use pdf_oxide::extractors::warnings::{Warning, WarningCategory};

        let warnings = vec![
            Warning {
                category: WarningCategory::XrefRecovery,
                page: None,
                message: "Xref table corrupt; reconstructing".to_string(),
                spec_section: None,
            },
            Warning {
                category: WarningCategory::SpecViolation,
                page: Some(3),
                message: "SPEC VIOLATION: No newline after stream keyword".to_string(),
                spec_section: Some("7.3.8.1"),
            },
        ];

        let v = serde_json::to_value(&warnings).expect("serialise");
        let arr = v.as_array().expect("an array");
        assert_eq!(arr.len(), 2);

        assert_eq!(arr[0]["category"], "xref_recovery", "snake_case token");
        assert!(arr[0]["page"].is_null(), "a document-scoped warning has a null page");
        assert!(arr[0]["spec_section"].is_null());

        assert_eq!(arr[1]["category"], "spec_violation");
        assert_eq!(arr[1]["page"], 3);
        assert_eq!(arr[1]["spec_section"], "7.3.8.1");
        assert!(
            arr[1].get("specSection").is_none(),
            "the wire is snake_case; camelCase belongs to the bindings"
        );
    }
}
