//! Dump `.text` / `.md` / `.html` for every document in a manifest.
//!
//! One process per arm, so a 2000-document sweep is not 6000 process spawns.
//! Writes `<id>.text`, `<id>.md`, `<id>.html`, an `_index.tsv`, and a `_DONE`
//! sentinel LAST — the sentinel is the completion signal a comparison must
//! gate on, because a file count can reach its final value while the contents
//! are still a mix of this run and the last.
//!
//! Usage: dump_corpus <manifest> <outdir> [max_pages] [start_line]
//!
//! `DUMP_OPEN=path` opens each document with `PdfDocument::open` (the file
//! read by offset) rather than `from_bytes` (the file read into memory).
//!
//! `DUMP_SURFACES` (a comma-separated subset of `text,md,html`, default all)
//! restricts the run to those surfaces, so one surface's cost can be measured
//! without the others'.
//!
//! `start_line` resumes a run from that manifest line (0-based), appending to
//! `_index.tsv`, so a watchdog that kills a hung document can restart the
//! sweep just past it without renumbering the ids.
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;
use std::io::Write;

fn surfaces(path: &str, max_pages: usize) -> Option<(usize, String, String, String)> {
    // `DUMP_OPEN=path` opens each document from its path, which reads the
    // file by offset, instead of from its bytes read into memory.
    let doc = if std::env::var("DUMP_OPEN").is_ok_and(|v| v == "path") {
        PdfDocument::open(path).ok()?
    } else {
        PdfDocument::from_bytes(std::fs::read(path).ok()?).ok()?
    };
    let _ = doc.authenticate(b"");
    let pages = doc.page_count().unwrap_or(0);
    let n = pages.min(max_pages);
    let opts = ConversionOptions::default();
    let wanted = std::env::var("DUMP_SURFACES").unwrap_or_else(|_| "text,md,html".to_string());
    let wants = |name: &str| wanted.split(',').any(|w| w == name);
    let mut text = String::new();
    let mut md = String::new();
    let mut html = String::new();
    for p in 0..n {
        if let Some(t) = wants("text")
            .then(|| doc.extract_text(p))
            .and_then(Result::ok)
        {
            text.push_str(&t);
            text.push('\n');
        }
        if let Some(t) = wants("md")
            .then(|| doc.to_markdown(p, &opts))
            .and_then(Result::ok)
        {
            md.push_str(&t);
            md.push('\n');
        }
        if let Some(t) = wants("html")
            .then(|| doc.to_html(p, &opts))
            .and_then(Result::ok)
        {
            html.push_str(&t);
            html.push('\n');
        }
    }
    Some((pages, text, md, html))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: dump_corpus <manifest> <outdir> [max_pages] [start_line]");
        std::process::exit(2);
    }
    let manifest = std::fs::read_to_string(&args[1]).expect("manifest");
    let outdir = std::path::PathBuf::from(&args[2]);
    let max_pages: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);
    let start: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
    std::fs::create_dir_all(&outdir).expect("outdir");

    let mut index = if start == 0 {
        let mut f = std::fs::File::create(outdir.join("_index.tsv")).expect("index");
        writeln!(f, "id\tpath\tpages\ttext_len\tmd_len\thtml_len\tstatus").unwrap();
        f
    } else {
        std::fs::OpenOptions::new()
            .append(true)
            .open(outdir.join("_index.tsv"))
            .expect("index to append to")
    };

    for (i, line) in manifest.lines().enumerate().skip(start) {
        let path = line.trim();
        if path.is_empty() {
            continue;
        }
        let id = format!("{i:05}");
        // A malformed document must not take the sweep with it.
        let got = std::panic::catch_unwind(|| surfaces(path, max_pages)).unwrap_or(None);
        match got {
            Some((pages, text, md, html)) => {
                let _ = std::fs::write(outdir.join(format!("{id}.text")), &text);
                let _ = std::fs::write(outdir.join(format!("{id}.md")), &md);
                let _ = std::fs::write(outdir.join(format!("{id}.html")), &html);
                writeln!(
                    index,
                    "{id}\t{path}\t{pages}\t{}\t{}\t{}\tok",
                    text.len(),
                    md.len(),
                    html.len()
                )
                .unwrap();
            },
            None => {
                writeln!(index, "{id}\t{path}\t0\t0\t0\t0\tfail").unwrap();
            },
        }
        if i % 100 == 0 {
            eprintln!("… {i} documents");
            let _ = index.flush();
        }
    }
    index.flush().unwrap();
    // LAST: the completion signal.
    std::fs::write(outdir.join("_DONE"), b"complete\n").expect("sentinel");
    eprintln!("done");
}
