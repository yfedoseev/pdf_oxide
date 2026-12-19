//! Cross-language benchmark baseline — Rust native.
//!
//! Measures four operations per fixture (open, extract first page, extract
//! all pages, search) and emits a single JSON line per fixture so results can
//! be diffed against the Go / C# / JS/TS bindings.
//!
//! Run with:
//!   cargo run --release --bin rust_bench -- bench_fixtures/tiny.pdf bench_fixtures/small.pdf ...

use std::env;
use std::path::Path;
use std::time::Instant;

use pdf_oxide::search::{SearchOptions, TextSearcher};
use pdf_oxide::PdfDocument;

const ITERATIONS: u32 = 5;

#[derive(Debug)]
struct FixtureResult {
    language: &'static str,
    fixture: String,
    size_bytes: u64,
    open_ns: u128,
    extract_page0_ns: u128,
    extract_all_ns: u128,
    search_ns: u128,
    /// The list reads, every page: the baseline for the bindings, which
    /// marshal one value per word, character, line or table.
    extract_words_ns: u128,
    extract_chars_ns: u128,
    extract_lines_ns: u128,
    extract_tables_ns: u128,
    /// Page 0 rendered to PNG at the default 150 dpi (average) and the
    /// PNG's size; absent in a build without the `rendering` feature.
    render: Option<(u128, usize)>,
    page_count: usize,
    text_len: usize,
    word_count: usize,
    char_count: usize,
    line_count: usize,
    table_count: usize,
}

/// Run `read` on every page; the time it took and the items it read.
fn time_every_page(
    page_count: usize,
    mut read: impl FnMut(usize) -> pdf_oxide::Result<usize>,
) -> pdf_oxide::Result<(u128, usize)> {
    let start = Instant::now();
    let mut total = 0;
    for i in 0..page_count {
        total += read(i)?;
    }
    Ok((start.elapsed().as_nanos(), total))
}

fn bench_fixture(path: &Path) -> Result<FixtureResult, Box<dyn std::error::Error>> {
    let size_bytes = std::fs::metadata(path)?.len();
    let fixture = path.file_name().unwrap().to_string_lossy().into_owned();

    // Warm-up pass (not measured) — exercises every code path we're about to
    // measure so per-call JIT / lazy init is amortized away.
    let warm_opts = SearchOptions::default();
    {
        let doc = PdfDocument::open(path)?;
        let _ = doc.extract_text(0)?;
        let _ = TextSearcher::search(&doc, "the", &warm_opts)?;
    }

    // Open (average across ITERATIONS).
    let mut open_total: u128 = 0;
    for _ in 0..ITERATIONS {
        let start = Instant::now();
        let _ = PdfDocument::open(path)?;
        open_total += start.elapsed().as_nanos();
    }
    let open_ns = open_total / ITERATIONS as u128;

    // Extract text from page 0 (average across ITERATIONS on a single open doc).
    let doc = PdfDocument::open(path)?;
    let page_count = doc.page_count()?;
    let mut p0_total: u128 = 0;
    let mut text_len = 0;
    for _ in 0..ITERATIONS {
        let start = Instant::now();
        let text = doc.extract_text(0)?;
        p0_total += start.elapsed().as_nanos();
        text_len = text.len();
    }
    let extract_page0_ns = p0_total / ITERATIONS as u128;

    // Extract text from all pages (single run — expensive for large docs).
    let start = Instant::now();
    for i in 0..page_count {
        let _ = doc.extract_text(i)?;
    }
    let extract_all_ns = start.elapsed().as_nanos();

    // Search all pages for a common word (single run).
    let search_opts = SearchOptions {
        case_insensitive: false,
        ..Default::default()
    };
    let start = Instant::now();
    let _ = TextSearcher::search(&doc, "the", &search_opts)?;
    let search_ns = start.elapsed().as_nanos();

    let (extract_words_ns, word_count) =
        time_every_page(page_count, |p| Ok(doc.extract_words(p)?.len()))?;
    let (extract_chars_ns, char_count) =
        time_every_page(page_count, |p| Ok(doc.extract_chars(p)?.len()))?;
    let (extract_lines_ns, line_count) =
        time_every_page(page_count, |p| Ok(doc.extract_text_lines(p)?.len()))?;
    let (extract_tables_ns, table_count) =
        time_every_page(page_count, |p| Ok(doc.extract_tables(p)?.len()))?;

    let render = render_page0(&doc)?;

    Ok(FixtureResult {
        language: "rust",
        fixture,
        size_bytes,
        open_ns,
        extract_page0_ns,
        extract_all_ns,
        search_ns,
        extract_words_ns,
        extract_chars_ns,
        extract_lines_ns,
        extract_tables_ns,
        render,
        page_count,
        text_len,
        word_count,
        char_count,
        line_count,
        table_count,
    })
}

/// Page 0 rendered to PNG at the default 150 dpi: the average time and the
/// PNG's size.
#[cfg(feature = "rendering")]
fn render_page0(doc: &PdfDocument) -> pdf_oxide::Result<Option<(u128, usize)>> {
    let options = pdf_oxide::rendering::RenderOptions::default();
    let _ = pdf_oxide::rendering::render_page(doc, 0, &options)?;
    let mut total: u128 = 0;
    let mut len = 0;
    for _ in 0..ITERATIONS {
        let start = Instant::now();
        let image = pdf_oxide::rendering::render_page(doc, 0, &options)?;
        total += start.elapsed().as_nanos();
        len = image.as_bytes().len();
    }
    Ok(Some((total / ITERATIONS as u128, len)))
}

#[cfg(not(feature = "rendering"))]
fn render_page0(_doc: &PdfDocument) -> pdf_oxide::Result<Option<(u128, usize)>> {
    Ok(None)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: rust_bench <fixture.pdf>...");
        std::process::exit(1);
    }

    for path_str in &args {
        let path = Path::new(path_str);
        match bench_fixture(path) {
            Ok(r) => {
                // Emit one JSON object per line (NDJSON) — easy to aggregate.
                let render = match r.render {
                    Some((ns, bytes)) => format!(r#","renderPage0Ns":{ns},"renderBytes":{bytes}"#),
                    None => String::new(),
                };
                println!(
                    r#"{{"language":"{}","fixture":"{}","sizeBytes":{},"openNs":{},"extractPage0Ns":{},"extractAllNs":{},"searchNs":{},"extractWordsNs":{},"extractCharsNs":{},"extractLinesNs":{},"extractTablesNs":{}{},"pageCount":{},"textLen":{},"wordCount":{},"charCount":{},"lineCount":{},"tableCount":{}}}"#,
                    r.language,
                    r.fixture,
                    r.size_bytes,
                    r.open_ns,
                    r.extract_page0_ns,
                    r.extract_all_ns,
                    r.search_ns,
                    r.extract_words_ns,
                    r.extract_chars_ns,
                    r.extract_lines_ns,
                    r.extract_tables_ns,
                    render,
                    r.page_count,
                    r.text_len,
                    r.word_count,
                    r.char_count,
                    r.line_count,
                    r.table_count
                );
            },
            Err(e) => {
                eprintln!("rust_bench failed for {}: {}", path_str, e);
                std::process::exit(2);
            },
        }
    }
    Ok(())
}
