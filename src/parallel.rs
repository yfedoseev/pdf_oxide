//! Parallel page extraction using rayon.
//!
//! This module provides parallel text and markdown extraction from PDF documents.
//! [`PdfDocument`] is `Send + Sync` (a const assertion in `document.rs` holds
//! it so) and its extraction methods take `&self`, so one instance is shared
//! by every worker: the cross-reference table, the page tree, the fonts and
//! the document-wide passes (running heads and feet, the hyphenated
//! vocabulary) are read once, and every worker reads its pages from them. A
//! document per worker repeated all of that, the running-artifact pass over
//! every page included, in each worker.
//!
//! # Feature flag
//!
//! This module is gated behind the `parallel` feature:
//!
//! ```toml
//! [dependencies]
//! pdf_oxide = { version = "0.3", features = ["parallel"] }
//! ```
//!
//! # Example
//!
//! ```ignore
//! use std::path::Path;
//! use pdf_oxide::parallel::ParallelExtractor;
//!
//! let pages = ParallelExtractor::extract_all_text(Path::new("large.pdf"))?;
//! for (i, text) in pages.iter().enumerate() {
//!     println!("--- Page {} ---\n{}", i + 1, text);
//! }
//! ```

use std::path::Path;

use rayon::prelude::*;

use crate::converters::ConversionOptions;
use crate::document::PdfDocument;
use crate::error::Result;

/// Parallel extractor that processes PDF pages across multiple threads.
///
/// Opens the document once and reads its pages on rayon's worker threads,
/// all sharing that one [`PdfDocument`]; the first page is read before the
/// others, so the document-wide passes run once and the workers read their
/// pages from what those passes kept.
///
/// All results are returned in page order regardless of which thread processed
/// each page.
pub struct ParallelExtractor;

impl ParallelExtractor {
    /// Extract plain text from every page of a PDF in parallel.
    ///
    /// Returns a `Vec<String>` with one entry per page, in page order: what
    /// [`PdfDocument::extract_text`] returns for each page.
    ///
    /// # Errors
    ///
    /// Returns the error of the first page, in page order, that could not be
    /// read.
    ///
    /// # Example
    ///
    /// ```ignore
    /// use std::path::Path;
    /// use pdf_oxide::parallel::ParallelExtractor;
    ///
    /// let pages = ParallelExtractor::extract_all_text(Path::new("report.pdf"))?;
    /// assert_eq!(pages.len(), 42);
    /// ```
    pub fn extract_all_text(path: &Path) -> Result<Vec<String>> {
        let doc = PdfDocument::open(path)?;
        Self::pages_in_parallel(&doc, |i| doc.extract_text(i))
    }

    /// Extract Markdown from every page of a PDF in parallel.
    ///
    /// Behaves like [`extract_all_text`](Self::extract_all_text) but converts
    /// each page to Markdown using the supplied [`ConversionOptions`].
    ///
    /// Returns a `Vec<String>` with one entry per page, in page order.
    ///
    /// # Errors
    ///
    /// Returns the error of the first page, in page order, that could not be
    /// converted.
    ///
    /// # Example
    ///
    /// ```ignore
    /// use std::path::Path;
    /// use pdf_oxide::parallel::ParallelExtractor;
    /// use pdf_oxide::converters::ConversionOptions;
    ///
    /// let opts = ConversionOptions::default();
    /// let pages = ParallelExtractor::extract_all_markdown(
    ///     Path::new("report.pdf"),
    ///     &opts,
    /// )?;
    /// ```
    pub fn extract_all_markdown(path: &Path, options: &ConversionOptions) -> Result<Vec<String>> {
        let doc = PdfDocument::open(path)?;
        Self::pages_in_parallel(&doc, |i| doc.to_markdown(i, options))
    }

    /// `read` of every page of `doc`: the first on this thread, the rest on
    /// rayon's workers, in page order.
    fn pages_in_parallel(
        doc: &PdfDocument,
        read: impl Fn(usize) -> Result<String> + Sync,
    ) -> Result<Vec<String>> {
        let page_count = doc.page_count()?;
        if page_count == 0 {
            return Ok(Vec::new());
        }
        let first = read(0)?;
        // Each page's result is kept, so the error returned is the first in
        // page order, not whichever worker failed first.
        let rest: Vec<Result<String>> = (1..page_count).into_par_iter().map(&read).collect();
        std::iter::once(Ok(first)).chain(rest).collect()
    }
}
/// Convenience function: extract plain text from all pages in parallel.
///
/// This is a free function wrapper around
/// [`ParallelExtractor::extract_all_text`].
///
/// # Example
///
/// ```ignore
/// use std::path::Path;
/// use pdf_oxide::parallel::extract_all_text_parallel;
///
/// let pages = extract_all_text_parallel(Path::new("report.pdf"))?;
/// ```
pub fn extract_all_text_parallel(path: &Path) -> Result<Vec<String>> {
    ParallelExtractor::extract_all_text(path)
}

/// Convenience function: extract Markdown from all pages in parallel.
///
/// This is a free function wrapper around
/// [`ParallelExtractor::extract_all_markdown`].
///
/// # Example
///
/// ```ignore
/// use std::path::Path;
/// use pdf_oxide::parallel::{extract_all_markdown_parallel};
/// use pdf_oxide::converters::ConversionOptions;
///
/// let opts = ConversionOptions::default();
/// let pages = extract_all_markdown_parallel(Path::new("report.pdf"), &opts)?;
/// ```
pub fn extract_all_markdown_parallel(
    path: &Path,
    options: &ConversionOptions,
) -> Result<Vec<String>> {
    ParallelExtractor::extract_all_markdown(path, options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture_path(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join(name)
    }

    #[test]
    fn test_parallel_text_extraction_simple() {
        let path = fixture_path("simple.pdf");

        let pages = ParallelExtractor::extract_all_text(&path).expect("extraction should succeed");

        // Verify we got at least one page
        assert!(!pages.is_empty(), "should extract at least one page");

        // Verify page count matches serial extraction
        let doc = PdfDocument::open(&path).unwrap();
        let expected_count = doc.page_count().unwrap();
        assert_eq!(pages.len(), expected_count);
    }

    #[test]
    fn test_parallel_text_matches_serial() {
        let path = fixture_path("simple.pdf");

        // Extract serially
        let doc = PdfDocument::open(&path).unwrap();
        let page_count = doc.page_count().unwrap();
        let serial: Vec<String> = (0..page_count)
            .map(|i| doc.extract_text(i).unwrap())
            .collect();

        // Extract in parallel
        let parallel =
            ParallelExtractor::extract_all_text(&path).expect("parallel extraction should succeed");

        assert_eq!(serial.len(), parallel.len());
        for (i, (s, p)) in serial.iter().zip(parallel.iter()).enumerate() {
            assert_eq!(s, p, "page {} text differs between serial and parallel", i);
        }
    }

    #[test]
    fn test_parallel_markdown_extraction() {
        let path = fixture_path("simple.pdf");

        let opts = ConversionOptions::default();
        let pages = ParallelExtractor::extract_all_markdown(&path, &opts)
            .expect("markdown extraction should succeed");

        assert!(!pages.is_empty(), "should extract at least one page");

        let doc = PdfDocument::open(&path).unwrap();
        let expected_count = doc.page_count().unwrap();
        assert_eq!(pages.len(), expected_count);
    }

    #[test]
    fn test_parallel_markdown_matches_serial() {
        let path = fixture_path("simple.pdf");

        let opts = ConversionOptions::default();

        // Extract serially
        let doc = PdfDocument::open(&path).unwrap();
        let page_count = doc.page_count().unwrap();
        let serial: Vec<String> = (0..page_count)
            .map(|i| doc.to_markdown(i, &opts).unwrap())
            .collect();

        // Extract in parallel
        let parallel = ParallelExtractor::extract_all_markdown(&path, &opts)
            .expect("parallel extraction should succeed");

        assert_eq!(serial.len(), parallel.len());
        for (i, (s, p)) in serial.iter().zip(parallel.iter()).enumerate() {
            assert_eq!(s, p, "page {} markdown differs between serial and parallel", i);
        }
    }

    #[test]
    fn test_parallel_nonexistent_file() {
        let path = PathBuf::from("/nonexistent/file.pdf");
        let result = ParallelExtractor::extract_all_text(&path);
        assert!(result.is_err(), "should error on missing file");
    }

    #[test]
    fn test_convenience_functions() {
        let path = fixture_path("simple.pdf");

        let text_pages = extract_all_text_parallel(&path).expect("convenience fn should work");
        assert!(!text_pages.is_empty());

        let opts = ConversionOptions::default();
        let md_pages =
            extract_all_markdown_parallel(&path, &opts).expect("convenience fn should work");
        assert!(!md_pages.is_empty());
    }

    /// A PDF of `pages` pages, each drawing a line naming its page.
    fn numbered_pages(pages: usize) -> Vec<u8> {
        let kids: String = (0..pages).map(|i| format!("{} 0 R ", 3 + 2 * i)).collect();
        let mut objects = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            format!("<< /Type /Pages /Kids [{kids}] /Count {pages} >>"),
        ];
        for i in 0..pages {
            let content =
                format!("BT /F1 12 Tf 72 700 Td (Page number {} of the set) Tj ET", i + 1);
            objects.push(format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
                 /Resources << /Font << /F1 {} 0 R >> >> >>",
                4 + 2 * i,
                3 + 2 * pages
            ));
            objects.push(format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()));
        }
        objects.push("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string());
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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
        pdf
    }

    /// Parallel extraction returns the pages in page order, every run. The
    /// document is six pages built in the test: the tracked fixture this used
    /// had one page, so the test skipped itself and checked nothing.
    #[test]
    fn test_parallel_preserves_page_order() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("numbered.pdf");
        std::fs::write(&path, numbered_pages(6)).expect("write fixture");

        // Extract serially
        let doc = PdfDocument::open(&path).unwrap();
        let page_count = doc.page_count().unwrap();
        assert_eq!(page_count, 6);
        let serial: Vec<String> = (0..page_count)
            .map(|i| doc.extract_text(i).unwrap())
            .collect();

        // Run parallel extraction several times to test ordering stability
        for _ in 0..5 {
            let parallel = ParallelExtractor::extract_all_text(&path).unwrap();
            assert_eq!(serial.len(), parallel.len());
            for (i, (s, p)) in serial.iter().zip(parallel.iter()).enumerate() {
                assert_eq!(s, p, "page {} text differs on repeated parallel run", i);
            }
        }
    }

    /// The pages are read from one document, the document-wide pass once:
    /// each page's content stream is interpreted at most twice, once by the
    /// pass and once for its own text. A document per worker read every page
    /// in each worker's pass as well.
    #[test]
    fn test_parallel_extraction_interprets_each_page_at_most_twice() {
        let pages = 12;
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("numbered.pdf");
        std::fs::write(&path, numbered_pages(pages)).expect("write fixture");
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("pool");
        let doc = PdfDocument::open(&path).expect("open");
        let text = pool
            .install(|| ParallelExtractor::pages_in_parallel(&doc, |i| doc.extract_text(i)))
            .expect("text");
        assert_eq!(
            text,
            pool.install(|| ParallelExtractor::extract_all_text(&path))
                .unwrap()
        );
        assert_eq!(text.len(), pages);
        assert!(text[pages - 1].contains("Page number 12"), "{text:?}");
        assert!(
            doc.content_interpretations() <= 2 * pages,
            "{} interpretations of {pages} pages",
            doc.content_interpretations()
        );
    }
}
