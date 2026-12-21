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
#[path = "_tests/parallel__tests.rs"]
mod tests;
