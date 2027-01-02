//! Page label extraction from PDF documents.
//!
//! Extracts page labeling information from PDF documents that define custom
//! page numbering schemes. See ISO 32000-1:2008, Section 12.4.2 - Page Labels.
//!
//! PDF page labels allow documents to have different numbering styles for
//! different sections. For example, a document might have:
//! - Roman numerals (i, ii, iii, iv) for the preface
//! - Arabic numerals (1, 2, 3) for the main content
//! - Prefixed numerals (A-1, A-2) for appendices

use crate::document::PdfDocument;
use crate::error::{Error, Result};
use crate::limits::Allowance;
use crate::object::Object;

#[cfg(test)]
use crate::model::page_labels::{to_alpha, to_roman, MAX_ALPHA_LABEL_REPEATS};
pub use crate::model::page_labels::{PageLabelRange, PageLabelStyle};

/// Depth cap for the `/Kids` walk of a `/PageLabels` number tree, matching
/// `MAX_RECURSION_DEPTH` in the document module's colour-space walker.
const MAX_NUMBER_TREE_DEPTH: u32 = 100;

/// The most bytes the prefixes of a document's page labels come to, in the ranges
/// and on the pages. Any number of ranges may name one label dictionary.
const MAX_LABEL_BYTES: usize = if cfg!(test) {
    1024 * 1024
} else {
    64 * 1024 * 1024
};

/// Page labels extractor.
pub struct PageLabelExtractor;

impl PageLabelExtractor {
    /// Decode a text string (§7.9.2.2) with the crate's one decoder.
    fn decode_text_string(bytes: &[u8]) -> Option<String> {
        Some(crate::text_string::decode_text_string(bytes))
    }

    /// Parse a page label dictionary.
    fn parse_label_dict(
        doc: &PdfDocument,
        dict_obj: &Object,
        prefixes: &Allowance,
    ) -> Result<PageLabelRange> {
        let dict_resolved = doc.resolve_shared(dict_obj)?;
        let dict = dict_resolved
            .as_dict()
            .ok_or_else(|| Error::InvalidPdf("Page label entry is not a dictionary".to_string()))?;

        let mut range = PageLabelRange::default();

        // /S - numbering style (optional)
        if let Some(style_obj) = dict.get("S") {
            if let Some(style_name) = style_obj.as_name() {
                range.style = PageLabelStyle::from_name(style_name);
            }
        } else {
            range.style = PageLabelStyle::None;
        }

        // /P - prefix string (optional)
        if let Some(prefix_obj) = dict.get("P") {
            if let Some(prefix_bytes) = prefix_obj.as_string() {
                if !prefixes.take(prefix_bytes.len()) {
                    return Err(Self::too_long());
                }
                if let Some(prefix_str) = Self::decode_text_string(prefix_bytes) {
                    range.prefix = Some(prefix_str);
                }
            }
        }

        // /St - starting value (optional, default 1)
        if let Some(st_obj) = dict.get("St") {
            if let Some(st_val) = st_obj.as_integer() {
                if let Ok(st) = u64::try_from(st_val) {
                    if st > 0 {
                        range.start_value = st;
                    }
                }
            }
        }

        Ok(range)
    }

    /// Parse a number tree to extract page label ranges.
    ///
    /// Number trees can have:
    /// - /Nums array: direct array of [key, value, key, value, ...]
    /// - /Kids array: array of intermediate nodes
    ///
    /// ISO 32000-1:2008 §7.9.7 describes a number tree as a tree, but nothing
    /// in the file format stops a `/Kids` array from naming an ancestor. The
    /// walk is therefore bounded the same way the crate's two other tree
    /// walkers are — a visited set keyed on `ObjectRef` plus a depth cap. A
    /// malformed tree degrades to the ranges found so far with a warning,
    /// because page labelling is an extraction feature; without the guards it
    /// recursed until the stack overflowed, which is a process abort rather
    /// than a catchable panic.
    fn parse_number_tree(doc: &PdfDocument, tree_obj: &Object) -> Result<Vec<PageLabelRange>> {
        let mut visited = std::collections::HashSet::new();
        let prefixes = Allowance::of(MAX_LABEL_BYTES);
        Self::parse_number_tree_inner(doc, tree_obj, &mut visited, &prefixes, 0)
    }

    fn parse_number_tree_inner(
        doc: &PdfDocument,
        tree_obj: &Object,
        visited: &mut std::collections::HashSet<crate::object::ObjectRef>,
        prefixes: &Allowance,
        depth: u32,
    ) -> Result<Vec<PageLabelRange>> {
        if depth >= MAX_NUMBER_TREE_DEPTH {
            log::warn!(
                "PageLabels number tree deeper than {MAX_NUMBER_TREE_DEPTH} levels; \
                 stopping the walk here"
            );
            return Ok(Vec::new());
        }
        // A node, or an array of one, that is reached twice is a cycle or stands for
        // two nodes at once, not a deeper tree. Only what is indirect can be: a value
        // written in place has one place.
        let mut is_new = |value: &Object| {
            let is_new = value.as_reference().is_none_or(|at| visited.insert(at));
            if !is_new {
                log::warn!("PageLabels number tree reaches an object again; leaving it out");
            }
            is_new
        };
        if !is_new(tree_obj) {
            return Ok(Vec::new());
        }

        let tree_resolved = doc.resolve_shared(tree_obj)?;
        let tree_dict = tree_resolved
            .as_dict()
            .ok_or_else(|| Error::InvalidPdf("PageLabels is not a dictionary".to_string()))?;

        let mut ranges = Vec::new();

        // Check for /Nums array (leaf node)
        if let Some(nums_obj) = tree_dict.get("Nums").filter(|nums| is_new(nums)) {
            let nums_resolved = doc.resolve_shared(nums_obj)?;
            if let Some(nums_arr) = nums_resolved.as_array() {
                // Parse pairs: [page_index, label_dict, page_index, label_dict, ...]
                let mut i = 0;
                while i + 1 < nums_arr.len() {
                    let page_index_obj = &nums_arr[i];
                    let label_dict_obj = &nums_arr[i + 1];

                    if let Some(page_index) = page_index_obj.as_integer() {
                        if page_index >= 0 {
                            let mut label_range =
                                Self::parse_label_dict(doc, label_dict_obj, prefixes)?;
                            label_range.start_page = page_index as usize;
                            ranges.push(label_range);
                        }
                    }

                    i += 2;
                }
            }
        }

        // Check for /Kids array (intermediate node)
        if let Some(kids_obj) = tree_dict.get("Kids").filter(|kids| is_new(kids)) {
            let kids_resolved = doc.resolve_shared(kids_obj)?;
            if let Some(kids_arr) = kids_resolved.as_array() {
                for kid_obj in kids_arr {
                    let kid_ranges =
                        Self::parse_number_tree_inner(doc, kid_obj, visited, prefixes, depth + 1)?;
                    ranges.extend(kid_ranges);
                }
            }
        }

        // Sort by start_page
        ranges.sort_by_key(|r| r.start_page);

        Ok(ranges)
    }

    /// Extract all page label ranges from a PDF document.
    ///
    /// # Arguments
    ///
    /// * `doc` - The PDF document to extract page labels from
    ///
    /// # Returns
    ///
    /// A vector of page label ranges, sorted by start_page.
    /// Returns an empty vector if no page labels are defined.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use pdf_oxide::document::PdfDocument;
    /// use pdf_oxide::extractors::page_labels::PageLabelExtractor;
    ///
    /// let mut doc = PdfDocument::open("book.pdf")?;
    /// let labels = PageLabelExtractor::extract(&mut doc)?;
    ///
    /// for range in &labels {
    ///     println!("Page {} starts with style {:?}", range.start_page, range.style);
    /// }
    /// # Ok::<(), pdf_oxide::error::Error>(())
    /// ```
    pub fn extract(doc: &PdfDocument) -> Result<Vec<PageLabelRange>> {
        // Label prefixes are encrypted strings: a locked document refuses.
        doc.require_strings_readable()?;
        #[cfg(test)]
        EXTRACTS.with(|n| n.set(n.get() + 1));
        // Get document catalog
        let catalog = doc.catalog_shared()?;
        let catalog_dict = catalog
            .as_dict()
            .ok_or_else(|| Error::InvalidPdf("Catalog is not a dictionary".to_string()))?;

        let Some(page_labels) = catalog_dict.get("PageLabels") else {
            return Ok(Vec::new());
        };
        let ranges = Self::parse_number_tree(doc, page_labels)?;
        Self::refuse_endless_labels(&ranges, doc.page_count()?)?;
        Ok(ranges)
    }

    /// The error when the labels of `pages` pages come to more than
    /// [`MAX_LABEL_BYTES`]: each page of a range has its prefix again.
    fn refuse_endless_labels(ranges: &[PageLabelRange], pages: usize) -> Result<()> {
        let ends = ranges.iter().skip(1).map(|next| next.start_page);
        let bytes = ranges
            .iter()
            .zip(ends.chain([pages]))
            .map(|(range, end)| {
                let prefix = range.prefix.as_ref().map_or(0, String::len);
                // The prefix itself, and once for each page labelled with it.
                prefix.saturating_mul(1 + end.min(pages).saturating_sub(range.start_page))
            })
            .fold(0, usize::saturating_add);
        if bytes > MAX_LABEL_BYTES {
            return Err(Self::too_long());
        }
        Ok(())
    }

    fn too_long() -> Error {
        Error::InvalidPdf(format!(
            "the prefixes of the page labels come to more than {MAX_LABEL_BYTES} bytes"
        ))
    }

    /// Get the label for a specific page.
    ///
    /// # Arguments
    ///
    /// * `ranges` - The page label ranges (from `extract`)
    /// * `page_index` - Zero-based page index
    ///
    /// # Returns
    ///
    /// The formatted page label, or a default decimal label if no
    /// label range covers the page.
    pub fn get_label(ranges: &[PageLabelRange], page_index: usize) -> String {
        // Find the range that applies to this page
        // (the last range with start_page <= page_index)
        let range = ranges.iter().rev().find(|r| r.start_page <= page_index);

        match range {
            Some(r) => r.format_label(page_index),
            None => {
                // No label defined, use default (1-based page number)
                (page_index + 1).to_string()
            },
        }
    }

    /// Get labels for all pages in a document.
    ///
    /// # Arguments
    ///
    /// * `ranges` - The page label ranges (from `extract`)
    /// * `page_count` - Total number of pages in the document
    ///
    /// # Returns
    ///
    /// A vector of page labels, one for each page.
    pub fn get_all_labels(ranges: &[PageLabelRange], page_count: usize) -> Vec<String> {
        if !ranges.is_sorted_by_key(|range| range.start_page) {
            return (0..page_count)
                .map(|i| Self::get_label(ranges, i))
                .collect();
        }
        let mut begun = 0;
        (0..page_count)
            .map(|i| {
                while ranges.get(begun).is_some_and(|next| next.start_page <= i) {
                    begun += 1;
                }
                Self::get_label(&ranges[begun.saturating_sub(1)..begun], i)
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "_tests/page_labels__tests.rs"]
mod tests;

#[cfg(test)]
thread_local! {
    /// Times this thread read a document's page labels, for tests of how often
    /// they are read.
    pub(crate) static EXTRACTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
