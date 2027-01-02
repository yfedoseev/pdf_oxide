//! What the offsets of a file with bytes before its header count from.
//!
//! ISO 32000-1:2008 §7.5.4 counts them from the beginning of the file, and the header is its
//! first line (§7.5.2). Where something stands before it, files are met that count from either.

use crate::document::PdfDocument;

/// What the offsets of an update count from where the file has bytes before its header: an
/// update states them as the file it is added to does, so that they are read the same way.
#[derive(Clone, Copy, Default)]
pub(crate) struct OffsetBases {
    /// What the entries of a cross-reference section count from.
    pub(crate) entries: u64,
    /// What `startxref` and `/Prev` count from.
    pub(crate) sections: u64,
}

impl OffsetBases {
    /// Those of `doc`, read from `pdf`, whose last section `startxref` puts at `previous`.
    pub(crate) fn of(doc: &PdfDocument, pdf: &[u8], previous: u64) -> Self {
        let sections = base_of_section_offset(doc, pdf, previous);
        // A table that was rebuilt says nothing of what its entries counted
        // from; its `startxref` does.
        let entries = if doc.xref_was_rebuilt() {
            sections
        } else {
            doc.xref_base()
        };
        Self { entries, sections }
    }
}

/// What the `startxref` value `offset` of `pdf` counts from: the header's
/// offset when the section is there and not at the value itself.
fn base_of_section_offset(doc: &PdfDocument, pdf: &[u8], offset: u64) -> u64 {
    let is_section = |at: u64| {
        let at = usize::try_from(at).unwrap_or(usize::MAX);
        let rest = pdf.get(at..).unwrap_or_default().trim_ascii_start();
        // A table, or the object header of a cross-reference stream.
        let mut words = rest
            .split(u8::is_ascii_whitespace)
            .filter(|w| !w.is_empty())
            .take(3);
        rest.starts_with(b"xref")
            || (words
                .by_ref()
                .take(2)
                .all(|w| w.iter().all(u8::is_ascii_digit))
                && words.next().is_some_and(|w| w.starts_with(b"obj")))
    };
    let header = doc.header_offset();
    if header > 0 && !is_section(offset) && is_section(offset.saturating_add(header)) {
        header
    } else {
        0
    }
}
