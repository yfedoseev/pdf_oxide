//! What document-wide work reading one page may do.
//!
//! Reading a page interprets that page's content stream (ISO 32000-1 §7.8.2).
//! Some of what this library does with a page is not about the page alone:
//! a running head or foot is text that recurs at one place on most pages,
//! and only a pass over the document finds it. [`PageReadOptions`] says
//! whether a page read may run that pass, so a caller who wants one page
//! can have that page and no other read.

use std::str::FromStr;

/// When the running heads, running feet and overlay stamps a document
/// repeats are looked for. They are found by reading the pages of the
/// document (every page of a short one, an evenly spaced sample of a long
/// one) and judging which lines recur at one place.
///
/// Text marked as an artifact by the document itself (§14.8.2.2) and a bare
/// page number alone on its line in the page's margin band are recognised
/// from the page alone, in every mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RunningArtifacts {
    /// Never look: each page is read as if it were the document's only
    /// page, and a page read interprets that page alone. The document's own
    /// spelling of its hyphenated words, which the pass also gathers, is not
    /// read either: a line-end hyphen is judged without it. Markdown and
    /// HTML still read a sample of the pages for the size the document's
    /// body is set in, a statistic of their own.
    Off,
    /// Look once a second page is read. The first page read is read as with
    /// [`RunningArtifacts::Off`], and keeps that result; each other page is
    /// read as with [`RunningArtifacts::Document`]. For a caller that may
    /// stop after one page and wants that page alone read, and the running
    /// heads of a longer read found.
    Lazy,
    /// Look on the first page read, so every page, the first included, is
    /// read with what the pass found. The default.
    #[default]
    Document,
}

impl RunningArtifacts {
    /// The name of the mode, as [`RunningArtifacts::from_str`] reads it:
    /// `"off"`, `"lazy"` or `"document"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Lazy => "lazy",
            Self::Document => "document",
        }
    }
}

impl FromStr for RunningArtifacts {
    type Err = crate::error::Error;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "off" => Ok(Self::Off),
            "lazy" => Ok(Self::Lazy),
            "document" => Ok(Self::Document),
            other => Err(crate::error::Error::InvalidOperation(format!(
                "running artifacts {other:?}: expected \"off\", \"lazy\" or \"document\""
            ))),
        }
    }
}

impl std::fmt::Display for RunningArtifacts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What becomes of text a clip hides: text drawn outside a form XObject's
/// `/BBox` (ISO 32000-1 Table 95) or outside the clipping path (§8.5.4),
/// which a viewer does not show.
///
/// A glyph is clipped when less than a tenth of its box lies in the region the
/// clips leave visible; a run of text when that holds of the box of the marks
/// it lays down. A glyph or run a fair part of which the region shows is kept.
/// A clipping path of upright rectangles bounds that region exactly; one of
/// any other shape by the box of its points.
///
/// Whatever the policy, [`crate::PdfDocument::extract_spans`] and
/// [`crate::PdfDocument::extract_chars`] carry clipped text with `clipped`
/// set. The policy decides the page's reading: its plain text, Markdown,
/// HTML, words, lines, search, the office conversions and
/// [`crate::PdfDocument::extract_visible_spans`], which the bindings return.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ClippedText {
    /// Leave clipped text out of the page's reading. The default.
    #[default]
    Omit,
    /// Keep clipped text in the page's reading as well, flagged.
    Keep,
}

impl ClippedText {
    /// The name of the policy, as [`ClippedText::from_str`] reads it:
    /// `"omit"` or `"keep"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Omit => "omit",
            Self::Keep => "keep",
        }
    }
}

impl FromStr for ClippedText {
    type Err = crate::error::Error;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "omit" => Ok(Self::Omit),
            "keep" => Ok(Self::Keep),
            other => Err(crate::error::Error::InvalidOperation(format!(
                "clipped text {other:?}: expected \"omit\" or \"keep\""
            ))),
        }
    }
}

/// What document-wide work a page read may do; set on a document with
/// [`crate::PdfDocument::with_page_read_options`] or
/// [`crate::PdfDocument::set_page_read_options`]. The default reads every
/// page as this library always has.
///
/// ```
/// use pdf_oxide::page_read_options::{PageReadOptions, RunningArtifacts};
///
/// let one_page = PageReadOptions::default().with_running_artifacts(RunningArtifacts::Off);
/// assert_eq!(one_page.running_artifacts, RunningArtifacts::Off);
/// assert_eq!(PageReadOptions::default().running_artifacts, RunningArtifacts::Document);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub struct PageReadOptions {
    /// When the running heads and feet of the document are looked for.
    pub running_artifacts: RunningArtifacts,
    /// Whether text a clip hides is left out or kept and flagged.
    pub clipped_text: ClippedText,
}

impl PageReadOptions {
    /// These options with `running_artifacts`.
    pub fn with_running_artifacts(mut self, running_artifacts: RunningArtifacts) -> Self {
        self.running_artifacts = running_artifacts;
        self
    }

    /// These options with `clipped_text`.
    pub fn with_clipped_text(mut self, clipped_text: ClippedText) -> Self {
        self.clipped_text = clipped_text;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_running_artifact_modes_read_back_from_their_names() {
        for mode in [
            RunningArtifacts::Off,
            RunningArtifacts::Lazy,
            RunningArtifacts::Document,
        ] {
            assert_eq!(mode.as_str().parse::<RunningArtifacts>().expect("mode"), mode);
            assert_eq!(mode.to_string(), mode.as_str());
        }
        assert!("Document".parse::<RunningArtifacts>().is_err());
        assert!("".parse::<RunningArtifacts>().is_err());
    }

    #[test]
    fn test_clipped_text_policies_read_back_from_their_names_and_omit_by_default() {
        for mode in [ClippedText::Omit, ClippedText::Keep] {
            assert_eq!(mode.as_str().parse::<ClippedText>().expect("mode"), mode);
        }
        assert!("Keep".parse::<ClippedText>().is_err());
        assert_eq!(PageReadOptions::default().clipped_text, ClippedText::Omit);
    }

    #[test]
    fn test_the_default_options_look_for_running_artifacts_document_wide() {
        assert_eq!(PageReadOptions::default().running_artifacts, RunningArtifacts::Document);
    }
}
