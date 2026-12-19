//! What a run of content is when it is not the page's content (ISO 32000-1
//! §14.8.2.2): its artifact kind.

/// Artifact type classification per PDF Spec Section 14.8.2.2
///
/// Artifacts are content that is not part of the document's logical structure,
/// such as headers, footers, page numbers, and decorative elements.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub enum ArtifactType {
    /// Pagination artifacts (headers, footers, page numbers)
    Pagination(PaginationSubtype),
    /// Layout artifacts (ruled lines, backgrounds, borders)
    Layout,
    /// Page artifacts (full-page backgrounds, watermarks)
    Page,
    /// Background graphics or decorations
    Background,
    /// An artifact that names no type (a bare `/Artifact BMC`, or a property
    /// list without `/Type`): "a generic artifact" (ISO 32000-1:2008
    /// §14.8.2.2.2).
    Generic,
    /// A running head or foot the library infers from a constant line set
    /// apart at one place at the page edge on most pages. The file does not
    /// declare it, so consumers that delete text on the strength of a
    /// declaration (the office export) leave it.
    InferredRunningLine,
    /// A run drawn over other text at one place on most pages (an overlay
    /// stamp), or content an optional-content group declares as artwork
    /// (`/Usage /PageElement /Subtype /FG`, `/BG`, `/L`). It is read after
    /// the page, and left out when artifacts are not wanted.
    InferredOverlay,
}

/// Pagination artifact subtypes per PDF Spec Section 14.8.2.2.1
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub enum PaginationSubtype {
    /// Page header content
    Header,
    /// Page footer content
    Footer,
    /// Watermark overlay
    Watermark,
    /// Page number
    PageNumber,
    /// Other pagination element
    Other,
}
