//! Public configuration and reporting types for destructive redaction
//! (feature plan §5.1).
//!
//! These cross every binding surface, so they follow the workspace rule
//! for public option/report types: `#[non_exhaustive]` + `Default` so a
//! later field is non-breaking. They carry no logic (SRP) — the engine
//! consumes [`RedactionOptions`] and produces a [`RedactionReport`].

use super::region::DEFAULT_EDGE_PADDING;

/// What to do with Optional Content Groups (layers) during sanitization
/// (ISO 32000-1:2008 §8.11; feature plan §4.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum OcgPolicy {
    /// Keep all OCGs as-is (only geometric redaction is applied).
    Keep,
    /// Remove OFF-by-default groups and their `BDC … EMC` spans so a
    /// hidden layer cannot be toggled back on. The default — a hidden
    /// layer is the classic redaction leak.
    ///
    /// The font, the position and the clip that a hidden layer sets for what
    /// follows it stay (§8.11.3.2). A clip that is no box and meets a region
    /// is refused, as its outline can be that of hidden letters. Hidden text
    /// in a clipping mode does not clip what follows, as in the page images.
    #[default]
    StripHidden,
    /// Flatten to the default-visible configuration and discard the rest
    /// of `/OCProperties`.
    Flatten,
}

/// Options controlling a destructive redaction / sanitization pass.
///
/// Text that follows removed text on its line is moved back to the region, by less
/// than its own size, as its place would tell how wide the removed text was. Text
/// after a gap wider than its size, as in the next column, and text in a clip of its
/// own stay. So does what is no text: an underline, a highlight or a link of moved
/// text is then beside it. The place of what stays can still tell that width, and so
/// can the end of a justified line. Where that matters, mark the whole line, or the
/// underline too.
///
/// Defaults are *safe*: metadata, JavaScript and embedded files are
/// scrubbed, hidden layers stripped, and an opaque overlay is drawn even
/// when the source `/Redact` annotation had no `/IC` (a transparent
/// "removed" area is visually confusing and risks operator error —
/// feature plan §4.2 step 4).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RedactionOptions {
    /// Scrub document/XMP/image metadata (`/Info`, `/Metadata`,
    /// `/PieceInfo`). Default `true`.
    pub scrub_metadata: bool,
    /// Remove document/field JavaScript and `/OpenAction`/`/AA`.
    /// Default `true`.
    pub remove_javascript: bool,
    /// Remove `/EmbeddedFiles`, file annotations and `/AF` arrays.
    /// Default `true`.
    pub remove_embedded_files: bool,
    /// Optional-content (layer) handling. Default [`OcgPolicy::StripHidden`].
    pub optional_content: OcgPolicy,
    /// Minimum region edge padding in points. Default
    /// [`DEFAULT_EDGE_PADDING`]; the effective padding is
    /// `max(this, 0.02 * region_height)` (feature plan §4.1).
    pub edge_padding: f32,
    /// Overlay fill when the source has no `/IC` (DeviceRGB).
    /// Default `[0.0, 0.0, 0.0]` (black).
    pub default_fill: [f32; 3],
    /// Draw a solid overlay even when no `/IC` was supplied.
    /// Default `true`.
    pub draw_overlay_when_no_ic: bool,
    /// Emit ISO 32000-2 `Redaction` artifact tags when a structure tree
    /// is present. Default `false`.
    pub emit_redaction_artifacts: bool,
}

impl Default for RedactionOptions {
    fn default() -> Self {
        Self {
            scrub_metadata: true,
            remove_javascript: true,
            remove_embedded_files: true,
            optional_content: OcgPolicy::StripHidden,
            edge_padding: DEFAULT_EDGE_PADDING,
            default_fill: [0.0, 0.0, 0.0],
            draw_overlay_when_no_ic: true,
            emit_redaction_artifacts: false,
        }
    }
}

/// What a redaction pass actually removed — returned to every binding so
/// callers can assert the redaction did real work (feature plan §5.1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct RedactionReport {
    /// Number of regions applied.
    pub regions: usize,
    /// Glyphs physically removed from content streams.
    pub glyphs_removed: usize,
    /// Images whose covered pixels were overwritten and re-encoded.
    pub images_modified: usize,
    /// Images deleted entirely (fully covered).
    pub images_removed: usize,
    /// Path subpaths dropped or geometry-clipped.
    pub paths_pruned: usize,
    /// Shared XObjects/patterns/Type3 fonts cloned-and-specialized.
    pub xobjects_specialized: usize,
    /// Count of removed top-level objects. For destructive redaction
    /// this is annotations dropped (`/Redact` and overlapping markup).
    /// `RedactionReport` is also the return type of
    /// [`crate::editor::DocumentEditor::sanitize_document`], where this
    /// instead counts the sanitized document-level roots that were
    /// stripped (`/Info`, catalog XMP `/Metadata`, document JavaScript,
    /// `/Names/EmbeddedFiles`) — i.e. "top-level items removed", not
    /// necessarily annotations. Treat it as a did-work signal, not an
    /// annotation-specific metric, when consuming a sanitize report.
    pub annotations_removed: usize,
    /// Fonts that removed text was in, counted on each page. A save writes the
    /// widths, names and `/ToUnicode` text of such a font only for what the
    /// document still shows in it. A font that cannot be reduced so, as one written
    /// in the resources themselves, is saved whole with a warning
    /// ([`PdfDocument::structured_warnings`](crate::PdfDocument::structured_warnings)),
    /// and an embedded font program is always written whole.
    pub fonts_scrubbed: usize,
    /// Total bytes removed from the document (best-effort estimate).
    pub bytes_removed: u64,
}

#[cfg(test)]
#[path = "_tests/options__tests.rs"]
mod tests;
