//! True / destructive redaction and document sanitization.
//!
//! Replaces the prior *cosmetic* redaction (a filled rectangle drawn over
//! content whose underlying bytes survived) with physical content removal
//! and a document-wide sanitization pass, per ISO 32000-1:2008 §12.5.6.23:
//! *"shall remove all traces of the specified content … clipping or image
//! masks shall not be used to hide that data."*
//!
//! The capability is built incrementally. One responsibility
//! per submodule (SRP); the geometric region model lands first and is the
//! shared input to every pruner. The
//! pruners (text/image/path/xobject), the font scrubber, the sanitizer and
//! the orchestrating engine follow as subsequent submodules.

#![forbid(unsafe_code)]

pub mod classify;
pub mod engine;
pub(crate) mod font_measures;
pub mod font_scrub;
pub mod image_prune;
mod known_place;
mod line_shift;
pub mod options;
pub mod overlay;
mod painted_path;
pub mod path_prune;
pub mod region;
pub mod sanitize;
pub mod serialize;
pub mod text_engine;
pub mod text_prune;
mod unused_state;

pub use classify::Classification;
pub(crate) use engine::{covered, redact_content, RedactedContent, TouchedMarks};
pub use engine::{redact_content_stream, FontInfoMetrics, PaintResources};
pub use options::{OcgPolicy, RedactionOptions, RedactionReport};
pub(crate) use region::RegionLooks;
pub use region::{RedactionRegion, RegionSet, DEFAULT_EDGE_PADDING};
pub use sanitize::{sanitize_catalog, sanitize_page, CatalogScrub, PageScrub, SanitizeCounts};
pub use text_engine::XObjectPlacement;
