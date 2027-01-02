//! Layout analysis algorithms for PDF documents.
//!
//! This module provides algorithms for analyzing document layout:
//! - DBSCAN clustering (characters → words → lines)
//! - Reading order determination
//! - Font clustering and normalization
//! - Bounded text extraction (v0.3.1)

pub mod area_filter;
pub(crate) mod cell_band_index;
pub(crate) mod cell_tokens;
pub mod clustering;
pub mod column_thresholds;
pub(crate) mod compact_spans;
pub mod document_analyzer;
pub(crate) mod first_box_at;
pub mod font_stats;
pub(crate) mod heights;
pub(crate) mod line_bands;
pub(crate) mod overdrawn;
pub mod reading_order;
pub mod region_classifier;
pub(crate) mod side_by_side;
pub mod text_block;
pub(crate) mod whitespace_cover;

// Phase 2: Core architectural components
pub mod bold_validation;
pub mod font_normalization;

// Re-export main types
pub use area_filter::{LayoutObjectSpatial, RectFilterMode, SpatialCollectionFiltering};
pub use document_analyzer::{AdaptiveLayoutParams, DocumentProperties};
pub use font_stats::PageFontStats;
#[allow(deprecated)]
pub use reading_order::graph_based_reading_order;
pub use region_classifier::{classify_region, RegionClass};
pub use text_block::{
    Color, FontCaps, FontWeight, PageText, TextBlock, TextChar, TextLine, TextSpan, Word,
};

// Re-export Phase 2 components
pub use bold_validation::{BoldGroup, BoldMarkerDecision, BoldMarkerValidator};
pub use font_normalization::{FontWeightNormalizer, NormalizedSpan, SpanType};
