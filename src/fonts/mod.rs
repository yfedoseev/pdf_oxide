//! Font handling and encoding.
//!
//! This module provides font dictionary parsing, encoding handling,
//! and ToUnicode CMap parsing for accurate text extraction.
//!
//! # PDF Creation (v0.3.0)
//!
//! For PDF creation with embedded fonts, this module also provides:
//! - `truetype_parser` - Parse TTF/OTF fonts for embedding
//! - `font_subsetter` - Subset fonts to reduce file size
//! - `encoding` - Unicode encoding support for CID fonts

mod adobe_glyph_list;
pub(crate) mod annex_d_names;
/// CFF font encoding parser for extracting built-in encoding from CFF FontFile data.
pub mod bundled;
pub mod cff_encoding;
// Defines deprecated types (kept until 0.4.0); their own uses are allowed.
#[allow(deprecated)]
pub mod character_mapper;
/// CID to Unicode mappings for predefined Adobe CJK character collections.
pub mod cid_mappings;
pub mod cmap;
pub(crate) mod cmap_cost;
pub mod cmap_injector;
pub mod encoding;
pub mod encoding_normalizer;
pub mod font_dict; // Private module - only used internally by font_dict
pub mod font_subsetter;
pub mod form_fallback;
/// Process-level cross-document font cache for batch processing.
pub mod global_cache;
pub(crate) mod int_hash;
pub(crate) mod mac_glyph_order;
pub mod non_text_detection;
pub(crate) mod outline_cost;
/// Adobe predefined CIDFont base-name registry for substitution when the PDF
/// references one of the Adobe-Japan1 / Adobe-GB1 / Adobe-CNS1 / Adobe-Korea1
/// faces (Ryumin-Light, GothicBBB-Medium, STSong-Light, …) without embedding
/// glyph outlines. ISO 32000-2 §9.7.5.2 mandates support for these collections.
pub mod predefined_cidfont;
pub(crate) mod predefined_cmap;
/// How a code was mapped to Unicode: part of the text model (`crate::model`).
pub use crate::model::provenance;
pub(crate) mod std14_ink_extents;
pub(crate) mod std14_upper_widths;
pub(crate) mod symbol_dingbats_widths;
mod symbol_font_codes;
pub(crate) mod symbol_names;
/// TrueType font CMap parsing for glyph-to-character mapping.
pub mod truetype_cmap;
/// TrueType/OpenType font parser for PDF embedding (v0.3.0).
pub mod truetype_parser;
/// Type 1 font encoding parser for extracting built-in encoding from FontFile data.
pub mod type1_encoding;
pub mod type1_program;
/// The one glyph decoder shared by extraction and rendering.
pub(crate) mod unicode_decode;
/// System Unicode font fallback for office round-trip.
pub mod unicode_fallback;
pub(crate) mod zapf_dingbats;

#[allow(deprecated)]
pub use character_mapper::{CharacterMapper, PredefinedCMapConfig};
pub use cmap::{parse_cid_cmap, parse_tounicode_cmap, CMap, CidCMap, LazyCMap};
pub use encoding::UnicodeEncoder;
pub use encoding_normalizer::EncodingNormalizer;
pub(crate) use font_dict::TOO_MANY_WIDTHS_BY_CID;
pub use font_dict::{CIDSystemInfo, CIDToGIDMap, Encoding, FontInfo, VerticalMetrics};
pub use font_subsetter::{subset_font_bytes, FontSubsetter, GlyphRemapper, SubsetError};
pub use non_text_detection::{
    CharacterConfidence, ConfidenceReason, NonTextDetector, NonTextStats,
};
pub use provenance::MappingProvenance;
pub use truetype_cmap::TrueTypeCMap;
pub use truetype_parser::{FontMetrics, TrueTypeError, TrueTypeFont, TrueTypeResult};
