// SPDX-License-Identifier: MIT OR Apache-2.0
// Allow some clippy lints that are too pedantic for this project
#![allow(clippy::type_complexity)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::enum_variant_names)]
#![allow(clippy::wrong_self_convention)]
#![allow(clippy::explicit_counter_loop)]
#![allow(clippy::doc_overindented_list_items)]
#![allow(clippy::should_implement_trait)]
#![allow(clippy::redundant_guards)]
#![allow(clippy::regex_creation_in_loops)]
#![allow(clippy::manual_find)]
#![allow(clippy::match_like_matches_macro)]
#![allow(clippy::collapsible_match)]
// Allow unused for tests
#![cfg_attr(test, allow(dead_code))]
#![cfg_attr(test, allow(unused_variables))]

//! # PDF Oxide
//!
//! A PDF library for Rust, with bindings for Python and eighteen other languages: text,
//! Markdown and HTML extraction, PDF creation and editing. MIT OR Apache-2.0 licensed.
//!
//! ## Performance
//!
//! A speed figure is only meaningful with the corpus it was measured on, so the measured
//! figures are kept in one place with their corpus named beside each: the
//! [Performance section of the README](https://github.com/yfedoseev/pdf_oxide#performance).
//! On its 3,830 conformance and regression PDFs (veraPDF, Mozilla pdf.js, DARPA SafeDocs;
//! 4.4 KB median file size) every file passes, at a median 0.8 ms per document; results on
//! real-world documents are reported separately there and are not the same.
//!
//! ## Core Features
//!
//! ### Reading & Extraction
//! - **Text Extraction**: Character, span, and page-level with font metadata and bounding boxes
//! - **Reading Order**: 4 pluggable strategies (XY-Cut, Structure Tree, Geometric, Simple)
//! - **Complex Scripts**: RTL (Arabic/Hebrew), CJK (Japanese/Korean/Chinese), Devanagari, Thai
//! - **Format Conversion**: PDF → Markdown, HTML, PlainText
//! - **Image Extraction**: Content streams, Form XObjects, inline images
//! - **Forms & Annotations**: Read/write form fields, all annotation types, bookmarks
//! - **Text Search**: Regex and case-insensitive search with page-level results
//!
//! ### Writing & Creation
//! - **PDF Generation**: Fluent DocumentBuilder API for programmatic PDF creation
//! - **Format Conversion**: Markdown → PDF, HTML → PDF, Plain Text → PDF, Image → PDF
//! - **Advanced Graphics**: Path operations, image embedding, table generation
//! - **Font Embedding**: Automatic font subsetting for compact output
//! - **Interactive Forms**: Fillable forms with text fields, checkboxes, radio buttons, dropdowns
//! - **QR Codes & Barcodes**: Code128, EAN-13, UPC-A (feature flag: `barcodes`)
//!
//! ### Editing
//! - **DOM-like API**: Query and modify PDF content with strongly-typed wrappers
//! - **Element Modification**: Find and replace text, modify images, paths, tables
//! - **Page Operations**: Add, remove, reorder, merge, rotate, crop pages
//! - **Encryption**: AES-256, password protection
//! - **Incremental Saves**: Efficient appending without full rewrite
//!
//! ### Compliance
//! - **PDF/A**: Validation and conversion
//! - **PDF/UA**: Accessibility checks
//! - **PDF/X**: Print production validation
//!
//! ## Quick Start - Rust
//!
//! ```ignore
//! use pdf_oxide::PdfDocument;
//! use pdf_oxide::pipeline::{TextPipeline, TextPipelineConfig};
//! use pdf_oxide::pipeline::converters::OutputConverter;
//! use pdf_oxide::pipeline::converters::MarkdownOutputConverter;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Open a PDF
//! let mut doc = PdfDocument::open("paper.pdf")?;
//!
//! // Extract text with reading order (multi-column support)
//! let spans = doc.extract_spans(0)?;
//! let config = TextPipelineConfig::default();
//! let pipeline = TextPipeline::with_config(config.clone());
//! let ordered_spans = pipeline.process(spans, Default::default())?;
//!
//! // Convert to Markdown
//! let converter = MarkdownOutputConverter::new();
//! let markdown = converter.convert(&ordered_spans, &config)?;
//! println!("{}", markdown);
//! # Ok(())
//! # }
//! ```
//!
//! ## Quick Start - Python
//!
//! ```text
//! from pdf_oxide import PdfDocument
//!
//! # Open and extract with automatic reading order
//! doc = PdfDocument("paper.pdf")
//! markdown = doc.to_markdown(0)
//! print(markdown)
//! ```
//!
//! ## License
//!
//! Licensed under either of:
//!
//! * Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
//! * MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)
//!
//! at your option.

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

// `fips` and `legacy-crypto` can both be on (Cargo unifies features across a
// dependency graph). FIPS 140-3 forbids MD5 and RC4, so `fips` wins: build.rs
// sets the `legacy_crypto` cfg only without `fips`, and every legacy path
// takes its refusal branch.

// Glibc 2.34 compatibility: LLVM may emit calls to __memcmpeq@GLIBC_2.35,
// which does not exist in glibc 2.34 (Amazon Linux 2023, some Ubuntu 22.04 builds).
// A weak stub redirecting to plain memcmp satisfies the reference on older glibc;
// glibc 2.35's own definition wins when available. global_asm! works with both
// GNU ld and lld, unlike --defsym which lld rejects for PLT-resolved symbols.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
core::arch::global_asm!(
    ".weak __memcmpeq",
    ".type __memcmpeq, @function",
    "__memcmpeq:",
    "jmp memcmp@PLT",
);

// Error handling
pub mod error;

// General-purpose caching utilities
pub(crate) mod cache;

// Allocation limits for buffers a file sizes
pub(crate) mod limits;

// The action graph: every owner of an action and its /Next chains
pub(crate) mod actions;

// Text strings (§7.9.2.2): the one decoder
pub(crate) mod text_string;

// Core PDF parsing
pub mod document;
// A document's bytes: in memory, or a file read by offset
pub(crate) mod byte_source;
pub mod lexer;
pub mod object;
pub mod objstm;
pub mod page_read_options;
pub mod parser;
/// Parser configuration options
pub mod parser_config;
pub mod xref;
pub mod xref_reconstruction;

// Stream decoders
pub mod decoders;

// PDF function evaluators (Type 4 PostScript calculator)
pub mod functions;

// Colour management (ICC profile handling)
pub mod color;

// Pluggable cryptographic backend (FIPS / sovereign-jurisdiction
// providers). An earlier report.
pub mod crypto;

// Encryption support
pub mod encryption;

// Layout analysis
/// Helpers every layer may use, using none of them.
pub(crate) mod foundation;
pub mod geometry;
pub mod layout;
/// The text model every layer passes around (runs, glyphs, styling, marked-content
/// scope, artifact kind, Unicode-mapping provenance), below every reading layer.
pub mod model;

// Text extraction
/// Files associated with the document or a page (/AF).
pub mod associated_files;
pub mod content;
/// PDF date strings (§7.9.4).
pub mod date;
pub mod extractors;
pub mod fonts;
/// Multimedia read side: sound parameters, movies and rendition trees (§13.2–§13.4)
pub mod multimedia;
/// The name dictionary's trees.
pub mod names;
pub mod optional_content;
/// Page-piece dictionaries (§14.5).
pub mod piece_info;
/// Prepress data for preseparated pages (ISO 32000-1 §14.11).
pub mod prepress;
/// A page's presentation parameters: transition and display duration.
pub mod presentation;
/// RichMedia annotations and the files they embed.
pub mod rich_media;
/// Alternate presentations: the slide shows a document carries.
pub mod slide_show;
pub mod text;
/// 3D annotations: their artwork and views.
pub mod three_d;
/// The catalog's viewer settings: page mode and layout, viewer preferences,
/// requirements.
pub mod viewer;
/// Web Capture: where a captured document's pages came from.
pub mod web_capture;

// Document structure
/// The JSON form of destinations and actions the language bindings return.
pub mod action_json;
/// Core annotation types and enums per PDF spec
pub mod annotation_types;
pub mod annotations;
/// Content elements for PDF generation
pub mod elements;
/// File specification strings and dictionaries (ISO 32000-1 §7.11).
pub mod file_spec;
/// Cross-platform-safe filename slug helpers (shared, pure).
pub mod filename;
/// Font descriptors: metrics, subset and style entries (§9.8).
pub mod font_descriptor;
/// Measurement properties: viewports and measure dictionaries (§12.9).
pub mod measure;
pub mod outline;
pub mod read_json;
/// True/destructive redaction + document sanitization.
pub mod redaction;
/// Signature field locks and seed values (§12.7.4.5).
pub mod signature_fields;
#[doc(hidden)]
pub mod work;

// Changes a certified or field-locked document permits (§12.8.2)
pub mod certification;
/// Split a PDF into multiple PDFs at outline (bookmark) boundaries.
pub mod split_bookmarks;
/// PDF logical structure (Tagged PDFs)
pub mod structure;

/// Structured per-page extraction (`extract_structured`, an earlier report)
pub mod structured;

// Format converters
pub mod converters;

// Pipeline architecture for text extraction
pub mod pipeline;

// PDF writing/creation (v0.3.0)
pub mod writer;

// HTML + CSS → PDF pipeline (v0.3.35, an earlier report). Hand-rolled tokenizer,
// parser, selector matcher, cascade, layout glue, paginator, and paint
// emitter. MIT/Apache-only deps (no MPL); see deny.toml + the v0.3.35
// pre-flight audit doc for the rationale.
pub mod html_css;

// FDF/XFDF form data export (v0.3.3)
pub mod fdf;

// XFA forms support (v0.3.2)
pub mod xfa;

// PDF editing (v0.3.0)
pub mod editor;

// Text search (v0.3.0)
pub mod search;

// Page rendering to images (optional, v0.3.0)
#[cfg(feature = "rendering")]
#[cfg_attr(docsrs, doc(cfg(feature = "rendering")))]
pub mod rendering;

// Debug visualization for PDF analysis (optional, v0.3.0)
#[cfg(feature = "rendering")]
#[cfg_attr(docsrs, doc(cfg(feature = "rendering")))]
pub mod debug;

/// The README's Rust examples, compiled as doctests so that the first code a
/// new user copies keeps compiling against the API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

// Digital signatures (optional, v0.3.0)
pub(crate) mod pdf_date;

#[cfg(feature = "signatures")]
#[cfg_attr(docsrs, doc(cfg(feature = "signatures")))]
pub mod signatures;

// Parallel page extraction (optional, v0.3.10)
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
pub mod parallel;

// Batch processing API (v0.3.10)
#[cfg(not(target_arch = "wasm32"))]
pub mod batch;

// PDF/A compliance validation (v0.3.0)
pub mod compliance;

// High-level API (v0.3.0)
pub mod api;

// Re-export specific types from pipeline for use by converters
pub use pipeline::XYCutStrategy;

// Configuration
pub mod config;

// Hybrid classical + ML orchestration. Its public types are deprecated
// (removed in 0.4.0); the module's own uses of them are allowed.
#[allow(deprecated)]
pub mod hybrid;

// OCR - PaddleOCR via a pluggable inference backend (optional).
// Native ONNX Runtime when `ocr` is on; otherwise the pure-Rust
// `tract` backend (`ocr-tract`, which `ml` implies and the
// browser/Deno/edge `wasm-ocr` build uses — an earlier report). Exposing OCR
// wherever the tract backend is available costs only the small OCR
// module itself and keeps it host-testable without a native dylib.
#[cfg(any(feature = "ocr", feature = "ocr-tract"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "ocr", feature = "ocr-tract"))))]
pub mod ocr;

// C FFI for Go, Node.js, C# bindings (not available on wasm32)
#[cfg(not(target_arch = "wasm32"))]
pub mod ffi;

// Python bindings (optional)
#[cfg(feature = "python")]
mod python;

// WASM bindings (optional)
#[cfg(any(target_arch = "wasm32", test))]
#[cfg(feature = "wasm")]
pub mod wasm;

// Re-exports
pub use annotation_types::{
    AnnotationBorderStyle, AnnotationColor, AnnotationFlags, AnnotationSubtype, BorderEffectStyle,
    BorderStyleType, CaretSymbol, FileAttachmentIcon, FreeTextIntent, HighlightMode,
    LineEndingStyle, QuadPoint, ReplyType, StampType, TextAlignment, TextAnnotationIcon,
    TextMarkupType, WidgetFieldType,
};
pub use annotations::{
    ActionTarget, Annotation, BorderEffect, EmbeddedTarget, LinkAction, LinkDestination,
    OpenAction, SubtypeEntries,
};
pub use config::{DocumentType, ExtractionProfile};
pub use document::{
    ExternalStreamResolver, ExtractedImageRef, ImageFormat, PdfDocument, ReadingOrder,
};
pub use error::{Error, Result};
pub use extractors::images::{EncodedImageBytes, PdfFilter, PdfImageHandle};
pub use layout::PageText;
pub use outline::{Destination, DestinationView, OutlineItem};
pub use redaction::{
    redact_content_stream, Classification, FontInfoMetrics, OcgPolicy, RedactionOptions,
    RedactionRegion, RedactionReport, RegionSet,
};
pub use structured::{ColumnMode, RegionRole, StructuredPage, StructuredRegion};

// Global font cache for batch processing
pub use fonts::global_cache::{
    clear_global_font_cache, global_font_cache_stats, set_global_font_cache_capacity,
};

// Global CMap cache management
pub use fonts::cmap::{clear_cmap_cache, cmap_cache_size};

#[cfg(feature = "parallel")]
pub use parallel::{extract_all_markdown_parallel, extract_all_text_parallel, ParallelExtractor};

// Internal utilities
/// CPU time of the calling thread, for unit tests that bound the cost of
/// work: a bound on wall-clock time fails on a loaded machine, where the test
/// waits for a core, and the CPU time of the thread doing the work is what the
/// work cost.
#[cfg(test)]
pub(crate) mod test_clock {
    use std::time::Duration;

    /// CPU time the calling thread has used so far.
    #[cfg(unix)]
    pub(crate) fn thread_cpu() -> Duration {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is a valid, writable `timespec` for the call's duration.
        let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
        assert_eq!(rc, 0, "the thread CPU clock is unavailable");
        Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
    }

    /// Without a per-thread CPU clock, the time since the first call.
    #[cfg(not(unix))]
    pub(crate) fn thread_cpu() -> Duration {
        use std::sync::OnceLock;
        use std::time::Instant;
        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed()
    }
}

pub(crate) mod utils;

// Version info
/// Library version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Library name
pub const NAME: &str = env!("CARGO_PKG_NAME");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version() {
        // VERSION is populated from CARGO_PKG_VERSION at compile time
        assert!(VERSION.starts_with("0."));
    }

    #[test]
    fn test_name() {
        assert_eq!(NAME, "pdf_oxide");
    }
}
