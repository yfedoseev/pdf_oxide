//! OCR-availability reason — surfaced by the OCR API surface when the
//! engine fails to initialise (missing dylib, model load error, etc.).
//!
//! The type lives in the foundation layer, below the crate's error type that
//! carries it; this is its public path here as before.

pub use crate::foundation::ocr_unavailable::OcrUnavailableReason;
