//! A missing ONNX Runtime library is an error, not a panic.
//!
//! The native `ocr-ort` backend loads `libonnxruntime` lazily. Left to `ort`, the first
//! session build loads it through an `expect`, which panics when the library
//! is absent; the panic was then caught by `catch_unwind`. A build with
//! `panic = "abort"` — the consumer's profile decides, not ours — cannot
//! catch it, so a missing runtime aborted the host process. The library is
//! now loaded through the fallible entry point first, so no panic happens
//! under any panic strategy.
//!
//! A build with the native backend now falls back to the pure-Rust one when
//! the library is missing; the bytes here are not a model, so either way the
//! result is an error.
//!
//! This file is its own test binary: it sets `ORT_DYLIB_PATH` and a panic
//! hook, both process-wide.
#![cfg(feature = "ocr-ort")]

use pdf_oxide::ocr::{OcrConfig, OcrError, TextDetector};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[test]
fn test_missing_onnx_runtime_is_an_error_not_a_panic() {
    std::env::set_var("ORT_DYLIB_PATH", "/nonexistent/libonnxruntime.so");

    let panicked = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&panicked);
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |_| seen.store(true, Ordering::SeqCst)));

    let result = TextDetector::from_bytes(b"not a model", OcrConfig::default());

    std::panic::set_hook(previous);
    assert!(!panicked.load(Ordering::SeqCst), "loading the runtime panicked");
    // The missing runtime falls back to the pure-Rust backend, which then
    // refuses the bytes as a model: an error either way, never a panic.
    assert!(
        matches!(result, Err(OcrError::ModelLoadError(_))),
        "a missing runtime and an invalid model must be an error"
    );
}
