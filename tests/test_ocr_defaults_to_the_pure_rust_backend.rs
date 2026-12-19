//! The `ocr` feature runs on the pure-Rust inference backend; the native
//! ONNX Runtime backend is an explicit opt-in.
//!
//! The native backend loads the ONNX Runtime C++ library and parses model
//! files with it: the largest native attack surface the crate could carry,
//! reading model bytes that may come from a download. The pure-Rust backend
//! already serves `ml` and `wasm-ocr`. `ocr` now uses it too, and the native
//! one is selected by `ocr-ort` alone.

/// The dependency list of `feature` in the manifest's `[features]`.
fn feature(manifest: &str, feature: &str) -> String {
    let start = manifest
        .lines()
        .position(|l| l.trim_start().starts_with(&format!("{feature} = [")))
        .unwrap_or_else(|| panic!("feature {feature} is declared"));
    manifest
        .lines()
        .skip(start)
        .scan(false, |done, line| {
            if *done {
                return None;
            }
            *done = line.contains(']');
            Some(line)
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn test_ocr_carries_no_native_runtime() {
    let m = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).unwrap();
    let ocr = feature(&m, "ocr");
    assert!(!ocr.contains("dep:ort"), "{ocr}");
    assert!(ocr.contains("ocr-tract"), "{ocr}");
    let native = feature(&m, "ocr-ort");
    assert!(native.contains("dep:ort"), "{native}");
}
