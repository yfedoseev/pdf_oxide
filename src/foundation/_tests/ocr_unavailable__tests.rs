use super::*;

#[test]
fn test_ocr_unavailable_kind_str_stable() {
    assert_eq!(OcrUnavailableReason::DylibMissing.kind_str(), "dylib_missing");
    assert_eq!(OcrUnavailableReason::EngineNotProvided.kind_str(), "engine_not_provided");
    assert_eq!(
        OcrUnavailableReason::ModelLoadFailed { detail: "x".into() }.kind_str(),
        "model_load_failed"
    );
}

#[test]
fn test_ocr_unavailable_detail_passthrough() {
    let r = OcrUnavailableReason::ModelLoadFailed {
        detail: "missing.onnx".into(),
    };
    assert_eq!(r.detail(), "missing.onnx");
    assert_eq!(OcrUnavailableReason::DylibMissing.detail(), "");
}
