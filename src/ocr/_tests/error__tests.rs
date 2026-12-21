use super::*;

#[test]
fn test_error_display() {
    let err = OcrError::ModelLoadError("model.onnx not found".to_string());
    assert!(err.to_string().contains("model.onnx"));
}

#[test]
fn test_error_conversion() {
    let ocr_err = OcrError::NoTextDetected;
    let pdf_err: crate::Error = ocr_err.into();
    assert!(pdf_err.to_string().contains("No text detected"));
}
