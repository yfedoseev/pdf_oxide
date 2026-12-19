//! The OCR models load, and the configuration that points at them is kept.
//!
//! The models are found where the engine looks for them
//! (`PDF_OXIDE_MODEL_DIR`, else the model cache) and are provisioned by
//! `scripts/setup_ocr_models.sh`. Tests that load them run under the
//! `ocr-model-tests` feature and fail if a model is missing; without the
//! feature they are reported as ignored — never a pass that checked nothing.
//! The configuration tests need no model and always run.

#![cfg(feature = "ocr")]

use pdf_oxide::extractors::auto::AutoExtractor;
use pdf_oxide::ocr::{OcrConfig, TextDetector, TextRecognizer};
use std::path::PathBuf;

/// A provisioned model file, which must be there.
fn model(name: &str) -> PathBuf {
    let path = AutoExtractor::model_cache_dir().join(name);
    assert!(
        path.is_file(),
        "OCR model {} missing — run scripts/setup_ocr_models.sh or set PDF_OXIDE_MODEL_DIR",
        path.display()
    );
    path
}

#[test]
#[cfg_attr(not(feature = "ocr-model-tests"), ignore)]
fn test_the_detection_model_loads() {
    TextDetector::new(model("det.onnx"), OcrConfig::default()).expect("load det.onnx");
}

#[test]
#[cfg_attr(not(feature = "ocr-model-tests"), ignore)]
fn test_the_recognition_model_loads_with_its_dictionary() {
    TextRecognizer::new(model("rec.onnx"), model("en_dict.txt"), OcrConfig::default())
        .expect("load rec.onnx with en_dict.txt");
}

#[test]
#[cfg_attr(not(feature = "ocr-model-tests"), ignore)]
fn test_the_dictionary_lists_characters() {
    let dict = std::fs::read_to_string(model("en_dict.txt")).expect("read en_dict.txt");
    let entries = dict.lines().filter(|l| !l.is_empty()).count();
    assert!(entries > 50, "a recognition dictionary lists its characters, got {entries}");
}

#[test]
fn test_ocr_config_keeps_model_paths() {
    let (det, rec, dict) = (
        PathBuf::from("models/det.onnx"),
        PathBuf::from("models/rec.onnx"),
        PathBuf::from("models/en_dict.txt"),
    );
    let config = OcrConfig::builder()
        .det_model_path(det.clone())
        .rec_model_path(rec.clone())
        .dict_path(dict.clone())
        .det_threshold(0.35)
        .num_threads(4)
        .build();
    assert_eq!(config.det_model_path, Some(det));
    assert_eq!(config.rec_model_path, Some(rec));
    assert_eq!(config.dict_path, Some(dict));
    assert!((config.det_threshold - 0.35).abs() < f32::EPSILON);
}

#[test]
fn test_ocr_config_for_cpu_inference_is_kept() {
    let config = OcrConfig::builder()
        .det_threshold(0.35)
        .box_threshold(0.55)
        .rec_threshold(0.50)
        .num_threads(4)
        .det_max_side(960)
        .rec_target_height(48)
        .max_candidates(1000)
        .build();
    assert_eq!(config.num_threads, 4);
    assert_eq!(config.det_max_side, 960);
    assert_eq!(config.rec_target_height, 48);
    assert_eq!(config.max_candidates, 1000);
}
