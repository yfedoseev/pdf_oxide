//! Creating an OCR engine through the C ABI reports a caller's mistake as the
//! caller's: no path is an invalid argument and a model file that cannot be
//! read is an I/O error, each with a message naming the path. An internal
//! error is left for a failure inside the engine, so a binding raises the
//! exception its users catch for a wrong path rather than one that reads as a
//! library fault.
#![cfg(feature = "ocr")]

use pdf_oxide::ffi::*;
use std::ffi::{CStr, CString};

const ERR_INVALID_ARG: i32 = 1;
const ERR_IO: i32 = 2;

/// The code and message `pdf_ocr_engine_create` reports for these paths.
fn create(det: &str, rec: &str, dict: &str) -> (i32, String) {
    let (det, rec, dict) = (
        CString::new(det).unwrap(),
        CString::new(rec).unwrap(),
        CString::new(dict).unwrap(),
    );
    let mut err = -1;
    let engine = pdf_ocr_engine_create(det.as_ptr(), rec.as_ptr(), dict.as_ptr(), &mut err);
    assert!(engine.is_null(), "no engine is made from paths that name no model");
    let message = pdf_oxide_last_error_message();
    let text = if message.is_null() {
        String::new()
    } else {
        let text = unsafe { CStr::from_ptr(message) }
            .to_string_lossy()
            .into_owned();
        free_string(message);
        text
    };
    (err, text)
}

#[test]
fn test_an_empty_model_path_is_an_invalid_argument() {
    let (code, message) = create("", "", "");
    assert_eq!(code, ERR_INVALID_ARG, "{message}");
    assert!(message.contains("path"), "the message says which argument: {message:?}");
}

#[test]
fn test_a_model_file_that_does_not_exist_is_an_io_error_naming_it() {
    // A directory made for this run and left empty, so the model is missing.
    let dir = std::env::temp_dir().join(format!("pdf_oxide_ocr_missing_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let missing = dir.join("no-such-model.onnx");
    let missing = missing.to_str().unwrap();
    let (code, message) = create(missing, missing, missing);
    assert_eq!(code, ERR_IO, "{message}");
    assert!(
        message.contains("no-such-model.onnx"),
        "the message names the file: {message:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_a_directory_given_as_the_dictionary_is_an_io_error() {
    let dir = std::env::temp_dir();
    let dir = dir.to_str().unwrap();
    let (code, message) = create(dir, dir, dir);
    assert_eq!(code, ERR_IO, "{message}");
}
