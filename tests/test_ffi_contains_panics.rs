//! A panic inside an exported C function is reported, not an abort.
//!
//! An unwind that reaches an `extern "C"` frame aborts the process, so any
//! latent panic in the library took the C, C++, Go, C# or Node.js host down
//! with it instead of returning an error code. Each export now contains a
//! panic: it sets `error_code` and returns its failure value. A null handle
//! where a handle is required reports `ERR_INVALID_ARG`.

use pdf_oxide::ffi::*;
use std::ffi::CString;

const ERR_INVALID_ARG: i32 = 1;

#[test]
fn test_a_null_handle_is_reported_not_an_abort() {
    let header = CString::new("Name").unwrap();
    let headers = [header.as_ptr()];
    let widths = [100.0f32];
    let aligns = [0i32];
    let mut err = -1;
    let status = pdf_page_builder_streaming_table_begin(
        std::ptr::null_mut(),
        1,
        headers.as_ptr(),
        widths.as_ptr(),
        aligns.as_ptr(),
        0,
        &mut err,
    );
    assert_eq!(status, -1);
    assert_eq!(err, ERR_INVALID_ARG);
}
