//! The C ABI reaches a linearized save (ISO 32000-1 Annex F) through
//! `document_editor_save_to_bytes_with_options` and
//! `document_editor_save_to_bytes_with_object_streams`. Surface only: what
//! the layout holds is tested on the Rust API.

use pdf_oxide::ffi::*;

fn source() -> Vec<u8> {
    pdf_oxide::api::Pdf::from_text("Saved through the C ABI")
        .expect("pdf")
        .into_bytes()
}

/// Save `source()` through `save`, returning the bytes or the error code.
fn save_with(
    save: impl Fn(*mut pdf_oxide::editor::DocumentEditor, *mut usize, *mut i32) -> *mut u8,
) -> Result<Vec<u8>, i32> {
    let bytes = source();
    let mut err = -1;
    let editor = document_editor_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!editor.is_null(), "open: {err}");
    let mut len = 0usize;
    let out = save(editor, &mut len, &mut err);
    let result = if out.is_null() {
        Err(err)
    } else {
        let saved = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
        free_bytes(out);
        Ok(saved)
    };
    document_editor_free(editor);
    result
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn test_the_c_abi_saves_a_linearized_file() {
    for saved in [
        save_with(|ed, len, err| {
            document_editor_save_to_bytes_with_options(ed, true, true, true, len, err)
        }),
        save_with(|ed, len, err| {
            document_editor_save_to_bytes_with_object_streams(ed, true, true, true, false, len, err)
        }),
    ] {
        let saved = saved.expect("save");
        assert!(contains(&saved[..saved.len().min(1024)], b"/Linearized 1"));
    }
}

#[test]
fn test_the_c_abi_refuses_a_linearized_file_with_object_streams() {
    let result = save_with(|ed, len, err| {
        document_editor_save_to_bytes_with_object_streams(ed, true, true, true, true, len, err)
    });
    assert!(matches!(result, Err(code) if code != 0), "{:?}", result.map(|b| b.len()));
}
