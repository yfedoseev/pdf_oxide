//! A page handle whose commit fails stays owned by the caller.
//!
//! `pdf_page_builder_done` documents that "after a successful call the handle
//! is invalid; do not call `_free`". It took ownership of the handle on entry
//! and, on each of its error returns, dropped it — freeing the page while
//! reporting failure. The C++, JavaScript, Julia and Elixir bindings read the
//! documented contract the natural way and free the handle when `done` fails,
//! which was then a double free.
//!
//! The contract is now what the comment implies: `done` consumes the handle
//! only when it succeeds. On failure the handle stays valid for `_free`, and
//! the parent builder's page slot is released so another page can be opened.

#![allow(unused_unsafe)]

use pdf_oxide::ffi::*;

#[test]
fn test_a_failed_commit_leaves_the_handle_for_free() {
    let mut ec: i32 = -1;
    let builder = unsafe { pdf_document_builder_create(&mut ec) };
    assert_eq!(ec, 0);
    let page = unsafe { pdf_document_builder_a4_page(builder, &mut ec) };
    assert_eq!(ec, 0);
    assert!(!page.is_null());

    // Finishing a streaming table that was never opened is buffered, then
    // rejected when the page is committed.
    assert_eq!(unsafe { pdf_page_builder_streaming_table_finish(page, &mut ec) }, 0);
    assert_eq!(unsafe { pdf_page_builder_done(page, &mut ec) }, -1);
    assert_ne!(ec, 0, "the failure is reported");

    // The handle is still the caller's: freeing it is the documented recovery.
    unsafe { pdf_page_builder_free(page) };

    // And the builder is usable again.
    let next = unsafe { pdf_document_builder_a4_page(builder, &mut ec) };
    assert_eq!(ec, 0, "the failed page released the builder's page slot");
    assert!(!next.is_null());
    assert_eq!(unsafe { pdf_page_builder_done(next, &mut ec) }, 0);
    unsafe { pdf_document_builder_free(builder) };
}

#[test]
fn test_a_commit_failed_by_a_row_pushed_without_a_table_leaves_the_handle_for_free() {
    let mut ec: i32 = -1;
    let builder = unsafe { pdf_document_builder_create(&mut ec) };
    assert_eq!(ec, 0);
    let page = unsafe { pdf_document_builder_a4_page(builder, &mut ec) };
    assert_eq!(ec, 0);
    assert!(!page.is_null());

    // A row pushed with no streaming table open fails at once or when the page
    // is committed; either way the handle stays the caller's to free.
    let cell = std::ffi::CString::new("cell").unwrap();
    let cells = [cell.as_ptr()];
    let pushed =
        unsafe { pdf_page_builder_streaming_table_push_row(page, 1, cells.as_ptr(), &mut ec) };
    let done = unsafe { pdf_page_builder_done(page, &mut ec) };
    assert!(pushed != 0 || done != 0, "a row with no table is refused somewhere");
    if done == 0 {
        // Committed: the handle is gone, nothing to free.
    } else {
        assert_ne!(ec, 0, "the failure is reported");
        unsafe { pdf_page_builder_free(page) };
    }

    let next = unsafe { pdf_document_builder_a4_page(builder, &mut ec) };
    assert_eq!(ec, 0, "the builder's page slot is free again");
    assert!(!next.is_null());
    assert_eq!(unsafe { pdf_page_builder_done(next, &mut ec) }, 0);
    unsafe { pdf_document_builder_free(builder) };
}
