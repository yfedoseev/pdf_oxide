//! An encrypted save refuses an owner password that is not UTF-8, rather than
//! using the user password in its place.
//!
//! Both C entry points read the owner password as UTF-8 and, when it was not,
//! fell back to the user password without a word: the file was written with
//! the owner password equal to the user password, so anyone who could open
//! it could also change its permissions (ISO 32000-1:2008 §7.6.3.4,
//! Algorithm 3). A null owner password still means "the same as the user
//! password", as documented.

#![allow(unused_unsafe)]

use pdf_oxide::ffi::*;
use std::ffi::{c_char, CStr, CString};

fn one_page() -> Vec<u8> {
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>",
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn editor() -> *mut pdf_oxide::editor::DocumentEditor {
    let pdf = one_page();
    let mut ec = -1;
    let h = unsafe { document_editor_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut ec) };
    assert_eq!(ec, 0, "open");
    assert!(!h.is_null());
    h
}

const NOT_UTF8: &[u8] = b"\xff\xfe\0";

fn last_error() -> String {
    let m = unsafe { pdf_oxide_last_error_message() };
    if m.is_null() {
        return String::new();
    }
    let s = unsafe { CStr::from_ptr(m) }.to_string_lossy().into_owned();
    unsafe { free_string(m) };
    s
}

#[test]
fn test_saving_to_bytes_refuses_an_owner_password_that_is_not_utf8() {
    let h = editor();
    let user = CString::new("user").unwrap();
    let (mut len, mut ec) = (0usize, -1i32);
    let out = unsafe {
        document_editor_save_encrypted_to_bytes(
            h,
            user.as_ptr(),
            NOT_UTF8.as_ptr() as *const c_char,
            &mut len,
            &mut ec,
        )
    };
    assert!(out.is_null(), "a file was written with the user password as its owner password");
    assert_ne!(ec, 0, "the refusal is reported");
    assert!(!last_error().is_empty(), "the refusal says why");
    unsafe { document_editor_free(h) };
}

#[test]
fn test_saving_to_a_path_refuses_an_owner_password_that_is_not_utf8() {
    let h = editor();
    let dir = std::env::temp_dir().join(format!("owner-password-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("out.pdf");
    let _ = std::fs::remove_file(&path);
    let c_path = CString::new(path.to_str().unwrap()).unwrap();
    let user = CString::new("user").unwrap();
    let mut ec = -1i32;
    let rc = unsafe {
        document_editor_save_encrypted(
            h,
            c_path.as_ptr(),
            user.as_ptr(),
            NOT_UTF8.as_ptr() as *const c_char,
            &mut ec,
        )
    };
    assert_ne!(rc, 0, "the save succeeded with the user password as its owner password");
    assert_ne!(ec, 0, "the refusal is reported");
    assert!(!path.exists(), "no file is written");
    unsafe { document_editor_free(h) };
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_a_null_owner_password_still_means_the_user_password() {
    let h = editor();
    let user = CString::new("user").unwrap();
    let (mut len, mut ec) = (0usize, -1i32);
    let out = unsafe {
        document_editor_save_encrypted_to_bytes(
            h,
            user.as_ptr(),
            std::ptr::null(),
            &mut len,
            &mut ec,
        )
    };
    assert!(!out.is_null() && ec == 0, "a null owner password is the documented default");
    unsafe { free_bytes(out) };
    unsafe { document_editor_free(h) };
}
