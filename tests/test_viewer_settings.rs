//! The catalog's viewer settings are readable.
//!
//! §7.7.2 Table 28 and §12.2 Table 150: /PageMode, /PageLayout and
//! /ViewerPreferences say how the document is shown; /URI /Base (§12.6.4.7)
//! resolves relative links; /Requirements (§12.10) names features a viewer
//! must support. They were reachable only through the raw catalog.

use pdf_oxide::viewer::{PageLayout, PageMode};
use pdf_oxide::PdfDocument;

fn pdf(catalog_extra: &str) -> Vec<u8> {
    let objects = [
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>".to_string(),
        "<< /HideToolbar true /FitWindow true /Direction /R2L /Duplex /DuplexFlipLongEdge \
         /PrintPageRange [1 2 5 5] /NumCopies 3 /NonFullScreenPageMode /UseOutlines >>"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_viewer_settings_are_read() {
    let doc = PdfDocument::from_bytes(pdf(
        "/PageMode /FullScreen /PageLayout /TwoPageRight /ViewerPreferences 4 0 R \
         /URI << /Base (https://example.com/docs/) >> /NeedsRendering true \
         /Requirements [<< /Type /Requirement /S /EnableJavaScripts >>]",
    ))
    .unwrap();
    let s = doc.viewer_settings().unwrap();
    assert_eq!(s.page_mode, PageMode::FullScreen);
    assert_eq!(s.page_layout, PageLayout::TwoPageRight);
    let p = &s.preferences;
    assert!(p.hide_toolbar && p.fit_window && p.right_to_left);
    assert!(!p.hide_menubar && !p.center_window);
    assert_eq!(p.non_full_screen_page_mode, PageMode::UseOutlines);
    assert_eq!(p.duplex.as_deref(), Some("DuplexFlipLongEdge"));
    assert_eq!(p.print_page_range, [(1, 2), (5, 5)]);
    assert_eq!(p.num_copies, Some(3));
    assert_eq!(s.uri_base.as_deref(), Some("https://example.com/docs/"));
    assert!(s.needs_rendering);
    assert_eq!(s.requirements.len(), 1);
    assert_eq!(s.requirements[0].kind, "EnableJavaScripts");
}

#[test]
fn test_absent_settings_take_their_defaults() {
    let s = PdfDocument::from_bytes(pdf(""))
        .unwrap()
        .viewer_settings()
        .unwrap();
    assert_eq!(s.page_mode, PageMode::UseNone);
    assert_eq!(s.page_layout, PageLayout::SinglePage);
    assert!(!s.preferences.hide_toolbar && !s.preferences.right_to_left);
    assert!(s.requirements.is_empty() && s.uri_base.is_none() && !s.needs_rendering);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_the_c_abi_returns_the_settings_as_json() {
    use pdf_oxide::ffi::{free_string, pdf_document_get_viewer_settings};
    let doc = {
        let bytes = pdf("/PageLayout /OneColumn");
        let mut open_code = -1;
        let doc = pdf_oxide::ffi::pdf_document_open_from_bytes(
            bytes.as_ptr(),
            bytes.len(),
            &mut open_code,
        );
        assert_eq!(open_code, 0);
        doc
    };
    let mut code = -1;
    let ptr = pdf_document_get_viewer_settings(doc, &mut code);
    assert_eq!(code, 0);
    let json = unsafe { std::ffi::CStr::from_ptr(ptr) }
        .to_str()
        .unwrap()
        .to_string();
    free_string(ptr);
    pdf_oxide::ffi::pdf_document_free(doc);
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["page_layout"], "OneColumn");
}
