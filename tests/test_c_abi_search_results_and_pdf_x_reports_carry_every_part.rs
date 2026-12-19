//! The C ABI hands a binding everything a search result and a PDF/X report
//! hold, not only their summary.
//!
//! A match across two lines has a box on each line; the union box alone
//! spans the gap between them, so a binding built on it highlights or
//! redacts the text in between. The C ABI gives each run's box, whether the
//! boxes were measured from the glyphs, and the same in its JSON form. A
//! PDF/X report's warnings and the rules the validator did not check are
//! part of its verdict and reach the C ABI too.

#![allow(clippy::missing_safety_doc)]

mod common;

use pdf_oxide::ffi::*;
use std::ffi::{CStr, CString};

fn open(bytes: &[u8]) -> *mut pdf_oxide::PdfDocument {
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null(), "open: {err}");
    doc
}

/// `Two Three` across `One Two` and `Three Four`, 30 pt apart, in 20 pt
/// Helvetica: `Two` from 115.36 to 153.14, `Three` from 72 to 124.24.
#[test]
fn test_a_search_result_gives_each_line_its_own_box() {
    let bytes = common::one_page("BT /F1 20 Tf 72 700 Td (One Two) Tj 0 -30 Td (Three Four) Tj ET");
    let doc = open(&bytes);
    let term = CString::new("Two Three").unwrap();
    let mut err = -1;
    let results = pdf_document_search_page(doc, 0, term.as_ptr(), true, &mut err);
    assert!(!results.is_null());
    assert_eq!(pdf_oxide_search_result_count(results), 1);

    assert_eq!(pdf_oxide_search_result_get_span_box_count(results, 0, &mut err), 2);
    assert_eq!(err, 0);
    let mut boxes = Vec::new();
    for i in 0..2 {
        let (mut x, mut y, mut w, mut h) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        pdf_oxide_search_result_get_span_box(
            results, 0, i, &mut x, &mut y, &mut w, &mut h, &mut err,
        );
        assert_eq!(err, 0);
        boxes.push((x, y, w, h));
    }
    assert!(
        (boxes[0].0 - 115.36).abs() < 0.5 && (boxes[0].2 - 37.78).abs() < 0.5,
        "{boxes:?}"
    );
    assert!((boxes[1].0 - 72.0).abs() < 0.5 && (boxes[1].2 - 52.24).abs() < 0.5, "{boxes:?}");
    assert!(boxes[0].1 > boxes[1].1, "the first line is above the second");
    assert!(pdf_oxide_search_result_get_bbox_from_glyphs(results, 0, &mut err));
    assert_eq!(err, 0);

    // Out of range is an error, never a made-up box.
    let (mut x, mut y, mut w, mut h) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    pdf_oxide_search_result_get_span_box(results, 0, 2, &mut x, &mut y, &mut w, &mut h, &mut err);
    assert_ne!(err, 0);
    assert_eq!(pdf_oxide_search_result_get_span_box_count(results, 1, &mut err), -1);
    assert_ne!(err, 0);

    let json = pdf_oxide_search_results_to_json(results, &mut err);
    assert!(!json.is_null());
    let text = unsafe { CStr::from_ptr(json) }
        .to_str()
        .unwrap()
        .to_string();
    free_string(json);
    let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(parsed[0]["span_boxes"].as_array().map(Vec::len), Some(2), "{text}");
    assert_eq!(parsed[0]["bbox_from_glyphs"], serde_json::Value::Bool(true), "{text}");

    pdf_oxide_search_result_free(results);
    pdf_document_free(doc);
}

/// A PDF/X-4 check of a page with no output intent leaves some rules
/// unchecked and says which.
#[test]
fn test_a_pdf_x_report_gives_its_warnings_and_unchecked_rules() {
    let bytes = common::one_page("BT /F1 12 Tf 72 700 Td (Print) Tj ET");
    let doc = open(&bytes);
    let mut err = -1;
    let report = pdf_validate_pdf_x_level(doc, 2, &mut err);
    assert!(!report.is_null(), "{err}");

    let warnings = pdf_pdf_x_warning_count(report);
    assert!(warnings >= 0);
    for i in 0..warnings {
        let w = pdf_pdf_x_get_warning(report, i, &mut err);
        assert!(!w.is_null() && err == 0);
        free_string(w);
    }
    assert!(pdf_pdf_x_get_warning(report, warnings, &mut err).is_null());
    assert_ne!(err, 0);

    let unchecked = pdf_pdf_x_unchecked_rule_count(report);
    assert!(unchecked > 0, "some PDF/X rules are not checked");
    for i in 0..unchecked {
        let r = pdf_pdf_x_get_unchecked_rule(report, i, &mut err);
        assert!(!r.is_null() && err == 0);
        assert!(!unsafe { CStr::from_ptr(r) }.to_bytes().is_empty());
        free_string(r);
    }
    assert!(pdf_pdf_x_get_unchecked_rule(report, unchecked, &mut err).is_null());
    assert_ne!(err, 0);

    pdf_pdf_x_results_free(report);
    pdf_document_free(doc);
}
