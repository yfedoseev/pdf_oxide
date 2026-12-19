//! The document and page reads the bindings reach answer as JSON through
//! one entry point, in the shape of their Rust types, and the C ABI hands
//! the same JSON out. A read asked for the wrong way (an unknown name, a page
//! where the read takes none) is refused rather than answered.
//!
//! The fixture is `tests/fixtures/read_surface.pdf`, built in code by
//! `read_fixture()` in `tests/test_binding_fixtures_match_their_generators.rs`.

use pdf_oxide::ffi::*;
use pdf_oxide::read_json::{read_json, READ_NAMES};
use pdf_oxide::PdfDocument;
use serde_json::{json, Value};
use std::ffi::{CStr, CString};

fn doc() -> PdfDocument {
    PdfDocument::from_bytes(std::fs::read("tests/fixtures/read_surface.pdf").unwrap()).unwrap()
}

fn read(doc: &PdfDocument, name: &str, page: Option<usize>) -> Value {
    read_json(doc, name, page, None).unwrap_or_else(|e| panic!("{name}: {e}"))
}

#[test]
fn test_document_reads_answer_with_the_catalog_entries() {
    let d = doc();
    assert_eq!(read(&d, "effective_metadata", None)["title"], "Read surface");
    let id = "ABEiM0RVZneImaq7zN3u/w==";
    assert_eq!(read(&d, "file_identifier", None), json!([id, id]));
    let actions = read(&d, "document_actions", None);
    assert_eq!(actions[0]["event"], "WC");
    assert_eq!(actions[0]["action"]["type"], "JavaScript");
    let ext = read(&d, "extensions", None);
    assert_eq!(ext[0]["prefix"], "ADBE");
    assert_eq!(ext[0]["extension_level"], 3);
    assert_eq!(
        read(&d, "document_javascript", None),
        json!([{ "name": "Init", "script": "var ready = true;" }])
    );
    let dests = read_json(&d, "name_tree", None, Some("Dests")).unwrap();
    assert_eq!(dests[0]["name"], "Intro");
    assert_eq!(dests[0]["value"][1], json!({ "name": "Fit" }));
    let pieces = read(&d, "piece_info", None);
    assert_eq!(pieces[0]["application"], "SyntheticApp");
    assert_eq!(pieces[0]["last_modified"]["year"], 2026);
    assert_eq!(pieces[0]["private"], json!({ "string": "synthetic data" }));
    for empty in [
        "signature_field_constraints",
        "collection_items",
        "alternate_presentations",
        "related_files",
        "associated_files",
    ] {
        assert_eq!(read(&d, empty, None), json!([]), "{empty}");
    }
    for none in ["optional_content", "web_capture"] {
        assert_eq!(read(&d, none, None), Value::Null, "{none}");
    }
    assert_eq!(
        read_json(&d, "structure_element", None, Some("no-such-id")).unwrap(),
        Value::Null
    );
}

#[test]
fn test_page_reads_answer_with_the_page_entries() {
    let d = doc();
    assert_eq!(read(&d, "user_unit", Some(0)), json!(2.0));
    assert_eq!(read(&d, "tab_order", Some(0)), json!("Structure"));
    assert_eq!(read(&d, "display_duration", Some(0)), json!(5.0));
    let trans = read(&d, "transition", Some(0));
    assert_eq!(trans["style"], "Dissolve");
    assert_eq!(trans["duration"], 2.0);
    let modified = read(&d, "last_modified", Some(0));
    assert_eq!((modified["month"].clone(), modified["day"].clone()), (json!(1), json!(2)));
    let actions = read(&d, "page_actions", Some(0));
    assert_eq!(actions[0]["event"], "O");
    assert_eq!(actions[0]["action"]["uri"], "https://example.invalid/");
    let fonts = read(&d, "font_descriptors", Some(0));
    let declared = fonts
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["base_font"] == "SyntheticFace")
        .expect("the descriptor of the declared font");
    assert_eq!(declared["descriptor"]["ascent"], 800.0);
    for empty in [
        "three_d",
        "rich_media",
        "viewports",
        "associated_files",
        "piece_info",
    ] {
        assert_eq!(read(&d, empty, Some(0)), json!([]), "{empty}");
    }
    for none in [
        "separation_info",
        "box_color_info",
        "thumbnail",
        "xmp_metadata",
    ] {
        assert_eq!(read(&d, none, Some(0)), Value::Null, "{none}");
    }
}

#[test]
fn test_a_read_asked_the_wrong_way_is_refused() {
    let d = doc();
    assert!(read_json(&d, "no_such_read", None, None).is_err());
    assert!(read_json(&d, "file_identifier", Some(0), None).is_err());
    assert!(read_json(&d, "transition", None, None).is_err());
    assert!(read_json(&d, "transition", Some(5), None).is_err());
    assert!(read_json(&d, "name_tree", None, None).is_err());
    assert!(read_json(&d, "name_tree", None, Some("NoSuchTree")).is_err());
    assert!(read_json(&d, "user_unit", Some(0), Some("arg")).is_err());
    // Every name the module lists is answered.
    for name in READ_NAMES {
        let page = [
            "xmp_metadata",
            "thumbnail",
            "transition",
            "user_unit",
            "tab_order",
            "display_duration",
            "last_modified",
            "font_descriptors",
            "viewports",
            "separation_info",
            "box_color_info",
            "page_actions",
            "three_d",
            "rich_media",
        ]
        .contains(&name)
        .then_some(0);
        let arg = match name {
            "name_tree" => Some("Dests"),
            "structure_element" => Some("x"),
            _ => None,
        };
        assert!(read_json(&d, name, page, arg).is_ok(), "{name}");
    }
}

fn c_read(doc: *mut PdfDocument, name: &str, page: i32, arg: Option<&str>) -> Result<Value, i32> {
    let name = CString::new(name).unwrap();
    let arg = arg.map(|a| CString::new(a).unwrap());
    let mut err = -1;
    let p = pdf_document_read_json(
        doc,
        name.as_ptr(),
        page,
        arg.as_ref().map_or(std::ptr::null(), |a| a.as_ptr()),
        &mut err,
    );
    if p.is_null() {
        return Err(err);
    }
    assert_eq!(err, 0);
    let text = unsafe { CStr::from_ptr(p) }.to_str().unwrap().to_string();
    free_string(p);
    Ok(serde_json::from_str(&text).unwrap())
}

#[test]
fn test_the_c_abi_hands_out_the_same_json() {
    let bytes = std::fs::read("tests/fixtures/read_surface.pdf").unwrap();
    let mut err = -1;
    let handle = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!handle.is_null(), "open: {err}");
    let d = doc();
    for (name, page, arg) in [
        ("effective_metadata", -1, None),
        ("transition", 0, None),
        ("name_tree", -1, Some("Dests")),
        ("piece_info", 0, None),
        ("piece_info", -1, None),
    ] {
        let page_opt = usize::try_from(page).ok();
        assert_eq!(
            c_read(handle, name, page, arg).unwrap(),
            read_json(&d, name, page_opt, arg).unwrap(),
            "{name}"
        );
    }
    assert_eq!(c_read(handle, "no_such_read", -1, None), Err(1));
    assert_eq!(c_read(handle, "file_identifier", 0, None), Err(1));
    assert_eq!(c_read(handle, "transition", -1, None), Err(1));
    assert_eq!(c_read(handle, "transition", -2, None), Err(1));
    assert!(c_read(handle, "transition", 7, None).is_err());
    let mut err = 0;
    assert!(
        pdf_document_read_json(handle, std::ptr::null(), -1, std::ptr::null(), &mut err).is_null()
    );
    assert_eq!(err, 1);
    pdf_document_free(handle);
}
