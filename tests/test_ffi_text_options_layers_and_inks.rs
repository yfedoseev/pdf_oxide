//! The C ABI takes the text-extraction options the Python binding's
//! `extract_text` takes (a region, layers and inks to leave out, table
//! detection and artifacts) and lists a document's optional-content layers
//! and a page's inks, so a binding over it can offer the same surface.

use pdf_oxide::ffi::*;
use std::ffi::{CStr, CString};

/// One page: a run inside the optional-content group `Draft` (§8.11.3.2), a
/// run painted in the Separation ink `Varnish` (§8.6.6.4) and a plain run
/// far down the page.
fn fixture() -> Vec<u8> {
    let content = b"/OC /Oc1 BDC BT /F1 12 Tf 72 700 Td (Hidden) Tj ET EMC \
                    /Cs1 cs 1 scn BT /F1 12 Tf 72 650 Td (Inked) Tj ET \
                    0 g BT /F1 12 Tf 72 100 Td (Footnote) Tj ET";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R] /D << /Order [6 0 R] >> >> >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> /Properties << /Oc1 6 0 R >> \
          /ColorSpace << /Cs1 [/Separation /Varnish /DeviceGray 7 0 R] >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Type /OCG /Name (Draft) >>".to_vec(),
        b"<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>".to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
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

fn open() -> *mut pdf_oxide::PdfDocument {
    let bytes = fixture();
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null(), "open: {err}");
    doc
}

fn take(ptr: *mut std::ffi::c_char) -> String {
    assert!(!ptr.is_null());
    let text = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    free_string(ptr);
    text
}

fn text_with(doc: *mut pdf_oxide::PdfDocument, options: Option<&str>) -> (String, i32) {
    let json = options.map(|o| CString::new(o).unwrap());
    let mut err = -1;
    let ptr = pdf_document_extract_text_with_options(
        doc,
        0,
        json.as_ref().map_or(std::ptr::null(), |j| j.as_ptr()),
        &mut err,
    );
    if ptr.is_null() {
        return (String::new(), err);
    }
    (take(ptr), err)
}

#[test]
fn test_the_c_abi_lists_the_document_layers() {
    let doc = open();
    let mut err = -1;
    let layers = take(pdf_document_get_layers_json(doc, &mut err));
    assert_eq!(err, 0);
    assert_eq!(layers, r#"["Draft"]"#);
    pdf_document_free(doc);
}

#[test]
fn test_the_c_abi_lists_the_inks_a_page_uses() {
    let doc = open();
    let mut err = -1;
    let inks = take(pdf_document_get_page_inks_json(doc, 0, &mut err));
    assert_eq!(err, 0);
    let inks: Vec<String> = serde_json::from_str(&inks).unwrap();
    assert!(inks.iter().any(|i| i == "Varnish"), "{inks:?}");
    let mut err = -1;
    assert!(pdf_document_get_page_inks_json(doc, -1, &mut err).is_null());
    assert_eq!(err, 1);
    pdf_document_free(doc);
}

#[test]
fn test_text_options_leave_out_a_layer_and_an_ink() {
    let doc = open();
    let (all, err) = text_with(doc, None);
    assert_eq!(err, 0);
    assert!(all.contains("Hidden") && all.contains("Inked") && all.contains("Footnote"));

    let (no_layer, err) = text_with(doc, Some(r#"{"exclude_layers":["Draft"]}"#));
    assert_eq!(err, 0);
    assert!(!no_layer.contains("Hidden") && no_layer.contains("Inked"), "{no_layer:?}");

    let (no_ink, err) = text_with(doc, Some(r#"{"exclude_inks":["Varnish"]}"#));
    assert_eq!(err, 0);
    assert!(!no_ink.contains("Inked") && no_ink.contains("Hidden"), "{no_ink:?}");
    pdf_document_free(doc);
}

#[test]
fn test_text_options_restrict_to_a_region() {
    let doc = open();
    let (bottom, err) = text_with(doc, Some(r#"{"region":[0,0,612,200]}"#));
    assert_eq!(err, 0);
    assert!(bottom.contains("Footnote") && !bottom.contains("Hidden"), "{bottom:?}");
    pdf_document_free(doc);
}

#[test]
fn test_an_unknown_text_option_is_an_invalid_argument() {
    let doc = open();
    let (_, err) = text_with(doc, Some(r#"{"exclude_layer":["Draft"]}"#));
    assert_eq!(err, 1);
    let (_, err) = text_with(doc, Some("not json"));
    assert_eq!(err, 1);
    pdf_document_free(doc);
}

/// Table detection and artifacts apply to whole-page extraction only; asking
/// to turn one off together with a region or an exclusion would be ignored,
/// so it is refused instead.
#[test]
fn test_a_whole_page_option_with_a_region_or_an_exclusion_is_refused() {
    let doc = open();
    for options in [
        r#"{"region":[0,0,612,200],"extract_tables":false}"#,
        r#"{"exclude_layers":["Draft"],"include_artifacts":false}"#,
    ] {
        let (_, err) = text_with(doc, Some(options));
        assert_eq!(err, 1, "{options}");
    }
    let (_, err) = text_with(doc, Some(r#"{"region":[0,0,612,200],"extract_tables":true}"#));
    assert_eq!(err, 0);
    pdf_document_free(doc);
}
