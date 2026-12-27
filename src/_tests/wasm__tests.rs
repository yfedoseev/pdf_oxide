use super::*;

// ========================================================================
// Test Helpers
// ========================================================================

fn make_text_pdf(text: &str) -> Vec<u8> {
    crate::api::Pdf::from_text(text).unwrap().into_bytes()
}

fn doc_from_text(text: &str) -> WasmPdfDocument {
    WasmPdfDocument::new(make_text_pdf(text).to_vec(), None).unwrap()
}

/// `signPdfBytesIntoField` signs into the named field of a document
/// prepared for signing: the signed bytes open with one signature.
#[cfg(feature = "signatures")]
#[test]
fn test_signing_into_an_existing_field_round_trips() {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").unwrap();
    let cert = WasmCertificate::load_pkcs12(&p12, "testpass").unwrap_or_else(|_| panic!("p12"));
    let pdf = std::fs::read("tests/fixtures/empty_signature_field.pdf").unwrap();
    let signed = wasm_sign_pdf_bytes_into_field(&pdf, &cert, "Approval", None, None)
        .unwrap_or_else(|_| panic!("signed"));
    let doc = crate::document::PdfDocument::from_bytes(signed).unwrap();
    assert_eq!(crate::signatures::count_signatures(&doc).unwrap(), 1);
}

/// Epoch times are plain numbers in JavaScript. An `i64` crosses
/// wasm-bindgen as a BigInt, which `new Date(t * 1000)` rejects
/// ("Cannot mix BigInt and other types").
#[test]
fn test_a_timestamps_time_is_a_javascript_number() {
    // A bare TSTInfo whose genTime is 2023-06-07 11:26:26 UTC.
    let tst_info = [
        "3081B302010106042A0304013031300D060960864801650304020105000420",
        "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD",
        "020104180F32303233303630373131323632365A300A020101800201F4810164",
        "0101FF0208314CFCE4E0651827A048A4463044310B30090603550406130255533113",
        "301106035504080C0A536F6D652D5374617465310D300B060355040A0C04546573",
        "743111300F06035504030C085465737420545341",
    ]
    .concat();
    let der: Vec<u8> = (0..tst_info.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&tst_info[i..i + 2], 16).unwrap())
        .collect();
    let ts = WasmTimestamp::parse(&der).expect("parse");
    let time: f64 = ts.time();
    assert_eq!(time, 1_686_137_186.0);
}

/// Opening a document holds one copy of the file, the parser's. A
/// second copy kept for a possible editor doubled the linear memory a
/// browser tab needed just to open a document.
#[cfg(target_os = "linux")]
#[test]
fn test_opening_a_document_holds_one_copy_of_the_file() {
    const SIZE: usize = 128 << 20;
    let rss = || -> usize {
        let statm = std::fs::read_to_string("/proc/self/statm").expect("statm");
        let pages: usize = statm.split_whitespace().nth(1).unwrap().parse().unwrap();
        pages * 4096
    };
    // A one-page PDF padded with a comment line after the header.
    let mut pdf = b"%PDF-1.4\n%".to_vec();
    pdf.resize(pdf.len() + SIZE, b'x');
    pdf.push(b'\n');
    let mut offsets = Vec::new();
    for (i, obj) in [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>",
    ]
    .iter()
    .enumerate()
    {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );

    let before = rss();
    let mut doc = WasmPdfDocument::new(pdf.to_vec(), None).expect("open");
    let grown = rss().saturating_sub(before);
    assert_eq!(doc.page_count().expect("pages"), 1);
    assert!(
        grown < SIZE * 3 / 2,
        "opening grew RSS by {:.2}x the file size",
        grown as f64 / SIZE as f64
    );
}

/// Two pages whose text is `first` and `second`.
fn two_page_pdf() -> Vec<u8> {
    let page = |n: u32| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {n} 0 R \
                 /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 \
                 /BaseFont /Helvetica >> >> >> >>"
        )
    };
    let content = |t: &str| {
        let s = format!("BT /F1 12 Tf 72 720 Td ({t}) Tj ET");
        format!("<< /Length {} >>\nstream\n{s}\nendstream", s.len())
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        page(5),
        page(6),
        content("first"),
        content("second"),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// The saved document's page texts and title.
fn saved(bytes: Vec<u8>) -> (Vec<String>, Option<String>) {
    let doc = PdfDocument::from_bytes(bytes.clone()).unwrap();
    let texts = (0..doc.page_count().unwrap())
        .map(|i| doc.extract_text(i).unwrap().trim().to_string())
        .collect();
    let title = DocumentEditor::from_bytes(bytes).unwrap().title().unwrap();
    (texts, title)
}

/// `deletePage` and `movePage` edit the editor that `saveToBytes` writes,
/// keeping the edits made before them. They rebuilt the document from the
/// original bytes in a throwaway editor, so the next save wrote the
/// untouched editor: the deleted page came back and the earlier title
/// with it, while reads showed the page gone.
#[test]
fn test_page_edits_reach_the_saved_document_with_earlier_edits() {
    let mut doc = WasmPdfDocument::new(two_page_pdf().to_vec(), None).unwrap();
    doc.set_title("Kept").unwrap();
    doc.delete_page(0).unwrap();
    let read = doc.extract_all_text().unwrap();
    assert!(read.contains("second") && !read.contains("first"), "reads disagree: {read:?}");
    let (texts, title) = saved(doc.save_to_bytes().unwrap());
    assert_eq!(texts, ["second"]);
    assert_eq!(title.as_deref(), Some("Kept"));

    let mut doc = WasmPdfDocument::new(two_page_pdf().to_vec(), None).unwrap();
    doc.set_title("Kept").unwrap();
    doc.move_page(0, 1).unwrap();
    let (texts, title) = saved(doc.save_to_bytes().unwrap());
    assert_eq!(texts, ["second", "first"]);
    assert_eq!(title.as_deref(), Some("Kept"));
}

/// An erased region filters extraction on the page it was drawn on, and
/// a page edit that renumbers pages carries it along. The edit re-reads
/// the document, whose erase map starts empty, so the erased text was
/// read again after any `deletePage`, `movePage` or `mergeFrom`.
#[test]
fn test_an_erased_region_follows_its_page_through_a_page_move() {
    let mut doc = WasmPdfDocument::new(two_page_pdf().to_vec(), None).unwrap();
    doc.erase_region(1, 0.0, 700.0, 612.0, 760.0).unwrap();
    doc.move_page(0, 1).unwrap();
    // "second" is page 0 now and stays erased; "first" is page 1 and was
    // never erased.
    let page = |doc: &mut WasmPdfDocument, i| {
        doc.reader()
            .unwrap()
            .extract_text(i)
            .unwrap()
            .trim()
            .to_string()
    };
    assert_eq!(page(&mut doc, 0), "", "the erased page's text came back");
    assert_eq!(page(&mut doc, 1), "first", "the erasure landed on another page");
}

#[test]
fn test_an_erased_region_survives_deleting_an_earlier_page() {
    let mut doc = WasmPdfDocument::new(two_page_pdf().to_vec(), None).unwrap();
    doc.erase_region(1, 0.0, 700.0, 612.0, 760.0).unwrap();
    doc.delete_page(0).unwrap();
    let text = doc.reader().unwrap().extract_text(0).unwrap();
    assert_eq!(text.trim(), "", "the erased page's text came back");
}

/// An erasure on a page that is then deleted goes with it and leaves the
/// pages after it alone.
#[test]
fn test_deleting_an_erased_page_leaves_the_next_page_readable() {
    let mut doc = WasmPdfDocument::new(two_page_pdf().to_vec(), None).unwrap();
    doc.erase_region(0, 0.0, 700.0, 612.0, 760.0).unwrap();
    doc.delete_page(0).unwrap();
    let text = doc.reader().unwrap().extract_text(0).unwrap();
    assert_eq!(text.trim(), "second");
}

/// `extractPages` extracts from the document as edited, in the order
/// asked. It rebuilt from the original bytes, dropping every pending edit,
/// and kept pages in document order.
#[test]
fn test_extract_pages_keeps_pending_edits_and_order() {
    let mut doc = WasmPdfDocument::new(two_page_pdf().to_vec(), None).unwrap();
    doc.set_title("Kept").unwrap();
    let (texts, title) = saved(doc.extract_pages(vec![1, 0]).unwrap());
    assert_eq!(texts, ["second", "first"]);
    assert_eq!(title.as_deref(), Some("Kept"));
}

/// `exportFormData` builds its bytes in memory. It wrote them to a fixed
/// `/tmp` path and read them back, which wasm32-unknown-unknown — the
/// browser, bundler and edge targets — has no filesystem for, so every
/// call failed there. With that path taken by a directory, a round trip
/// through the filesystem fails natively too.
#[test]
fn test_export_form_data_does_not_touch_the_filesystem() {
    let blocker = std::path::Path::new("/tmp/pdf_oxide_form_export_wasm.tmp");
    let _ = std::fs::create_dir(blocker);
    let bytes = {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R] >>".to_string(),
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /V (Ada) \
                     /Rect [72 700 272 720] /P 3 0 R >>"
                .to_string(),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, body) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        let n = objects.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        pdf
    };
    let mut doc = WasmPdfDocument::new(bytes.to_vec(), None).unwrap();
    let fdf = doc.export_form_data(Some("fdf".into()));
    let xfdf = doc.export_form_data(Some("xfdf".into()));
    let _ = std::fs::remove_dir(blocker);
    let contains = |b: &[u8], s: &str| b.windows(s.len()).any(|w| w == s.as_bytes());
    assert!(contains(&fdf.unwrap(), "Ada"));
    assert!(contains(&xfdf.unwrap(), "Ada"));
}

fn make_markdown_pdf(md: &str) -> Vec<u8> {
    crate::api::PdfBuilder::new()
        .from_markdown(md)
        .unwrap()
        .into_bytes()
}

// ========================================================================
// Group: Constructor
// ========================================================================

#[test]
fn test_new_valid_pdf() {
    let bytes = make_text_pdf("Hello world");
    let result = WasmPdfDocument::new(bytes.to_vec(), None);
    assert!(result.is_ok());
}

// Error-path tests require JsValue::from_str() which only works on wasm32
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_new_invalid_bytes() {
    let result = WasmPdfDocument::new(b"not a pdf at all".to_vec(), None);
    assert!(result.is_err());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_new_empty_bytes() {
    let result = WasmPdfDocument::new(b"".to_vec(), None);
    assert!(result.is_err());
}

// ========================================================================
// Group: Core Read-Only
// ========================================================================

#[test]
fn test_page_count() {
    let mut doc = doc_from_text("Hello");
    let count = doc.page_count().unwrap();
    assert_eq!(count, 1);
}

/// The version is the contract's named `{ major, minor }` value.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_version_is_a_major_and_minor_object() {
    let doc = doc_from_text("Hello");
    let ver = doc.version().unwrap();
    let field = |name: &str| {
        js_sys::Reflect::get(&ver, &JsValue::from_str(name))
            .unwrap()
            .as_f64()
            .unwrap()
    };
    assert!(field("major") >= 1.0, "major version should be at least 1");
    assert!(field("minor") >= 0.0);
}

#[test]
fn test_authenticate_unencrypted() {
    let mut doc = doc_from_text("Hello");
    let result = doc.authenticate("password");
    assert!(result.is_ok());
}

#[test]
fn test_has_structure_tree_false() {
    let mut doc = doc_from_text("Hello");
    assert!(!doc.has_structure_tree().unwrap_or(false));
}

#[test]
fn test_page_count_from_markdown() {
    let bytes = make_markdown_pdf("# Title\n\nSome content");
    let mut doc = WasmPdfDocument::new(bytes.to_vec(), None).unwrap();
    assert!(doc.page_count().unwrap() >= 1);
}

// ========================================================================
// Group: Text Extraction
// ========================================================================

// Builds or reads a `JsValue`, which only exists on wasm32.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_extract_text() {
    let mut doc = doc_from_text("Hello world");
    let text = doc.extract_text(0, JsValue::UNDEFINED).unwrap();
    assert!(
        text.contains("Hello") || text.contains("world"),
        "extracted text should contain source content, got: {}",
        text
    );
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_extract_text_invalid_page() {
    let mut doc = doc_from_text("Hello");
    let result = doc.extract_text(999, JsValue::UNDEFINED);
    assert!(result.is_err());
}

#[test]
fn test_extract_all_text() {
    let mut doc = doc_from_text("Hello world");
    let text = doc.extract_all_text().unwrap();
    assert!(!text.is_empty(), "extract_all_text should return non-empty");
}

// Builds or reads a `JsValue`, which only exists on wasm32.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_extract_text_preserves_content() {
    let mut doc = doc_from_text("Test content 12345");
    let text = doc.extract_text(0, JsValue::UNDEFINED).unwrap();
    assert!(text.contains("12345"), "should preserve numeric content, got: {}", text);
}

// ========================================================================
// Group: Format Conversion
// ========================================================================

#[test]
fn test_to_markdown() {
    let mut doc = doc_from_text("Hello markdown");
    let md = doc.to_markdown(0, None, None, None, None, None).unwrap();
    assert!(!md.is_empty());
}

#[test]
fn test_to_markdown_all() {
    let mut doc = doc_from_text("Hello markdown");
    let md = doc.to_markdown_all(None, None, None, None, None).unwrap();
    assert!(!md.is_empty());
}

#[test]
fn test_to_html() {
    let mut doc = doc_from_text("Hello html");
    let html = doc.to_html(0, None, None, None, None, None).unwrap();
    assert!(!html.is_empty());
}

#[test]
fn test_to_html_all() {
    let mut doc = doc_from_text("Hello html");
    let html = doc.to_html_all(None, None, None, None, None).unwrap();
    assert!(!html.is_empty());
}

#[test]
fn test_to_plain_text() {
    let mut doc = doc_from_text("Hello plain");
    let text = doc.to_plain_text(0, None).unwrap();
    assert!(!text.is_empty());
}

#[test]
fn test_to_plain_text_all() {
    let mut doc = doc_from_text("Hello plain");
    let text = doc.to_plain_text_all(None).unwrap();
    assert!(!text.is_empty());
}

#[test]
fn test_to_markdown_with_options() {
    let mut doc = doc_from_text("Hello options");
    let md = doc
        .to_markdown(0, Some(false), Some(false), None, None, None)
        .unwrap();
    assert!(!md.is_empty());
}

#[test]
fn test_to_markdown_and_html_take_a_table_mode() {
    let mut doc = doc_from_text("Hello tables");
    assert!(doc
        .to_markdown(0, None, None, None, Some("ruled-only".into()), None)
        .is_ok());
    assert!(doc
        .to_html_all(None, None, None, Some("off".into()), None)
        .is_ok());
}

// Error-path tests require JsValue::from_str() which only works on wasm32
#[test]
#[cfg(target_arch = "wasm32")]
fn test_to_markdown_refuses_an_unknown_table_mode() {
    let mut doc = doc_from_text("Hello tables");
    assert!(doc
        .to_markdown(0, None, None, None, Some("sometimes".into()), None)
        .is_err());
}

#[test]
fn test_to_html_with_options() {
    let mut doc = doc_from_text("Hello options");
    let html = doc
        .to_html(0, Some(true), Some(false), None, None, None)
        .unwrap();
    assert!(!html.is_empty());
}

// ========================================================================
// Group: Structured Extraction (serde_wasm_bindgen — wasm32 only)
// ========================================================================

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_extract_chars_ok() {
    let mut doc = doc_from_text("ABC");
    let result = doc.extract_chars(0, None, None, None);
    assert!(result.is_ok());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_extract_spans_ok() {
    let mut doc = doc_from_text("Hello spans");
    let result = doc.extract_spans(0, None, None);
    assert!(result.is_ok());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_extract_chars_invalid_page() {
    let mut doc = doc_from_text("ABC");
    let result = doc.extract_chars(999, None, None, None);
    assert!(result.is_err());
}

// ========================================================================
// Group: Search (serde_wasm_bindgen — wasm32 only)
// ========================================================================

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_search_found() {
    let mut doc = doc_from_text("Hello world test search");
    let result = doc.search("Hello", None, Some(true), None, None);
    assert!(result.is_ok());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_search_not_found() {
    let mut doc = doc_from_text("Hello world");
    let result = doc.search("ZZZZZ_NONEXISTENT", None, Some(true), None, None);
    assert!(result.is_ok());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_search_page_found() {
    let mut doc = doc_from_text("Hello searchable content");
    let result = doc.search_page(0, "Hello", None, Some(true), None, None);
    assert!(result.is_ok());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_search_page_invalid() {
    let mut doc = doc_from_text("Hello");
    let result = doc.search_page(999, "Hello", None, Some(true), None, None);
    let _ = result;
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_prepare_search_then_search_finds_term() {
    let mut doc = doc_from_text("Hello prepared searchable term");
    assert!(doc.prepare_search().is_ok());
    let result = doc.search("prepared", None, Some(true), None, None);
    assert!(result.is_ok());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_clear_search_index_then_search_still_finds_term() {
    let mut doc = doc_from_text("Hello cleared searchable term");
    assert!(doc.prepare_search().is_ok());
    assert!(doc.clear_search_index().is_ok());
    let result = doc.search("cleared", None, Some(true), None, None);
    assert!(result.is_ok());
}

// ========================================================================
// Group: Image Info (serde_wasm_bindgen — wasm32 only)
// ========================================================================

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_extract_images_ok() {
    let mut doc = doc_from_text("No images here");
    let result = doc.extract_images(0, None);
    assert!(result.is_ok());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_page_image_handles_list_without_decoding() {
    let mut doc = doc_from_text("No images here");
    let result = doc.page_image_handles(0).expect("handles");
    assert_eq!(js_sys::Array::from(&result).length(), 0);
    assert!(doc.page_image_handles(999).is_err());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_extract_images_invalid_page() {
    let mut doc = doc_from_text("Hello");
    let result = doc.extract_images(999, None);
    assert!(result.is_err());
}

// ========================================================================
// Group: Document Structure (serde_wasm_bindgen — wasm32 only)
// ========================================================================

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_get_outline_ok() {
    let mut doc = doc_from_text("No outline here");
    let result = doc.get_outline();
    assert!(result.is_ok());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_get_annotations_ok() {
    let mut doc = doc_from_text("No annotations here");
    let result = doc.get_annotations(0);
    assert!(result.is_ok());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_get_annotations_invalid_page() {
    let mut doc = doc_from_text("Hello");
    let result = doc.get_annotations(999);
    assert!(result.is_err());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_extract_paths_ok() {
    let mut doc = doc_from_text("No paths here");
    let result = doc.extract_paths(0, None);
    assert!(result.is_ok());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_extract_paths_invalid_page() {
    let mut doc = doc_from_text("Hello");
    let result = doc.extract_paths(999, None);
    assert!(result.is_err());
}

// ========================================================================
// Group: Metadata Editing
// ========================================================================

#[test]
fn test_set_title() {
    let mut doc = doc_from_text("Hello");
    assert!(doc.set_title("My Title").is_ok());
}

#[test]
fn test_set_author() {
    let mut doc = doc_from_text("Hello");
    assert!(doc.set_author("Author Name").is_ok());
}

#[test]
fn test_set_subject() {
    let mut doc = doc_from_text("Hello");
    assert!(doc.set_subject("Subject Line").is_ok());
}

#[test]
fn test_set_keywords() {
    let mut doc = doc_from_text("Hello");
    assert!(doc.set_keywords("pdf, test, rust").is_ok());
}

// ========================================================================
// Group: Page Properties
// ========================================================================

#[test]
fn test_page_rotation() {
    let mut doc = doc_from_text("Hello");
    let rotation = doc.page_rotation(0).unwrap();
    assert_eq!(rotation, 0);
}

#[test]
fn test_set_page_rotation() {
    let mut doc = doc_from_text("Hello");
    assert!(doc.set_page_rotation(0, 90).is_ok());
    let rotation = doc.page_rotation(0).unwrap();
    assert_eq!(rotation, 90);
}

#[test]
fn test_rotate_page() {
    let mut doc = doc_from_text("Hello");
    assert!(doc.rotate_page(0, 90).is_ok());
}

#[test]
fn test_rotate_all_pages() {
    let mut doc = doc_from_text("Hello");
    assert!(doc.rotate_all_pages(180).is_ok());
}

#[test]
fn test_page_media_box() {
    let mut doc = doc_from_text("Hello");
    let mbox = doc.page_media_box(0).unwrap();
    assert_eq!(mbox.len(), 4, "media box should have 4 coordinates");
    assert!(mbox[2] > mbox[0], "urx should be greater than llx");
    assert!(mbox[3] > mbox[1], "ury should be greater than lly");
}

#[test]
fn test_set_page_media_box() {
    let mut doc = doc_from_text("Hello");
    assert!(doc.set_page_media_box(0, 0.0, 0.0, 612.0, 792.0).is_ok());
}

// page_crop_box returns JsValue via serde_wasm_bindgen — wasm32 only
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_page_crop_box_unset() {
    let mut doc = doc_from_text("Hello");
    let result = doc.page_crop_box(0);
    assert!(result.is_ok());
}

#[test]
fn test_set_page_crop_box() {
    let mut doc = doc_from_text("Hello");
    assert!(doc.set_page_crop_box(0, 10.0, 10.0, 600.0, 780.0).is_ok());
}

#[test]
fn test_crop_margins() {
    let mut doc = doc_from_text("Hello");
    assert!(doc.crop_margins(10.0, 10.0, 10.0, 10.0).is_ok());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_page_rotation_invalid_page() {
    let mut doc = doc_from_text("Hello");
    let result = doc.page_rotation(999);
    assert!(result.is_err());
}

// ========================================================================
// Group: Erase / Whiteout
// ========================================================================

#[test]
fn test_erase_region() {
    let mut doc = doc_from_text("Hello");
    assert!(doc.erase_region(0, 0.0, 0.0, 100.0, 100.0).is_ok());
}

#[test]
fn test_erase_regions_valid() {
    let mut doc = doc_from_text("Hello");
    let rects = [0.0, 0.0, 100.0, 100.0, 200.0, 200.0, 300.0, 300.0];
    assert!(doc.erase_regions(0, &rects).is_ok());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_erase_regions_invalid_length() {
    let mut doc = doc_from_text("Hello");
    let rects = [0.0, 0.0, 100.0]; // Not a multiple of 4
    let result = doc.erase_regions(0, &rects);
    assert!(result.is_err());
}

#[test]
fn test_clear_erase_regions() {
    let mut doc = doc_from_text("Hello");
    doc.erase_region(0, 0.0, 0.0, 100.0, 100.0).unwrap();
    assert!(doc.clear_erase_regions(0).is_ok());
}

// ========================================================================
// Group: Annotations
// ========================================================================

#[test]
fn test_flatten_page_annotations() {
    let mut doc = doc_from_text("Hello");
    assert!(doc.flatten_page_annotations(0).is_ok());
}

#[test]
fn test_flatten_all_annotations() {
    let mut doc = doc_from_text("Hello");
    assert!(doc.flatten_all_annotations().is_ok());
}

// ========================================================================
// Group: Redaction
// ========================================================================

#[test]
fn test_apply_page_redactions() {
    let mut doc = doc_from_text("Hello");
    assert!(doc.apply_page_redactions(0).is_ok());
}

#[test]
fn test_apply_all_redactions() {
    let mut doc = doc_from_text("Hello");
    assert!(doc.apply_all_redactions().is_ok());
}

// ========================================================================
// Group: Form Fields
// ========================================================================

fn make_form_pdf() -> Vec<u8> {
    use crate::geometry::Rect;
    use crate::writer::{CheckboxWidget, ComboBoxWidget, PdfWriter, TextFieldWidget};

    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(612.0, 792.0);
        page.add_text_field(
            TextFieldWidget::new("name", Rect::new(72.0, 700.0, 200.0, 20.0)).with_value("Alice"),
        );
        page.add_checkbox(
            CheckboxWidget::new("agree", Rect::new(72.0, 650.0, 15.0, 15.0)).checked(),
        );
        page.add_combo_box(
            ComboBoxWidget::new("color", Rect::new(72.0, 600.0, 150.0, 20.0))
                .with_options(vec!["Red", "Blue", "Green"])
                .with_value("Blue"),
        );
    }
    writer.finish().expect("Failed to create form PDF")
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_get_form_fields_returns_array() {
    let bytes = make_form_pdf();
    let mut doc = WasmPdfDocument::new(bytes.to_vec(), None).unwrap();
    let result = doc.get_form_fields().unwrap();
    assert!(js_sys::Array::is_array(&result));
    let arr = js_sys::Array::from(&result);
    assert!(arr.length() >= 3, "Should have at least 3 fields, got {}", arr.length());
}

#[test]
fn test_has_xfa_on_plain_pdf() {
    let mut doc = doc_from_text("No XFA");
    assert!(!doc.has_xfa().unwrap(), "Plain text PDF should not have XFA");
}

#[test]
fn test_has_xfa_on_form_pdf() {
    let bytes = make_form_pdf();
    let mut doc = WasmPdfDocument::new(bytes.to_vec(), None).unwrap();
    assert!(!doc.has_xfa().unwrap(), "PdfWriter form should not have XFA");
}

// ========================================================================
// Group: Image Manipulation (serde_wasm_bindgen — wasm32 only)
// ========================================================================

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_page_images() {
    let mut doc = doc_from_text("Hello");
    let result = doc.page_images(0);
    assert!(result.is_ok());
}

// ========================================================================
// Group: Save
// ========================================================================

#[test]
fn test_save_to_bytes() {
    let mut doc = doc_from_text("Hello save");
    let bytes = doc.save_to_bytes().unwrap();
    assert!(!bytes.is_empty(), "saved bytes should not be empty");
}

/// The signature save options are reachable from JavaScript (surface
/// only; their behaviour is tested in the editor).
#[test]
fn test_signature_save_options_are_exposed() {
    let mut doc = doc_from_text("Hello options");
    doc.allow_invalidating_signatures(true).unwrap();
    doc.allow_changes_certification_forbids(true).unwrap();
    assert!(!doc.save_to_bytes().unwrap().is_empty());
}

#[test]
fn test_save_to_bytes_pdf_header() {
    let mut doc = doc_from_text("Hello header");
    let bytes = doc.save_to_bytes().unwrap();
    assert!(bytes.starts_with(b"%PDF"), "saved bytes should start with PDF header");
}

#[test]
fn test_save_encrypted_to_bytes() {
    let mut doc = doc_from_text("Hello encrypted");
    let bytes = doc
        .save_encrypted_to_bytes("pass", None, None, None, None, None)
        .unwrap();
    assert!(!bytes.is_empty());
    assert!(bytes.starts_with(b"%PDF"));
}

// The editor works on a second copy of the document's bytes; a document
// opened with its password edits and saves with that access.
#[test]
#[cfg(not(feature = "fips"))]
fn test_a_password_opened_document_can_be_edited_and_saved() {
    let encrypted = doc_from_text("Kept behind a password")
        .save_encrypted_to_bytes("pass", None, None, None, None, None)
        .unwrap();

    let mut doc = WasmPdfDocument::open_with_password(encrypted.clone(), "pass".into()).unwrap();
    doc.set_title("Edited").unwrap();
    let saved = doc
        .save_to_bytes()
        .expect("a password-opened document saves");
    let reopened = PdfDocument::from_bytes(saved).unwrap();
    assert!(reopened
        .extract_text(0)
        .unwrap()
        .contains("Kept behind a password"));

    // A locked document still answers what is not encrypted (a page's
    // rotation and boxes), though it refuses an edit.
    let mut locked = WasmPdfDocument::new(encrypted.clone(), None).unwrap();
    assert_eq!(locked.page_rotation(0).unwrap(), 0);
    assert_eq!(locked.page_media_box(0).unwrap().len(), 4);

    // A read before the password opens the editor without a key; the
    // password given afterwards reaches it, so an edit then saves.
    let mut titled = doc_from_text("Kept behind a password");
    titled.set_title("A plain title").unwrap();
    let titled = titled
        .save_encrypted_to_bytes("pass", None, None, None, None, None)
        .unwrap();
    let mut read_first = WasmPdfDocument::new(titled, None).unwrap();
    read_first.page_media_box(0).unwrap();
    assert!(read_first.authenticate("pass").unwrap());
    // documentInfo reads the open editor: its title is text, not
    // ciphertext.
    let info = read_first
        .opened_editor()
        .unwrap()
        .unwrap()
        .get_info()
        .unwrap();
    assert_eq!(info.title.as_deref(), Some("A plain title"));
    read_first.set_title("Edited after a read").unwrap();
    let saved = PdfDocument::from_bytes(read_first.save_to_bytes().unwrap()).unwrap();
    assert_eq!(saved.document_info().unwrap().title.as_deref(), Some("Edited after a read"));
    assert!(saved
        .extract_text(0)
        .unwrap()
        .contains("Kept behind a password"));

    // Authenticated after opening, the document edits and saves too.
    let mut late = WasmPdfDocument::new(encrypted, None).unwrap();
    assert!(late.authenticate("pass").unwrap());
    late.set_title("Edited after the password").unwrap();
    assert!(late.save_to_bytes().is_ok(), "the document saves once authenticated");
}

// A locked document refuses what is encrypted (its Info strings, its
// page images) and answers them once authenticated.
#[cfg(all(target_arch = "wasm32", not(feature = "fips")))]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_a_locked_document_refuses_its_info_and_images_until_authenticated() {
    let mut titled = doc_from_text("Kept behind a password");
    titled.set_title("A plain title").unwrap();
    let locked = titled
        .save_encrypted_to_bytes("pass", None, None, None, None, None)
        .unwrap();
    let mut doc = WasmPdfDocument::new(locked, None).unwrap();
    assert!(doc.document_info().is_err());
    assert!(doc.page_images(0).is_err());
    assert!(doc.authenticate("pass").unwrap());
    assert!(doc.document_info().is_ok());
    assert!(doc.page_images(0).is_ok());
}

// A locked document refuses the reads made of its encrypted strings
// (outline, annotations, form fields, page labels) and answers them once
// authenticated.
#[cfg(all(target_arch = "wasm32", not(feature = "fips")))]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_a_locked_document_refuses_its_string_reads_until_authenticated() {
    let locked = doc_from_text("Kept behind a password")
        .save_encrypted_to_bytes("pass", None, None, None, None, None)
        .unwrap();
    let mut doc = WasmPdfDocument::new(locked, None).unwrap();
    assert!(doc.get_outline().is_err(), "the outline of a locked document came back");
    assert!(
        doc.get_annotations(0).is_err(),
        "the annotations of a locked document came back"
    );
    assert!(doc.get_form_fields().is_err(), "the form fields of a locked document came back");
    assert!(doc.page_labels().is_err(), "the page labels of a locked document came back");
    assert!(doc.authenticate("pass").unwrap());
    assert!(doc.get_outline().is_ok());
    assert!(doc.get_annotations(0).is_ok());
    assert!(doc.get_form_fields().is_ok());
    assert!(doc.page_labels().is_ok());
}

// An edit before the password is given is refused with the
// authentication error, not staged over ciphertext and written garbled
// once the password arrives. (An error is a `JsValue`: wasm32 only.)
#[cfg(all(target_arch = "wasm32", not(feature = "fips")))]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_an_edit_before_the_password_is_refused() {
    let encrypted = doc_from_text("Kept behind a password")
        .save_encrypted_to_bytes("pass", None, None, None, None, None)
        .unwrap();
    let mut doc = WasmPdfDocument::new(encrypted, None).unwrap();
    assert!(doc.set_title("Too early").is_err());
    assert!(doc.authenticate("pass").unwrap());
    doc.set_title("In time").unwrap();
    let saved = PdfDocument::from_bytes(doc.save_to_bytes().unwrap()).unwrap();
    assert_eq!(saved.document_info().unwrap().title.as_deref(), Some("In time"));
}

// Builds or reads a `JsValue`, which only exists on wasm32.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_save_roundtrip() {
    let mut doc = doc_from_text("Roundtrip test");
    doc.set_title("Roundtrip Title").unwrap();
    let bytes = doc.save_to_bytes().unwrap();

    let mut doc2 = WasmPdfDocument::new(bytes.to_vec(), None).unwrap();
    let text = doc2.extract_text(0, JsValue::UNDEFINED).unwrap();
    assert!(text.contains("Roundtrip"), "roundtrip should preserve text, got: {}", text);
}

// ========================================================================
// Group: WasmPdf Creation
// ========================================================================

#[test]
fn test_wasm_pdf_from_markdown() {
    let result = WasmPdf::from_markdown("# Hello\n\nWorld", None, None);
    assert!(result.is_ok());
}

#[test]
fn test_wasm_pdf_from_html() {
    let result = WasmPdf::from_html("<h1>Hello</h1><p>World</p>", None, None);
    assert!(result.is_ok());
}

#[test]
fn test_wasm_pdf_from_text() {
    let result = WasmPdf::from_text("Hello world", None, None);
    assert!(result.is_ok());
}

#[test]
fn test_wasm_pdf_to_bytes() {
    let pdf = WasmPdf::from_text("Hello bytes", None, None).unwrap();
    let bytes = pdf.to_bytes().unwrap();
    assert!(!bytes.is_empty());
    assert!(bytes.starts_with(b"%PDF"));
}

#[test]
fn test_wasm_pdf_size() {
    let pdf = WasmPdf::from_text("Hello size", None, None).unwrap();
    assert!(pdf.size().unwrap() > 0, "PDF size should be positive");
}

#[test]
fn test_wasm_pdf_with_metadata() {
    let pdf = WasmPdf::from_markdown(
        "# Test",
        Some("Test Title".to_string()),
        Some("Test Author".to_string()),
    )
    .unwrap();
    assert!(pdf.size().unwrap() > 0);
    let mut doc = WasmPdfDocument::new(pdf.to_bytes().unwrap().to_vec(), None).unwrap();
    assert_eq!(doc.page_count().unwrap(), 1);
}

// ========================================================================
// Group: Lazy Editor Init
// ========================================================================

/// Whether the document has opened its editor.
fn has_editor(doc: &WasmPdfDocument) -> bool {
    doc.state.editor.borrow().is_some()
}

/// The address of the reader's bytes, as it is now: a reader rebuilt
/// from the editor holds new bytes.
fn reader_bytes_id(doc: &WasmPdfDocument) -> usize {
    std::sync::Arc::as_ptr(&doc.reader_as_is().unwrap().source_bytes().unwrap()) as usize
}

/// A copy of a document (a page region holds one) is the same document:
/// an editor opened through one is the other's editor too.
#[test]
fn test_a_copy_of_a_document_shares_its_editor() {
    let mut doc = doc_from_text("Hello");
    let copy = doc.clone();
    doc.set_title("Shared").unwrap();
    assert!(has_editor(&copy));
}

/// Page edits re-read the document once, at the next read: rebuilding
/// the reader after every edit serialized and parsed the whole document
/// once per edit, each time holding several copies of it in linear
/// memory that never shrinks.
#[test]
fn test_consecutive_page_edits_rebuild_the_reader_once_at_the_next_read() {
    let mut three = doc_from_text("one");
    three.merge_from(&make_text_pdf("two")).unwrap();
    three.merge_from(&make_text_pdf("three")).unwrap();
    let mut doc = WasmPdfDocument::new(three.save_to_bytes().unwrap(), None).unwrap();
    let opened = reader_bytes_id(&doc);
    doc.delete_page(0).unwrap();
    doc.move_page(1, 0).unwrap();
    doc.delete_page(1).unwrap();
    assert_eq!(reader_bytes_id(&doc), opened, "a page edit rebuilt the reader before a read");
    assert_eq!(doc.page_count().unwrap(), 1);
    let reread = reader_bytes_id(&doc);
    assert_ne!(reread, opened, "the read did not see the edits");
    assert_eq!(doc.page_count().unwrap(), 1);
    assert_eq!(reader_bytes_id(&doc), reread, "a second read rebuilt the reader again");
}

/// A PDF/A conversion is what the next save writes, with the edits made
/// before it: the conversion used to change only the reader, so an editor
/// already open (by an edit, or by a read that opens it) saved the
/// unconverted document.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_a_pdf_a_conversion_is_what_the_next_save_writes() {
    let mut edited = doc_from_text("Converted");
    edited.set_title("Kept").unwrap();
    edited.convert_to_pdf_a("2b").unwrap();
    let has_output_intent = |bytes: Vec<u8>| {
        let doc = PdfDocument::from_bytes(bytes).unwrap();
        let catalog = doc.catalog().unwrap();
        (
            catalog
                .as_dict()
                .is_some_and(|d| d.contains_key("OutputIntents")),
            doc,
        )
    };
    let (converted, again) = has_output_intent(edited.save_to_bytes().unwrap());
    assert!(converted, "the saved file is not the converted one");
    assert_eq!(again.document_info().unwrap().title.as_deref(), Some("Kept"));

    let mut read_first = doc_from_text("Converted");
    read_first.page_rotation(0).unwrap();
    read_first.convert_to_pdf_a("2b").unwrap();
    assert!(has_output_intent(read_first.save_to_bytes().unwrap()).0);
}

/// A destructive redaction reaches the next read: the redacted words are
/// gone from extraction, not only from the saved file.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_a_redaction_reaches_the_next_read() {
    let mut doc = doc_from_text("Visible Secretword");
    assert!(doc
        .extract_text(0, JsValue::UNDEFINED)
        .unwrap()
        .contains("Secretword"));
    doc.add_redaction(0, 0.0, 0.0, 612.0, 792.0, None).unwrap();
    doc.apply_redactions_destructive(None).unwrap();
    let text = doc.extract_text(0, JsValue::UNDEFINED).unwrap();
    assert!(
        !text.contains("Secretword"),
        "the read after a redaction saw the old text: {text:?}"
    );
}

/// A region erased before a PDF/A conversion is still covered in the
/// next save, not only left out of reads: the editor opened after the
/// conversion takes the reader's erasures. (An erasure masks: the save
/// paints a white cover over the region.)
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_an_erasure_before_a_conversion_stays_in_the_save() {
    let mut doc = doc_from_text("Erased words");
    doc.erase_region(0, 0.0, 0.0, 612.0, 792.0).unwrap();
    doc.convert_to_pdf_a("2b").unwrap();
    assert!(!doc
        .extract_text(0, JsValue::UNDEFINED)
        .unwrap()
        .contains("Erased"));
    let saved = PdfDocument::from_bytes(doc.save_to_bytes().unwrap()).unwrap();
    let content = saved.get_page_content_data(0).unwrap();
    assert!(
        content.windows(9).any(|w| w == b"1 1 1 rg\n"),
        "the saved page has no cover over the erased region"
    );
}

/// A content edit reaches the next read, as a page edit does: every
/// read goes through the reader, which re-reads the document once after
/// any edit since its last read, not only after deleting or moving a page.
#[test]
fn test_a_content_edit_reaches_the_next_read() {
    let mut doc = WasmPdfDocument::new(two_page_pdf(), None).unwrap();
    assert_eq!(doc.reader().unwrap().get_page_rotation(0).unwrap(), 0);
    doc.set_page_rotation(0, 90).unwrap();
    assert_eq!(
        doc.reader().unwrap().get_page_rotation(0).unwrap(),
        90,
        "the read after a rotation saw the old document"
    );
    doc.set_title("Read back").unwrap();
    assert_eq!(
        doc.reader()
            .unwrap()
            .document_info()
            .unwrap()
            .title
            .as_deref(),
        Some("Read back")
    );
    let reread = reader_bytes_id(&doc);
    doc.reader().unwrap();
    assert_eq!(reader_bytes_id(&doc), reread, "a read with no edit since re-read the document");
}

/// No export takes a class object by value. wasm-bindgen moves such an
/// argument out of JavaScript and frees it: the caller's object is
/// unusable after one call, and a second call passes a null pointer
/// that an optional parameter reads as "not given", so a signature made
/// with the same revocation material twice silently lacks it the second
/// time. Builders take `&mut self` and return a copy, so chaining works
/// and the original object stays usable.
#[test]
fn test_no_export_takes_a_class_object_by_value() {
    let source = include_str!("../wasm.rs");
    let library = &source[..source.find("#[cfg(test)]\n#[path").unwrap()];
    // The classes: each struct whose attributes include `#[wasm_bindgen`.
    let lines: Vec<&str> = library.lines().collect();
    let classes: Vec<String> = lines
        .iter()
        .enumerate()
        .filter_map(|(i, line)| {
            let name = line.strip_prefix("pub struct ")?;
            let attributes = &lines[i.saturating_sub(4)..i];
            attributes
                .iter()
                .any(|a| a.starts_with("#[wasm_bindgen"))
                .then(|| {
                    name.chars()
                        .take_while(|c| c.is_alphanumeric() || *c == '_')
                        .collect()
                })
        })
        .collect();
    assert!(classes.iter().any(|c| c == "WasmOcrEngine"), "the class scan found {classes:?}");
    let mut found = Vec::new();
    let mut rest = library;
    while let Some(at) = rest.find("pub fn ") {
        rest = &rest[at + 7..];
        let name: String = rest
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        let Some(open) = rest.find('(') else { break };
        let mut depth = 0usize;
        let mut close = open;
        for (i, c) in rest[open..].char_indices() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        close = open + i;
                        break;
                    }
                },
                _ => {},
            }
        }
        for param in rest[open + 1..close].split(',').map(str::trim) {
            if param == "self" || param == "mut self" {
                found.push(format!("{name}: self by value"));
                continue;
            }
            let Some((_, ty)) = param.split_once(':') else {
                continue;
            };
            let ty: String = ty.chars().filter(|c| !c.is_whitespace()).collect();
            for class in &classes {
                if ty == *class || ty == format!("Option<{class}>") || ty == format!("Vec<{class}>")
                {
                    found.push(format!("{name}: {ty}"));
                }
            }
        }
    }
    assert!(found.is_empty(), "exports that free the caller's object: {found:?}");
}

/// Every function of this module that can throw names its call first,
/// so each of its errors carries the `op` the binding contract asks for:
/// one without the scope would report whichever call ran before it.
#[test]
fn test_every_throwing_export_names_its_operation() {
    let source = include_str!("../wasm.rs");
    let library = &source[..source.find("#[cfg(test)]\n#[path").unwrap()];
    let lines: Vec<&str> = library.lines().collect();
    let mut missing = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if !line.trim_start().starts_with("pub fn ") {
            continue;
        }
        let mut end = i;
        while !lines[end].trim_end().ends_with('{') && !lines[end].trim_end().ends_with(';') {
            end += 1;
        }
        let signature = lines[i..=end].join(" ");
        let returns = signature.rsplit("->").next().unwrap_or("");
        if returns.contains("Result<")
            && returns.contains("JsValue>")
            && !lines[end + 1]
                .trim_start()
                .starts_with("let _op = op_scope(\"")
        {
            missing.push(line.trim().to_string());
        }
    }
    assert!(missing.is_empty(), "no op_scope: {missing:#?}");
}

#[test]
fn test_editor_lazy_init() {
    let doc = doc_from_text("Hello");
    assert!(!has_editor(&doc));
}

#[test]
fn test_editor_initialized_on_edit() {
    let mut doc = doc_from_text("Hello");
    assert!(!has_editor(&doc));
    doc.set_title("Title").unwrap();
    assert!(has_editor(&doc));
}

// ========================================================================
// Group: Form Field Get/Set Values
// ========================================================================

#[test]
fn test_get_form_field_value_text() {
    let bytes = make_form_pdf();
    let doc = WasmPdfDocument::new(bytes.to_vec(), None).unwrap();
    // get_form_field_value returns JsValue which aborts on non-wasm32,
    // so test the underlying Rust API directly here.
    let mut editor = doc.editor().unwrap();
    let value = editor.get_form_field_value("name");
    assert!(value.is_ok(), "field 'name' should have a value");
}

#[test]
fn test_set_form_field_value_text() {
    let bytes = make_form_pdf();
    let doc = WasmPdfDocument::new(bytes.to_vec(), None).unwrap();
    // set_form_field_value with a string JsValue
    // On native, JsValue operations are stubbed, so we test via the Rust API
    // instead — just verify the method exists and the type signatures match
    let mut editor = doc.editor().unwrap();
    let result = editor.set_form_field_value(
        "name",
        crate::editor::form_fields::FormFieldValue::Text("Bob".to_string()),
    );
    assert!(result.is_ok(), "set_form_field_value should succeed");
}

// ========================================================================
// Group: Image Bytes Extraction (native-safe: no JsValue in happy path)
// ========================================================================

#[test]
fn test_extract_image_bytes_empty_on_text_pdf() {
    // Text-only PDF has no images — should not error
    let doc = doc_from_text("No images here");
    // extract_image_bytes returns JsValue, tested in wasm_bindgen_tests
    // For native, test that the underlying API works
    let images = doc.reader().unwrap().extract_images(0).unwrap();
    assert_eq!(images.len(), 0);
}

// ========================================================================
// Group: Form Flattening
// ========================================================================

#[test]
fn test_flatten_forms() {
    let bytes = make_form_pdf();
    let doc = WasmPdfDocument::new(bytes.to_vec(), None).unwrap();
    let mut editor = doc.editor().unwrap();
    let result = editor.flatten_forms();
    assert!(result.is_ok(), "flatten_forms should succeed");
}

#[test]
fn test_flatten_forms_on_page() {
    let bytes = make_form_pdf();
    let doc = WasmPdfDocument::new(bytes.to_vec(), None).unwrap();
    let mut editor = doc.editor().unwrap();
    let result = editor.flatten_forms_on_page(0);
    assert!(result.is_ok(), "flatten_forms_on_page should succeed");
}

// ========================================================================
// Group: PDF Merging
// ========================================================================

#[test]
fn test_merge_from_bytes() {
    let bytes1 = make_text_pdf("Page 1");
    let bytes2 = make_text_pdf("Page 2");
    let doc = WasmPdfDocument::new(bytes1.to_vec(), None).unwrap();
    let mut editor = doc.editor().unwrap();
    let count = editor.merge_from_bytes(&bytes2).unwrap();
    assert_eq!(count, 1, "should merge 1 page");
}

// ========================================================================
// Group: File Embedding
// ========================================================================

#[test]
fn test_embed_file() {
    let bytes = make_text_pdf("Hello");
    let doc = WasmPdfDocument::new(bytes.to_vec(), None).unwrap();
    let mut editor = doc.editor().unwrap();
    let result = editor.embed_file("readme.txt", b"Hello World".to_vec());
    assert!(result.is_ok(), "embed_file should succeed");
}

// ========================================================================
// Group: Page Labels
// ========================================================================

#[test]
fn test_page_labels_empty() {
    let doc = doc_from_text("Hello");
    let labels =
        crate::extractors::page_labels::PageLabelExtractor::extract(&doc.reader().unwrap());
    // Simple generated PDFs typically have no page labels
    assert!(labels.is_ok());
}

// ========================================================================
// Group: XMP Metadata
// ========================================================================

#[test]
fn test_xmp_metadata_none_for_simple_pdf() {
    let doc = doc_from_text("Hello");
    let metadata = crate::extractors::xmp::XmpExtractor::extract(&doc.reader().unwrap());
    assert!(metadata.is_ok());
    // Simple generated PDFs may or may not have XMP
}

// ========================================================================
// Group: PDF from Images
// ========================================================================

#[test]
fn test_from_image_bytes() {
    // WasmPdf::from_image_bytes uses JsValue in error path, so test the
    // underlying Rust API directly on non-wasm32 targets.
    use crate::api::Pdf;
    let jpeg_data = create_minimal_jpeg();
    let result = Pdf::from_image_bytes(&jpeg_data);
    assert!(result.is_ok(), "Pdf::from_image_bytes should succeed: {:?}", result.err());
    let pdf = result.unwrap();
    assert!(!pdf.into_bytes().is_empty());
}

/// Create a minimal valid 1x1 white JPEG image (known-good bytes).
fn create_minimal_jpeg() -> Vec<u8> {
    vec![
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00,
        0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x08, 0x06, 0x06, 0x07, 0x06,
        0x05, 0x08, 0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D, 0x0C, 0x0B, 0x0B,
        0x0C, 0x19, 0x12, 0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F, 0x1E, 0x1D, 0x1A, 0x1C, 0x1C, 0x20,
        0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C, 0x23, 0x1C, 0x1C, 0x28, 0x37, 0x29, 0x2C, 0x30, 0x31,
        0x34, 0x34, 0x34, 0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32, 0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF,
        0xC0, 0x00, 0x0B, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x11, 0x00, 0xFF, 0xC4, 0x00,
        0x1F, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
        0xFF, 0xC4, 0x00, 0xB5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05,
        0x04, 0x04, 0x00, 0x00, 0x01, 0x7D, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
        0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
        0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A,
        0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37,
        0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56,
        0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75,
        0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93,
        0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9,
        0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6,
        0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
        0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7,
        0xF8, 0xF9, 0xFA, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0xFB, 0xD5,
        0xDB, 0x20, 0xA8, 0xF9, 0xFF, 0xD9,
    ]
}

// ========================================================================
// Tests for new binding methods (v0.3.18)
// ========================================================================

// Builds or reads a `JsValue`, which only exists on wasm32.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_validate_pdf_a() {
    let doc = doc_from_text("Hello World");
    let result = doc.validate_pdf_a("1b");
    assert!(result.is_ok());
}

// Builds or reads a `JsValue`, which only exists on wasm32.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_validate_pdf_a_invalid_level() {
    let doc = doc_from_text("Hello");
    let result = doc.validate_pdf_a("invalid");
    assert!(result.is_err());
}

#[test]
fn test_delete_page() {
    // Create a 2-page PDF
    let bytes = make_markdown_pdf("# Page 1\n\n---\n\n# Page 2");
    let mut doc = WasmPdfDocument::new(bytes.to_vec(), None).unwrap();
    let initial_count = doc.page_count().unwrap();
    if initial_count >= 2 {
        assert!(doc.delete_page(0).is_ok());
    }
}

/// The panic hook is installed by the module's start function, not by
/// one constructor, so a free function's panic reports its message too.
/// Installing it twice is harmless, and on a native target a panic
/// still unwinds.
#[test]
fn test_panic_hook_installs_at_module_start() {
    install_panic_hook();
    install_panic_hook();
    assert!(std::panic::catch_unwind(|| panic!("contained")).is_err());
}

/// A merge is a structural page edit: reads after it must see the
/// merged pages, as they do after a page delete or move.
#[test]
fn test_page_count_follows_merged_pages() {
    let mut doc = doc_from_text("First");
    let other = make_text_pdf("Second");
    let merged = doc.merge_from(&other).unwrap();
    assert_eq!(merged, 1);
    assert_eq!(doc.page_count().unwrap(), 2);
    let text = doc.reader().unwrap().extract_text(1).unwrap();
    assert!(text.contains("Second"), "page 2 text: {text:?}");
}

#[test]
fn test_extract_pages() {
    let mut doc = doc_from_text("Extract me");
    let result = doc.extract_pages(vec![0]);
    assert!(result.is_ok());
    let bytes = result.unwrap();
    assert!(!bytes.is_empty());
    // Verify the extracted PDF is valid
    let extracted = WasmPdfDocument::new(bytes.to_vec(), None);
    assert!(extracted.is_ok());
}

// ========================================================================
// Group: v0.3.39 DocumentBuilder — tables + primitives (step 6b)
// ========================================================================

#[test]
fn test_measure_nonzero_for_nonempty_text() {
    let mut b = WasmDocumentBuilder::new();
    let mut p = b.a4_page().unwrap();
    p.font("Helvetica".to_string(), 12.0).unwrap();
    let w = p.measure("Hello");
    assert!(w > 0.0, "measure should return a positive width, got {w}");
}

#[test]
fn test_measure_zero_for_empty_text() {
    let b = WasmDocumentBuilder::new();
    let p = WasmFluentPageBuilder::new_with_size(crate::writer::PageSize::A4);
    let _ = b; // silence unused
    assert_eq!(p.measure(""), 0.0, "empty string should measure 0");
}

#[test]
fn test_remaining_space_starts_at_page_height_minus_top_minus_bottom_margin() {
    let p = WasmFluentPageBuilder::new_with_size(crate::writer::PageSize::Letter);
    // Letter is 612 x 792. Top margin 72, bottom margin 72 → remaining = 792 - 72 - 72 = 648.
    assert!((p.remaining_space() - 648.0).abs() < 0.01);
}

#[test]
fn test_remaining_space_after_at() {
    let mut p = WasmFluentPageBuilder::new_with_size(crate::writer::PageSize::Letter);
    p.at(72.0, 500.0).unwrap();
    // cursor_y = 500, bottom margin = 72 → 428.
    assert!((p.remaining_space() - 428.0).abs() < 0.01);
}

#[test]
fn test_remaining_space_clamped_at_zero() {
    let mut p = WasmFluentPageBuilder::new_with_size(crate::writer::PageSize::Letter);
    p.at(72.0, 50.0).unwrap(); // below bottom margin
    assert_eq!(p.remaining_space(), 0.0);
}

#[test]
fn test_new_page_same_size_resets_cursor() {
    let mut p = WasmFluentPageBuilder::new_with_size(crate::writer::PageSize::Letter);
    p.at(72.0, 100.0).unwrap();
    p.new_page_same_size().unwrap();
    // Should reset to height - 72 = 720.
    assert!((p.remaining_space() - 648.0).abs() < 0.01);
}

#[test]
fn test_text_in_rect_round_trips_through_builder() {
    let mut b = WasmDocumentBuilder::new();
    let mut p = b.letter_page().unwrap();
    p.font("Helvetica".to_string(), 10.0).unwrap();
    p.text_in_rect(72.0, 720.0, 200.0, 100.0, "wrap me".to_string(), 1)
        .unwrap();
    p.done(&mut b).unwrap();
    let bytes = b.build().unwrap();
    assert!(bytes.starts_with(b"%PDF-"));
}

#[test]
fn test_stroke_rect_and_stroke_line_commit() {
    let mut b = WasmDocumentBuilder::new();
    let mut p = b.letter_page().unwrap();
    p.stroke_rect(50.0, 50.0, 200.0, 100.0, 2.0, 0.5, 0.5, 0.5)
        .unwrap();
    p.stroke_line(50.0, 50.0, 250.0, 50.0, 1.0, 0.2, 0.2, 0.2)
        .unwrap();
    p.done(&mut b).unwrap();
    let bytes = b.build().unwrap();
    assert!(bytes.starts_with(b"%PDF-"));
}

#[test]
fn test_stroke_rect_dashed_and_stroke_line_dashed_commit() {
    let mut b = WasmDocumentBuilder::new();
    let mut p = b.letter_page().unwrap();
    p.stroke_rect_dashed(50.0, 50.0, 200.0, 100.0, 2.0, 0.0, 0.0, 0.8, vec![3.0, 2.0], 0.0)
        .unwrap();
    p.stroke_line_dashed(50.0, 50.0, 250.0, 50.0, 1.0, 0.8, 0.0, 0.0, vec![5.0, 3.0], 1.0)
        .unwrap();
    p.done(&mut b).unwrap();
    let bytes = b.build().unwrap();
    assert!(bytes.starts_with(b"%PDF-"));
    // Dash operator must be present
    assert!(bytes.windows(3).any(|w| w == b" d\n") || bytes.windows(3).any(|w| w == b" d "));
}

#[test]
fn test_buffered_table_replays_to_rust_table() {
    // Exercise the native path: construct a WasmPageOp::BufferedTable
    // directly and commit through commit_page to prove the replay logic
    // is wired. Skips the JsValue deserialisation that requires wasm32.
    let mut b = WasmDocumentBuilder::new();
    let mut p = b.letter_page().unwrap();
    p.font("Helvetica".to_string(), 10.0).unwrap();
    p.at(72.0, 720.0).unwrap();
    p.ops.borrow_mut().push(WasmPageOp::BufferedTable {
        columns: vec![
            ("SKU".into(), Some(100.0), WasmAlign::Left),
            ("Qty".into(), Some(60.0), WasmAlign::Right),
        ],
        rows: vec![
            vec!["A-1".into(), "12".into()],
            vec!["B-2".into(), "3".into()],
        ],
        has_header: true,
    });
    p.done(&mut b).unwrap();
    let bytes = b.build().unwrap();
    assert!(bytes.starts_with(b"%PDF-"));
    assert!(bytes.len() > 512, "table should produce a meaningful PDF");
}

#[test]
fn test_streaming_table_block_replays_rows_to_rust_streaming_table() {
    let mut b = WasmDocumentBuilder::new();
    let mut p = b.letter_page().unwrap();
    p.font("Helvetica".to_string(), 10.0).unwrap();
    p.at(72.0, 720.0).unwrap();
    p.ops.borrow_mut().push(WasmPageOp::StreamingTableBlock {
        config_columns: vec![
            ("SKU".into(), 72.0, WasmAlign::Left),
            ("Item".into(), 200.0, WasmAlign::Left),
            ("Qty".into(), 48.0, WasmAlign::Right),
        ],
        repeat_header: true,
        rows: (0..5)
            .map(|i| {
                vec![
                    (format!("A-{i}"), 1usize),
                    ("Widget".into(), 1),
                    ((i * 10).to_string(), 1),
                ]
            })
            .collect(),
        mode: "fixed".to_string(),
        sample_rows: 50,
        min_col_width_pt: 20.0,
        max_col_width_pt: 400.0,
        max_rowspan: 1,
    });
    p.done(&mut b).unwrap();
    let bytes = b.build().unwrap();
    assert!(bytes.starts_with(b"%PDF-"));

    // Round-trip: re-open and extract text; at minimum the headers
    // should be present in the content stream.
    let mut doc = WasmPdfDocument::new(bytes.to_vec(), None).unwrap();
    let text = doc.extract_all_text().unwrap();
    assert!(
        text.contains("SKU") || text.contains("Item") || text.contains("Qty"),
        "streaming-table output should contain at least one header cell, got: {text:?}",
    );
}

#[test]
fn test_streaming_table_bounded_batch_accumulates_and_flushes() {
    // Verify that push_row auto-flushes when batch_size is reached and that
    // the resulting PDF contains all rows regardless of batching.
    let mut b = WasmDocumentBuilder::new();
    let mut p = b.letter_page().unwrap();
    p.font("Helvetica".to_string(), 9.0).unwrap();
    p.at(72.0, 720.0).unwrap();

    let mut st = WasmStreamingTable {
        columns: vec![
            ("ID".into(), 60.0, WasmAlign::Left),
            ("Value".into(), 120.0, WasmAlign::Left),
        ],
        repeat_header: false,
        current_batch: Vec::new(),
        completed_batches: Vec::new(),
        finished: false,
        mode: "fixed".into(),
        sample_rows: 50,
        min_col_width_pt: 20.0,
        max_col_width_pt: 400.0,
        max_rowspan: 1,
        batch_size: 3,
        page_ops: std::rc::Rc::clone(&p.ops),
    };

    // Push 7 rows with batch_size=3: expect 2 full batches + 1 partial.
    for i in 0..7usize {
        st.push_row(vec![i.to_string(), format!("row-{i}")])
            .unwrap();
    }
    assert_eq!(st.batch_count(), 2, "expected 2 completed batches");
    assert_eq!(st.pending_row_count(), 1, "expected 1 pending row");

    st.finish().unwrap();
    p.done(&mut b).unwrap();
    let bytes = b.build().unwrap();
    assert!(bytes.starts_with(b"%PDF-"));

    // Re-open and verify row content survived.
    let mut doc = WasmPdfDocument::new(bytes.to_vec(), None).unwrap();
    let text = doc.extract_all_text().unwrap();
    assert!(text.contains("row-0"), "first row missing");
    assert!(text.contains("row-6"), "last row missing");
}

#[test]
fn test_align_enum_discriminants() {
    assert_eq!(WasmAlign::Left as i32, 0);
    assert_eq!(WasmAlign::Center as i32, 1);
    assert_eq!(WasmAlign::Right as i32, 2);
    assert_eq!(WasmAlign::from_i32(0), WasmAlign::Left);
    assert_eq!(WasmAlign::from_i32(1), WasmAlign::Center);
    assert_eq!(WasmAlign::from_i32(2), WasmAlign::Right);
    // Out-of-range falls back to Left.
    assert_eq!(WasmAlign::from_i32(99), WasmAlign::Left);
}

// WasmDocumentBuilder.to_bytes_encrypted keeps the embedded font.
// Builds or reads a `JsValue`, which only exists on wasm32.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_to_bytes_encrypted_embedded_font_content_preserved() {
    // Embedded, as a wasm32 test cannot read the file system.
    let font_bytes = include_bytes!("../../tests/fixtures/fonts/DejaVuSans.ttf").to_vec();
    let mut font = WasmEmbeddedFont::from_bytes(&font_bytes, None).unwrap();

    let mut builder = WasmDocumentBuilder::new();
    builder
        .register_embedded_font("DejaVu".to_string(), &mut font)
        .unwrap();
    let mut page = builder.a4_page().unwrap();
    page.font("DejaVu".to_string(), 12.0).unwrap();
    page.at(72.0, 720.0).unwrap();
    page.text("Hello embedded font".to_string()).unwrap();
    page.done(&mut builder).unwrap();

    let bytes = builder.to_bytes_encrypted("u", "o").unwrap();
    // The font program's stream is encrypted, but its descriptor's keys
    // are not: the embedded font is present when `/FontFile2` is.
    let has = |key: &[u8]| bytes.windows(key.len()).any(|w| w == key);
    assert!(
        has(b"/FontFile2"),
        "the encrypted document embeds its font program ({} B)",
        bytes.len()
    );
    let has_encrypt = bytes.windows(8).any(|w| w == b"/Encrypt");
    assert!(has_encrypt, "encrypted PDF must contain /Encrypt");
}

// ========================================================================
// Group: saveWithOptions
// ========================================================================

#[test]
fn test_save_with_options_compress_true() {
    let mut doc = doc_from_text("Compress test");
    let bytes = doc
        .save_with_options_js(Some(true), None, None, None)
        .unwrap();
    assert!(bytes.starts_with(b"%PDF"));
    assert!(!bytes.is_empty());
}

#[test]
fn test_save_with_options_compress_false() {
    let mut doc = doc_from_text("No compress test");
    let bytes = doc
        .save_with_options_js(Some(false), None, None, None)
        .unwrap();
    assert!(bytes.starts_with(b"%PDF"));
}

#[test]
fn test_save_with_options_gc_true() {
    let mut doc = doc_from_text("GC test");
    let bytes = doc
        .save_with_options_js(None, Some(true), None, None)
        .unwrap();
    assert!(bytes.starts_with(b"%PDF"));
}

#[test]
fn test_save_with_options_gc_false() {
    let mut doc = doc_from_text("No GC test");
    let bytes = doc
        .save_with_options_js(None, Some(false), None, None)
        .unwrap();
    assert!(bytes.starts_with(b"%PDF"));
}

#[test]
fn test_save_with_options_all_defaults() {
    let mut doc = doc_from_text("All defaults");
    let bytes = doc.save_with_options_js(None, None, None, None).unwrap();
    assert!(bytes.starts_with(b"%PDF"));
}

#[test]
fn test_save_with_options_compress_smaller_or_equal() {
    let mut doc1 = doc_from_text("Compress size comparison test for WASM");
    let mut doc2 = doc_from_text("Compress size comparison test for WASM");
    let uncompressed = doc1
        .save_with_options_js(Some(false), Some(false), None, None)
        .unwrap();
    let compressed = doc2
        .save_with_options_js(Some(true), Some(false), None, None)
        .unwrap();
    assert!(
        compressed.len() <= uncompressed.len(),
        "compressed ({}) should be <= uncompressed ({})",
        compressed.len(),
        uncompressed.len()
    );
}

#[test]
fn test_save_with_options_round_trips() {
    let mut doc = doc_from_text("Round-trip via saveWithOptions");
    let bytes = doc
        .save_with_options_js(Some(true), Some(true), Some(false), None)
        .unwrap();
    // Load the saved bytes back into a new document
    let mut doc2 = WasmPdfDocument::new(bytes.to_vec(), None).unwrap();
    let pages = doc2.page_count().unwrap();
    assert!(pages >= 1);
}

#[test]
fn test_save_with_options_object_streams_is_reachable() {
    let mut doc = doc_from_text("Layouts via saveWithOptions");
    let packed = doc
        .save_with_options_js(None, None, None, Some(true))
        .unwrap();
    assert!(packed.windows(7).any(|w| w == b"/ObjStm"));
    assert!(WasmPdfDocument::new(packed.to_vec(), None).is_ok());
}

#[test]
fn test_save_with_options_linearize_is_reachable() {
    let mut doc = doc_from_text("Layouts via saveWithOptions");
    let linear = doc
        .save_with_options_js(None, None, Some(true), None)
        .unwrap();
    assert!(linear[..linear.len().min(1024)]
        .windows(13)
        .any(|w| w == b"/Linearized 1"));
}

// The refusal is a JS error, which only a wasm32 runtime can make.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_save_with_options_refuses_linearize_with_object_streams() {
    let mut doc = doc_from_text("Layouts via saveWithOptions");
    assert!(doc
        .save_with_options_js(None, None, Some(true), Some(true))
        .is_err());
}

/// `eraseHeader`, `eraseFooter`, `eraseArtifacts` and the `remove*`
/// calls marked their regions on the reader only; `saveToBytes` writes
/// through the editor, which never saw them, so the saved document came
/// out unchanged. Only `eraseRegion` reached the editor.
#[test]
fn test_erase_header_reaches_save_to_bytes() {
    let text = "QUARTERLY REPORT HEADER\n\n\n\n\n\nBody text of the page";
    let mut plain = doc_from_text(text);
    let unchanged = plain.save_to_bytes().unwrap();
    let mut doc = doc_from_text(text);
    doc.erase_header(0).unwrap();
    let erased = doc.save_to_bytes().unwrap();
    assert_ne!(erased, unchanged, "the header erasure never reached the saved file");
}

/// A checkbox whose appearances are named `/1` and `/Off`: setting it writes
/// the names it has, not `/Yes` (ISO 32000-1:2008 §12.7.4.2.3).
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn test_a_checkbox_is_set_to_its_own_on_state() {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>",
        "<< /Type /Annot /Subtype /Widget /FT /Btn /T (box) /V /Off /AS /Off \
         /Rect [20 20 32 32] /P 3 0 R /AP << /N << /1 5 0 R /Off 5 0 R >> >> >>",
        "<< /Type /XObject /Subtype /Form /BBox [0 0 12 12] /Length 0 >>\nstream\n\nendstream",
    ];
    let mut pdf = "%PDF-1.4\n".to_string();
    let mut offsets = Vec::new();
    for (i, object) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf += &format!("{} 0 obj\n{object}\nendobj\n", i + 1);
    }
    let xref = pdf.len();
    pdf += "xref\n0 6\n0000000000 65535 f \n";
    for offset in offsets {
        pdf += &format!("{offset:010} 00000 n \n");
    }
    pdf += &format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n");

    let state = |value: JsValue| {
        let mut doc = WasmPdfDocument::new(pdf.clone().into_bytes(), None).unwrap();
        doc.set_form_field_value("box", value).unwrap();
        let saved = crate::PdfDocument::from_bytes(doc.save_to_bytes().unwrap().to_vec()).unwrap();
        let widget = saved
            .load_object(crate::object::ObjectRef::new(4, 0))
            .unwrap();
        let widget = widget.as_dict().unwrap();
        ["V", "AS"].map(|key| {
            widget
                .get(key)
                .and_then(|v| v.as_name())
                .map(str::to_string)
        })
    };
    let on = Some("1".to_string());
    let off = Some("Off".to_string());
    assert_eq!(state(JsValue::TRUE), [on.clone(), on.clone()]);
    assert_eq!(state(JsValue::from_str("1")), [on.clone(), on]);
    assert_eq!(state(JsValue::FALSE), [off.clone(), off]);
}

/// Edits leave the reader to be read again once, by the next read, however
/// many there were: an edit that read the document again itself would make
/// merging many files cost the square of their number.
#[test]
fn test_edits_are_read_again_once_by_the_next_read() {
    let mut doc = doc_from_text("first");
    let source = make_text_pdf("merged");
    let generation_read = |doc: &WasmPdfDocument| doc.state.seen_generation.get();
    doc.reader().unwrap().extract_text(0).unwrap();
    let before = generation_read(&doc);
    for _ in 0..3 {
        assert_eq!(doc.merge_from(&source).unwrap(), 1);
        assert_eq!(generation_read(&doc), before);
    }
    assert_eq!(doc.reader().unwrap().extract_text(3).unwrap().trim(), "merged");
    let after = generation_read(&doc);
    assert_ne!(after, before);
    doc.reader().unwrap().extract_text(1).unwrap();
    assert_eq!(generation_read(&doc), after);
}
