//! An outline item's appearance, open state and structure element are read,
//! and the C ABI's outline JSON is valid for any title.
//!
//! Table 153: /C is the item's colour, /F its style (1 italic, 2 bold),
//! /Count its open state (positive: open, negative: closed) and descendant
//! count, and /SE the structure element it goes to. Only the title,
//! destination and children were read. The C ABI built its JSON by hand and
//! escaped only quotes, so a title with a backslash or a control character
//! gave invalid JSON.

use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Outlines 4 0 R /StructTreeRoot 7 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>",
        "<< /Type /Outlines /First 5 0 R /Last 5 0 R /Count 2 >>",
        "<< /Title (C:\\\\dir \"q\"\\n) /Parent 4 0 R /Dest [3 0 R /Fit] /C [1 0 0] /F 3 \
         /Count -1 /First 6 0 R /Last 6 0 R /SE 8 0 R >>",
        "<< /Title (child) /Parent 5 0 R /Dest [3 0 R /Fit] >>",
        "<< /Type /StructTreeRoot /K 8 0 R >>",
        "<< /Type /StructElem /S /H1 /P 7 0 R >>",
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
fn test_an_outline_items_attributes_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let outline = doc.get_outline().unwrap().expect("an outline");
    let item = &outline[0];
    assert_eq!(item.title, "C:\\dir \"q\"\n");
    assert_eq!(item.color, Some([1.0, 0.0, 0.0]));
    assert!(item.italic && item.bold);
    assert_eq!(item.count, Some(-1));
    assert!(!item.is_open, "a negative /Count is closed");
    let se = item.structure_element.expect("/SE");
    assert_eq!((se.id, se.gen), (8, 0));

    let child = &item.children[0];
    assert_eq!(child.color, None, "no /C: black, stated as absent");
    assert!(!child.italic && !child.bold);
    assert_eq!(child.count, None);
    assert_eq!(child.structure_element, None);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_the_c_abi_outline_json_is_valid_for_any_title() {
    use pdf_oxide::ffi::{free_string, pdf_document_get_outline};
    let doc = {
        let bytes = pdf();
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
    let ptr = pdf_document_get_outline(doc, &mut code);
    assert_eq!(code, 0);
    let json = unsafe { std::ffi::CStr::from_ptr(ptr) }
        .to_str()
        .unwrap()
        .to_string();
    free_string(ptr);
    pdf_oxide::ffi::pdf_document_free(doc);

    let parsed: serde_json::Value =
        serde_json::from_str(&json).unwrap_or_else(|e| panic!("invalid JSON ({e}): {json}"));
    assert_eq!(parsed[0]["title"], "C:\\dir \"q\"\n");
    assert_eq!(parsed[0]["children"][0]["title"], "child");
}
