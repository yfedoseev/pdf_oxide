//! An indirect object's header is read as tokens: two integers and the
//! keyword `obj`, with white space and comments between them.
//!
//! ISO 32000-1:2008 §7.3.10: "The definition of an indirect object in a PDF
//! file shall consist of its object number and generation number (separated
//! by white space), followed by the value of the object bracketed between the
//! keywords obj and endobj." An end-of-line marker is white space (§7.2.2),
//! so a header may run over several lines, and §7.2.3 makes a comment
//! equivalent to white space: "Comments ... shall be treated as a single
//! white-space character." Each fixture puts object 5, a small dictionary,
//! behind a header of one of these shapes, and reads it through the xref.

use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::PdfDocument;

/// A one-page document whose object 5 is written as `obj5` verbatim, with
/// the xref pointing at its first byte.
/// `before_trailer` goes between the xref table and the `trailer` keyword.
fn document_with_object_5(obj5: &[u8], before_trailer: &[u8]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n".to_vec();
    let mut offsets = Vec::new();
    let mut push = |pdf: &mut Vec<u8>, bytes: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(bytes);
    };
    push(&mut pdf, b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R /Extra 5 0 R >>\nendobj\n");
    push(&mut pdf, b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    push(
        &mut pdf,
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>\nendobj\n",
    );
    let content = b"BT /F1 12 Tf 72 720 Td (Sample) Tj ET";
    let mut stream = format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(content);
    stream.extend_from_slice(b"\nendstream\nendobj\n");
    push(&mut pdf, &stream);
    push(&mut pdf, obj5);

    let xref_at = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(before_trailer);
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// Object 5 must come back as the dictionary `<< /N 42 >>`, and the page
/// must still read.
fn assert_object_5_reads(pdf: Vec<u8>, shape: &str) {
    let doc = PdfDocument::from_bytes(pdf).unwrap_or_else(|e| panic!("{shape}: open: {e}"));
    let obj = doc
        .load_object(ObjectRef::new(5, 0))
        .unwrap_or_else(|e| panic!("{shape}: load object 5: {e}"));
    let n = match &obj {
        Object::Dictionary(d) => d.get("N").and_then(Object::as_integer),
        _ => None,
    };
    assert_eq!(n, Some(42), "{shape}: object 5 read as {obj:?}");
    assert_eq!(doc.page_count().unwrap(), 1, "{shape}: page count");
}

#[test]
fn test_obj_inside_a_comment_is_not_the_keyword() {
    let obj5 = b"5 0 % obj\nobj\n<< /N 42 >>\nendobj\n";
    assert_object_5_reads(document_with_object_5(obj5, b""), "comment holding obj");
}

#[test]
fn test_invalid_utf8_in_a_comment_before_a_wrapped_obj_keyword() {
    let obj5 = b"5 0 % \xff\xfe objective\nobj << /N 42 >>\nendobj\n";
    assert_object_5_reads(document_with_object_5(obj5, b""), "invalid UTF-8 comment");
}

#[test]
fn test_multibyte_text_in_a_comment_before_a_wrapped_obj_keyword() {
    let obj5 = "5 0 % \u{e9}t\u{e9} \u{65e5}\u{672c}\nobj\n<< /N 42 >>\nendobj\n";
    assert_object_5_reads(document_with_object_5(obj5.as_bytes(), b""), "multibyte comment");
}

#[test]
fn test_header_wrapped_over_two_to_five_lines_keeps_the_value_on_the_obj_line() {
    let shapes: [&[u8]; 4] = [
        b"5 0\nobj << /N 42 >>\nendobj\n",
        b"5\n0\nobj << /N 42 >>\nendobj\n",
        b"5\n0\n\nobj << /N 42 >>\nendobj\n",
        b"5\n\n0\n\nobj << /N 42 >>\nendobj\n",
    ];
    for (i, obj5) in shapes.iter().enumerate() {
        let lines = i + 2;
        assert_object_5_reads(document_with_object_5(obj5, b""), &format!("{lines} lines"));
    }
}

#[test]
fn test_header_wrapped_with_the_value_on_its_own_line() {
    let obj5 = b"5\r\n0\r\nobj\r\n<< /N 42 >>\r\nendobj\r\n";
    assert_object_5_reads(document_with_object_5(obj5, b""), "CRLF-wrapped header");
}

#[test]
fn test_obj_keyword_glued_to_the_generation_and_the_value() {
    let obj5 = b"5 0obj<< /N 42 >>endobj\n";
    assert_object_5_reads(document_with_object_5(obj5, b""), "glued keyword");
}

#[test]
fn test_endobj_of_the_previous_object_before_the_header_is_skipped() {
    // The xref points seven bytes early, at the previous object's `endobj`.
    let obj5 = b"5 0 obj\n<< /N 42 >>\nendobj\n";
    let mut pdf = document_with_object_5(obj5, b"");
    // Re-point the xref entry for object 5 at the `endobj` before it.
    let at = pdf.windows(8).rposition(|w| w == b"5 0 obj\n").unwrap();
    let entry = format!("{at:010} 00000 n \n");
    let earlier = format!("{:010} 00000 n \n", at - 7);
    let xref = pdf.windows(6).position(|w| w == b"\nxref\n").unwrap();
    let pos = xref
        + pdf[xref..]
            .windows(entry.len())
            .position(|w| w == entry.as_bytes())
            .unwrap();
    pdf[pos..pos + entry.len()].copy_from_slice(earlier.as_bytes());
    assert_object_5_reads(pdf, "xref on the previous endobj");
}

#[test]
fn test_trailer_after_invalid_utf8_bytes_is_found_at_its_byte_offset() {
    let obj5 = b"5 0 obj\n<< /N 42 >>\nendobj\n";
    let junk = b"% \xff\xfe\xfd\xfc\xfb\xfa\xf9\xf8 \xc3\x28\n";
    assert_object_5_reads(document_with_object_5(obj5, junk), "invalid bytes before trailer");
}

#[test]
fn test_zeroed_xref_offsets_do_not_read_every_object_as_the_first() {
    // Every xref offset is 0: at byte 0 the `%PDF` comment is white space
    // and the first header names object 1. Each other object must be found
    // by its own header, not taken to be object 1.
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let objs: [&[u8]; 5] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] \
          /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length 37 >>\nstream\nBT /F1 24 Tf 20 100 Td (Sample) Tj ET\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ];
    for (i, body) in objs.iter().enumerate() {
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref_at = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for _ in 0..5 {
        pdf.extend_from_slice(b"0000000000 00000 n \n");
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n").as_bytes(),
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let pages = doc.load_object(ObjectRef::new(2, 0)).unwrap();
    let kind = pages
        .as_dict()
        .and_then(|d| d.get("Type"))
        .and_then(Object::as_name);
    assert_eq!(kind, Some("Pages"), "object 2 read as {pages:?}");
    assert_eq!(doc.page_count().unwrap(), 1);
    assert!(doc.extract_text(0).unwrap().contains("Sample"));
}

#[test]
fn test_object_whose_xref_offset_is_zero_is_found_by_its_header() {
    // Object 5's xref offset is 0, the `%PDF-` line: not a header, so the
    // object is found where its own header is.
    let obj5 = b"5 0 obj\n<< /N 42 >>\nendobj\n";
    let mut pdf = document_with_object_5(obj5, b"");
    let at = pdf.windows(8).rposition(|w| w == b"5 0 obj\n").unwrap();
    let entry = format!("{at:010} 00000 n \n");
    let xref = pdf.windows(6).position(|w| w == b"\nxref\n").unwrap();
    let pos = xref
        + pdf[xref..]
            .windows(entry.len())
            .position(|w| w == entry.as_bytes())
            .unwrap();
    pdf[pos..pos + 10].copy_from_slice(b"0000000000");
    assert_object_5_reads(pdf, "zeroed xref offset");
}
