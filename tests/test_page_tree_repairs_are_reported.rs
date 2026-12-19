//! Page tree repairs, and spans of a locked document, are reported.
//!
//! ISO 32000-1 §7.7.3: a page tree node's /Kids shall be an array and every
//! node shall carry /Type. A bare /Kids reference is read as a one-element
//! array and a node without /Type is classified by its shape; both repairs
//! were made without a word, where comparable repairs are reported. And span
//! extraction of a document that could not be decrypted returned nothing with
//! only a log line, where the text paths report it (§7.6).

use pdf_oxide::PdfDocument;

/// A two-page document whose root page tree node is written `root`.
fn tree(root: &str, page_type: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        root.to_string(),
        "<< /Type /Pages /Parent 2 0 R /Kids [4 0 R 5 0 R] /Count 2 >>".to_string(),
        format!("<< {page_type} /Parent 3 0 R /MediaBox [0 0 100 100] >>"),
        format!("<< {page_type} /Parent 3 0 R /MediaBox [0 0 100 100] >>"),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

fn repairs(doc: &PdfDocument) -> Vec<String> {
    doc.structured_warnings()
        .into_iter()
        .filter(|w| w.spec_section == Some("7.7.3"))
        .map(|w| w.message)
        .collect()
}

#[test]
fn test_a_bare_kids_reference_is_read_and_reported() {
    let doc =
        PdfDocument::from_bytes(tree("<< /Type /Pages /Kids 3 0 R /Count 2 >>", "/Type /Page"))
            .unwrap();
    assert_eq!(doc.page_count().unwrap(), 2);
    doc.get_page(1).unwrap();
    let r = repairs(&doc);
    assert_eq!(r.len(), 1, "reported once: {r:?}");
    assert!(r[0].contains("/Kids"), "{r:?}");
}

#[test]
fn test_a_node_without_type_is_read_and_reported() {
    let doc =
        PdfDocument::from_bytes(tree("<< /Type /Pages /Kids [3 0 R] /Count 2 >>", "")).unwrap();
    assert_eq!(doc.page_count().unwrap(), 2);
    doc.get_page(0).unwrap();
    doc.get_page(1).unwrap();
    let r = repairs(&doc);
    assert_eq!(r.len(), 1, "reported once: {r:?}");
    assert!(r[0].contains("/Type"), "{r:?}");
}

/// **The control.** A well-formed tree reports nothing.
#[test]
fn test_a_well_formed_tree_reports_nothing() {
    let doc =
        PdfDocument::from_bytes(tree("<< /Type /Pages /Kids [3 0 R] /Count 2 >>", "/Type /Page"))
            .unwrap();
    doc.get_page(1).unwrap();
    assert!(repairs(&doc).is_empty(), "{:?}", repairs(&doc));
}

fn certificate_encrypted() -> Vec<u8> {
    // Content that is not a valid Flate stream in the clear, as encrypted
    // content is not.
    let junk: &[u8] = b"\x8a\x13\xf0\x5c\x99\x01\xde\xad\xbe\xef\x42\x17\x00\x77\x31\xc4";
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let mut push = |pdf: &mut Vec<u8>, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    push(&mut pdf, b"<< /Type /Catalog /Pages 2 0 R >>");
    push(&mut pdf, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    push(
        &mut pdf,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    let mut stream =
        format!("<< /Length {} /Filter /FlateDecode >>\nstream\n", junk.len()).into_bytes();
    stream.extend_from_slice(junk);
    stream.extend_from_slice(b"\nendstream");
    push(&mut pdf, &stream);
    push(
        &mut pdf,
        b"<< /Filter /Adobe.PubSec /SubFilter /adbe.pkcs7.s5 /V 5 /R 131105 \
          /CF << /DefaultCryptFilter << /CFM /AESV3 /Length 256 /Recipients [<3082>] >> >> \
          /StmF /DefaultCryptFilter /StrF /DefaultCryptFilter >>",
    );
    let xref = pdf.len();
    let n = offsets.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {n} /Root 1 0 R /Encrypt 5 0 R \
             /ID [<B8A4D39C60B593488AE32700C9693B04><5A27B2A086D89442AA12BA186134A7AA>] >>\n\
             startxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_spans_of_a_locked_document_are_refused_with_the_reason() {
    let doc = PdfDocument::from_bytes(certificate_encrypted()).expect("opens");
    let err = doc
        .extract_spans(0)
        .expect_err("a locked document's spans are an error, not an empty page");
    assert!(err.to_string().contains("certificate"), "{err}");
}
