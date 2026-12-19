//! A metadata edit reaches the XMP packet and the modification date.
//!
//! ISO 32000-1 §14.3.2: when a document has both a document information
//! dictionary and catalog XMP metadata, a reader uses the one modified most
//! recently. Setting the title rewrote `/Info` only, leaving `/ModDate` and
//! the XMP packet as they were, so the XMP's old title stayed the one a
//! reader shows, and `effective_metadata` returned it too.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// `/Info` and an XMP packet, both titled `Old` and dated 2020; the packet
/// also carries a PDF/A identification that must survive.
fn pdf() -> Vec<u8> {
    let xmp = r#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/"
  xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:pdfaid="http://www.aiim.org/pdfa/ns/id/"
  xmp:ModifyDate="2020-01-01T00:00:00Z" xmp:MetadataDate="2020-01-01T00:00:00Z">
<dc:title><rdf:Alt><rdf:li xml:lang="x-default">Old</rdf:li></rdf:Alt></dc:title>
<pdfaid:part>2</pdfaid:part>
</rdf:Description>
</rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"#;
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Metadata 4 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] >>".to_string(),
        format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{xmp}\nendstream",
            xmp.len()
        ),
        "<< /Title (Old) /ModDate (D:20200101000000Z) >>".to_string(),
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
        format!("trailer\n<< /Size {n} /Root 1 0 R /Info 5 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

fn retitled() -> PdfDocument {
    let mut editor = DocumentEditor::from_bytes(pdf()).unwrap();
    editor.set_title("New & improved");
    PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap()
}

#[test]
fn test_effective_title_is_the_edited_one() {
    let doc = retitled();
    let meta = doc.effective_metadata().unwrap();
    assert_eq!(meta.title.as_deref(), Some("New & improved"));
}

#[test]
fn test_xmp_packet_carries_the_edit_and_keeps_the_rest() {
    let doc = retitled();
    let catalog = doc.catalog().unwrap();
    let r = catalog
        .as_dict()
        .unwrap()
        .get("Metadata")
        .unwrap()
        .as_reference()
        .unwrap();
    let xml = String::from_utf8(doc.load_object(r).unwrap().decode_stream_data().unwrap()).unwrap();
    assert!(xml.contains("New &amp; improved"), "{xml}");
    assert!(!xml.contains(">Old<"), "{xml}");
    assert!(xml.contains("<pdfaid:part>2</pdfaid:part>"), "{xml}");
    assert!(!xml.contains("2020-01-01T00:00:00Z"), "the dates move on: {xml}");
}

#[test]
fn test_info_mod_date_moves_on() {
    let doc = retitled();
    let info = doc.document_info().unwrap();
    let mod_date = info.mod_date.unwrap_or_default();
    assert!(mod_date.starts_with("D:") && mod_date.as_str() > "D:20200102", "{mod_date}");
}
