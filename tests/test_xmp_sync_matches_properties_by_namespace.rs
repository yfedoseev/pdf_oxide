//! Editing `/Info` carries the values into the XMP packet (ISO 32000-1
//! §14.3.2). A property is identified by its namespace and local name
//! (ISO 16684-1), not by the `dc:`/`xmp:` prefixes, and an empty element is
//! an element: the existing property is edited, never repeated.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

const PACKET: &str = r#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:d="http://purl.org/dc/elements/1.1/" xmlns:xmp="http://ns.adobe.com/xap/1.0/">
<d:title><rdf:Alt><rdf:li xml:lang="x-default">Old</rdf:li></rdf:Alt></d:title>
<xmp:ModifyDate/>
</rdf:Description>
</rdf:RDF></x:xmpmeta>
<?xpacket end="w"?>"#;

fn pdf_with_packet() -> Vec<u8> {
    pdf_with(PACKET)
}

fn pdf_with(packet: &str) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R /Metadata 5 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, b"");
    off[5] = buf.len();
    buf.extend_from_slice(
        format!(
            "5 0 obj\n<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n",
            packet.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(packet.as_bytes());
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    write_xref(&mut buf, &off);
    buf
}

/// The saved packet, after `set_title("New title")`.
fn saved_packet() -> String {
    let mut editor = DocumentEditor::from_bytes(pdf_with_packet()).expect("open");
    editor.set_title("New title");
    let saved = editor.save_to_bytes().expect("save");
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    let catalog = doc.catalog().expect("catalog");
    let meta = match catalog.as_dict().and_then(|c| c.get("Metadata")) {
        Some(Object::Reference(r)) => doc.load_object(*r).expect("metadata stream"),
        other => panic!("the catalog keeps its /Metadata reference, got {other:?}"),
    };
    let bytes = meta.decode_stream_data().expect("decode the packet");
    String::from_utf8(bytes).expect("UTF-8 packet")
}

#[test]
fn test_title_under_another_prefix_is_edited_not_duplicated() {
    let xml = saved_packet();
    assert!(!xml.contains("Old"), "the old title is still there: {xml}");
    assert!(xml.contains("New title"), "{xml}");
    // An opening and a closing tag of one title element.
    assert_eq!(xml.matches(":title>").count(), 2, "one title property: {xml}");
}

#[test]
fn test_empty_element_date_is_edited_not_duplicated() {
    let xml = saved_packet();
    assert_eq!(xml.matches("ModifyDate").count(), 2, "one ModifyDate property: {xml}");
    assert!(!xml.contains("<xmp:ModifyDate/>"), "the empty date was left as it was: {xml}");
}

/// A packet whose markup cannot be read is left as it was, and the save says
/// so: the packet no longer agrees with the edited /Info (§14.3.2).
#[test]
fn test_unreadable_packet_is_left_alone_and_reported() {
    let packet = "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF><dc:title>Old</rdf:RDF>";
    let mut editor = DocumentEditor::from_bytes(pdf_with(packet)).expect("open");
    editor.set_title("New title");
    editor.save_to_bytes().expect("save");
    let reported = editor
        .source()
        .structured_warnings()
        .into_iter()
        .any(|w| w.message.contains("XMP"));
    assert!(reported, "the unread packet is reported");
}
