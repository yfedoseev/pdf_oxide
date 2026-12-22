use super::*;

/// A metadata stream that does not decrypt is read as stored only when
/// it stores an XMP packet in the clear; ciphertext is not.
#[test]
fn test_an_undecryptable_metadata_stream_is_read_only_if_it_is_a_clear_packet() {
    let stream = |data: &[u8]| Object::Stream {
        dict: std::collections::HashMap::new(),
        data: bytes::Bytes::from(data.to_vec()),
    };
    let packet = b"\xEF\xBB\xBF\n<?xpacket begin=\"\"?><x:xmpmeta/>";
    assert_eq!(XmpExtractor::unencrypted_packet(&stream(packet)).as_deref(), Some(&packet[..]));
    assert!(XmpExtractor::unencrypted_packet(&stream(b"  <rdf:RDF/>")).is_some());
    let cipher: Vec<u8> = (0..48u8)
        .map(|b| b.wrapping_mul(97).wrapping_add(13))
        .collect();
    assert!(XmpExtractor::unencrypted_packet(&stream(&cipher)).is_none());
    assert!(XmpExtractor::unencrypted_packet(&stream(b"<html>not xmp</html>")).is_none());
}

#[test]
fn test_parse_xmp_basic() {
    let xmp = r#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
        xmlns:dc="http://purl.org/dc/elements/1.1/"
        xmlns:xmp="http://ns.adobe.com/xap/1.0/"
        xmlns:pdf="http://ns.adobe.com/pdf/1.3/">
      <dc:title>
        <rdf:Alt>
          <rdf:li xml:lang="x-default">Test Document</rdf:li>
        </rdf:Alt>
      </dc:title>
      <dc:creator>
        <rdf:Seq>
          <rdf:li>John Doe</rdf:li>
          <rdf:li>Jane Smith</rdf:li>
        </rdf:Seq>
      </dc:creator>
      <xmp:CreatorTool>pdf_oxide</xmp:CreatorTool>
      <xmp:CreateDate>2024-01-15T10:30:00Z</xmp:CreateDate>
      <pdf:Producer>pdf_oxide 0.3.0</pdf:Producer>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"#;

    let metadata = XmpExtractor::parse_xmp(xmp).unwrap().unwrap();

    assert_eq!(metadata.dc_title, Some("Test Document".to_string()));
    assert_eq!(metadata.dc_creator, vec!["John Doe", "Jane Smith"]);
    assert_eq!(metadata.xmp_creator_tool, Some("pdf_oxide".to_string()));
    assert_eq!(metadata.xmp_create_date, Some("2024-01-15T10:30:00Z".to_string()));
    assert_eq!(metadata.pdf_producer, Some("pdf_oxide 0.3.0".to_string()));
}

#[test]
fn test_xmp_metadata_builder() {
    let metadata = XmpMetadata::new()
        .with_title("My Document")
        .with_creator("Author 1")
        .with_creator("Author 2")
        .with_description("A test document")
        .with_creator_tool("pdf_oxide")
        .with_producer("pdf_oxide 0.3.0");

    assert_eq!(metadata.dc_title, Some("My Document".to_string()));
    assert_eq!(metadata.dc_creator, vec!["Author 1", "Author 2"]);
    assert_eq!(metadata.dc_description, Some("A test document".to_string()));
    assert_eq!(metadata.xmp_creator_tool, Some("pdf_oxide".to_string()));
    assert_eq!(metadata.pdf_producer, Some("pdf_oxide 0.3.0".to_string()));
}

#[test]
fn test_xmp_is_empty() {
    let empty = XmpMetadata::new();
    assert!(empty.is_empty());

    let non_empty = XmpMetadata::new().with_title("Title");
    assert!(!non_empty.is_empty());
}

#[test]
fn test_parse_xmp_with_subjects() {
    let xmp = r#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
        xmlns:dc="http://purl.org/dc/elements/1.1/">
      <dc:subject>
        <rdf:Bag>
          <rdf:li>PDF</rdf:li>
          <rdf:li>Rust</rdf:li>
          <rdf:li>Metadata</rdf:li>
        </rdf:Bag>
      </dc:subject>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"#;

    let metadata = XmpExtractor::parse_xmp(xmp).unwrap().unwrap();
    assert_eq!(metadata.dc_subject, vec!["PDF", "Rust", "Metadata"]);
}

/// An entity or character reference in a value is part of the value: the
/// XML parser hands it over as its own event between pieces of text, and
/// each piece used to replace the value read so far.
#[test]
fn test_a_reference_in_a_value_is_kept_with_the_text_around_it() {
    let xmp = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:pdf="http://ns.adobe.com/pdf/1.3/"><dc:title><rdf:Alt><rdf:li xml:lang="x-default">R&amp;D &lt;draft&gt;&#9;v2</rdf:li></rdf:Alt></dc:title><dc:creator><rdf:Seq><rdf:li>O&apos;Brien</rdf:li><rdf:li>Smith &amp; Co</rdf:li></rdf:Seq></dc:creator><pdf:Producer>A&#x26;B</pdf:Producer></rdf:Description></rdf:RDF></x:xmpmeta>"#;
    let m = XmpExtractor::parse_xmp(xmp).unwrap().unwrap();
    assert_eq!(m.dc_title.as_deref(), Some("R&D <draft>\tv2"));
    assert_eq!(m.dc_creator, vec!["O'Brien", "Smith & Co"]);
    assert_eq!(m.pdf_producer.as_deref(), Some("A&B"));
}
