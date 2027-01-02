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

/// An element with very many attributes is read in time that grows with their
/// number, not with its square; of one given twice the first counts.
#[test]
fn test_very_many_attributes_are_read_once() {
    let many: String = (0..60_000).map(|i| format!(" a{i}=\"\"")).collect();
    let started = crate::test_clock::thread_cpu();
    let xmp = format!(
        "<x:xmpmeta><rdf:RDF><rdf:Description pdf:Producer=\"first\"{many} \
         pdf:Producer=\"second\" dc:creator=\"A\" dc:creator=\"B\"/></rdf:RDF></x:xmpmeta>"
    );
    let metadata = XmpExtractor::parse_xmp(&xmp)
        .expect("xmp")
        .expect("metadata");
    assert_eq!(metadata.pdf_producer.as_deref(), Some("first"));
    assert_eq!(metadata.dc_creator, ["A"]);
    let taken = crate::test_clock::thread_cpu().saturating_sub(started);
    assert!(taken < std::time::Duration::from_secs(5), "{taken:?}");
}

/// Very many pieces of text deep in the syntax around a property, and in a property with a
/// very long name, are read in linear time.
#[test]
fn test_very_many_texts_of_a_property_are_read_in_linear_time() {
    const DEEP: usize = 300_000;
    let name = "a:".to_string() + &"n".repeat(DEEP);
    let texts = "x<rdf:a/>".repeat(DEEP);
    let nested = "<rdf:b>y".repeat(900);
    let ends = "</rdf:b>".repeat(900);
    let packet = format!("<rdf:RDF><{name}>{nested}{texts}z{ends}</{name}></rdf:RDF>");
    let start = crate::test_clock::thread_cpu();
    let read = XmpExtractor::parse_xmp(&packet)
        .expect("read")
        .expect("a packet");
    let taken = crate::test_clock::thread_cpu().saturating_sub(start);
    let custom: Vec<(String, String)> = read.custom.into_iter().collect();
    assert_eq!(custom, [(name, "z".to_string())]);
    assert!(taken < std::time::Duration::from_secs(5), "{taken:?}");
}

/// The depth and the number of the values of a packet are bounded.
#[test]
fn test_a_packet_has_no_more_than_can_be_held() {
    let read = |body: String| {
        XmpExtractor::parse_xmp(&format!("<rdf:RDF>{body}</rdf:RDF>"))
            .map(|read| read.map(|read| read.dc_subject.len()))
            .map_err(|e| e.to_string())
    };
    let refused = |message: &str| Err(Error::InvalidPdf(message.to_string()).to_string());
    let nested = |depth: usize| "<rdf:b>".repeat(depth) + &"</rdf:b>".repeat(depth);
    assert_eq!(read(nested(MAX_XMP_DEPTH - 1)), Ok(Some(0)));
    assert_eq!(
        read(nested(MAX_XMP_DEPTH)),
        refused("the elements of the XMP packet stand more than 1024 deep in each other")
    );
    let subjects =
        |count: usize| format!("<dc:subject>{}</dc:subject>", "<rdf:li>a</rdf:li>".repeat(count));
    assert_eq!(read(subjects(MAX_XMP_VALUES)), Ok(Some(MAX_XMP_VALUES)));
    assert_eq!(
        read(subjects(MAX_XMP_VALUES + 1)),
        refused("the properties of the XMP packet have more than 1048576 values")
    );
}

/// A metadata stream that decodes to more than a packet may have is refused.
#[test]
fn test_a_metadata_stream_is_bounded() {
    let file = |bytes: usize| {
        // Runs of 128 blanks (§7.4.5).
        let data = [129_u8, b' '].repeat(bytes / 128);
        let mut file = format!(
            "%PDF-1.7\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R /Metadata 3 0 R >>\nendobj\n\
             2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n\
             3 0 obj\n<< /Filter /RunLengthDecode /Length {} >>\nstream\n",
            data.len()
        )
        .into_bytes();
        file.extend(data);
        file.extend(b"\nendstream\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF\n");
        let doc = PdfDocument::from_bytes(file).expect("opened");
        XmpExtractor::extract(&doc)
            .map(|found| found.is_some())
            .map_err(|e| e.to_string())
    };
    assert_eq!(file(MAX_XMP_BYTES), Ok(false));
    let refused = "the XMP packet has more than 64 MB".to_string();
    assert_eq!(file(MAX_XMP_BYTES + 128), Err(Error::InvalidPdf(refused).to_string()));
}
