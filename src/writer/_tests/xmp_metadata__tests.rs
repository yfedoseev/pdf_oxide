use super::*;

#[test]
fn test_xmp_writer_basic() {
    let writer = XmpWriter::default_metadata()
        .title("Test Document")
        .creator("John Doe")
        .description("A test document");

    let xml = writer.build();

    assert!(xml.contains("<?xpacket begin"));
    assert!(xml.contains("<dc:title>"));
    assert!(xml.contains("Test Document"));
    assert!(xml.contains("<dc:creator>"));
    assert!(xml.contains("John Doe"));
    assert!(xml.contains("<dc:description>"));
    assert!(xml.contains("A test document"));
    assert!(xml.contains("<?xpacket end"));
}

#[test]
fn test_xmp_writer_multiple_creators() {
    let writer = XmpWriter::new(XmpMetadata::new())
        .creator("Author 1")
        .creator("Author 2")
        .creator("Author 3");

    let xml = writer.build();

    assert!(xml.contains("<rdf:Seq>"));
    assert!(xml.contains("Author 1"));
    assert!(xml.contains("Author 2"));
    assert!(xml.contains("Author 3"));
}

#[test]
fn test_xmp_writer_subjects() {
    let writer = XmpWriter::new(XmpMetadata::new())
        .subject("PDF")
        .subject("Rust")
        .subject("Metadata");

    let xml = writer.build();

    assert!(xml.contains("<dc:subject>"));
    assert!(xml.contains("<rdf:Bag>"));
    assert!(xml.contains("PDF"));
    assert!(xml.contains("Rust"));
    assert!(xml.contains("Metadata"));
}

#[test]
fn test_xmp_writer_xml_escape() {
    let writer = XmpWriter::new(XmpMetadata::new()).title("Test & Document <special>");

    let xml = writer.build();

    assert!(xml.contains("Test &amp; Document &lt;special&gt;"));
}

#[test]
fn test_xmp_writer_dates() {
    let writer = XmpWriter::new(XmpMetadata::new())
        .create_date("2024-01-15T10:30:00Z")
        .modify_date("2024-01-16T14:00:00Z");

    let xml = writer.build();

    assert!(xml.contains("<xmp:CreateDate>2024-01-15T10:30:00Z</xmp:CreateDate>"));
    assert!(xml.contains("<xmp:ModifyDate>2024-01-16T14:00:00Z</xmp:ModifyDate>"));
}

#[test]
fn test_xmp_writer_pdf_properties() {
    let writer = XmpWriter::new(XmpMetadata::new())
        .producer("pdf_oxide 0.3.0")
        .keywords("test, pdf, metadata")
        .pdf_version("1.7");

    let xml = writer.build();

    assert!(xml.contains("<pdf:Producer>pdf_oxide 0.3.0</pdf:Producer>"));
    assert!(xml.contains("<pdf:Keywords>test, pdf, metadata</pdf:Keywords>"));
    assert!(xml.contains("<pdf:PDFVersion>1.7</pdf:PDFVersion>"));
}

#[test]
fn test_xmp_writer_custom_properties_sorted() {
    let mut metadata = XmpMetadata::new();
    for (key, value) in [
        ("xmpMM:DocumentID", "z"),
        ("pdfaid:part", "2"),
        ("pdfuaid:part", "1"),
    ] {
        metadata.custom.insert(key.to_string(), value.to_string());
    }

    let xml = XmpWriter::new(metadata).build();

    let first = xml.find("<pdfaid:part>").expect("pdfaid:part missing");
    let middle = xml.find("<pdfuaid:part>").expect("pdfuaid:part missing");
    let last = xml
        .find("<xmpMM:DocumentID>")
        .expect("xmpMM:DocumentID missing");
    assert!(first < middle && middle < last, "custom properties must emit in key order");
}

/// A custom property's prefix is declared; one the writer cannot declare
/// is left out rather than written as malformed XML.
#[test]
fn test_xmp_writer_declares_custom_namespaces() {
    let mut metadata = XmpMetadata::new();
    metadata
        .custom
        .insert("pdfaid:part".to_string(), "2".to_string());
    metadata
        .custom
        .insert("zz:Unknown".to_string(), "x".to_string());
    let xml = XmpWriter::new(metadata).build();
    assert!(xml.contains("xmlns:pdfaid=\"http://www.aiim.org/pdfa/ns/id/\""));
    assert!(!xml.contains("zz:Unknown"));
}

#[test]
fn test_xmp_writer_rights() {
    let writer = XmpWriter::new(XmpMetadata::new())
        .usage_terms("All rights reserved")
        .rights_marked(true);

    let xml = writer.build();

    assert!(xml.contains("<xmpRights:UsageTerms>"));
    assert!(xml.contains("All rights reserved"));
    assert!(xml.contains("<xmpRights:Marked>True</xmpRights:Marked>"));
}

/// Every event of a packet, read by a conforming XML parser.
fn parses_as_xml(packet: &str) -> bool {
    let mut reader = quick_xml::Reader::from_str(packet);
    loop {
        match reader.read_event() {
            Ok(quick_xml::events::Event::Eof) => return true,
            Ok(_) => {},
            Err(_) => return false,
        }
    }
}

/// A control character XML 1.0 cannot carry, even as a character
/// reference, made the packet malformed; it is written as U+FFFD, so the
/// packet parses and the substitution is visible.
#[test]
fn test_xmp_value_with_a_control_character_stays_well_formed() {
    let packet = XmpWriter::default_metadata().title("a\u{1}b").build();
    assert!(parses_as_xml(&packet), "{packet}");
    assert!(packet.contains("a\u{FFFD}b"));
}

/// A custom property's key is written as an element name, where it
/// cannot be escaped; a key that is not an XML name is left out.
#[test]
fn test_xmp_custom_key_that_is_not_a_name_is_left_out() {
    let mut writer = XmpWriter::default_metadata();
    writer
        .metadata
        .custom
        .insert("pdfx:Good".into(), "kept".into());
    writer
        .metadata
        .custom
        .insert("bad key<".into(), "dropped".into());
    let packet = writer.build();
    assert!(parses_as_xml(&packet), "{packet}");
    assert!(packet.contains("<pdfx:Good>kept</pdfx:Good>"));
    assert!(!packet.contains("dropped"));
}
