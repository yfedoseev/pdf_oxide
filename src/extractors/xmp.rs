//! XMP metadata extraction from PDF documents.
//!
//! Extracts XMP (Extensible Metadata Platform) metadata from PDF documents.
//! XMP is XML-based metadata that provides richer information than the
//! traditional Info dictionary. See ISO 32000-1:2008, Section 14.3.2.
//!
//! ## XMP Namespaces
//!
//! XMP uses several standard namespaces:
//! - Dublin Core (dc): title, creator, description, etc.
//! - XMP Core (xmp): creation date, modify date, creator tool
//! - PDF (pdf): producer, keywords, trapped
//! - XMP Rights (xmpRights): usage terms, copyright

use crate::document::PdfDocument;
use crate::error::{Error, Result};
use crate::object::Object;
use quick_xml::events::Event;
use quick_xml::Reader;

pub use crate::model::xmp::XmpMetadata;

/// XMP metadata extractor.
pub struct XmpExtractor;

impl XmpExtractor {
    /// Helper function to resolve an Object (handles indirect references).
    fn resolve_object(doc: &PdfDocument, obj: &Object) -> Result<Object> {
        if let Some(ref_val) = obj.as_reference() {
            doc.load_object(ref_val)
        } else {
            Ok(obj.clone())
        }
    }

    /// Extract XMP metadata from a PDF document.
    ///
    /// # Arguments
    ///
    /// * `doc` - The PDF document to extract XMP metadata from
    ///
    /// # Returns
    ///
    /// XMP metadata if present, or None if no XMP metadata exists.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use pdf_oxide::document::PdfDocument;
    /// use pdf_oxide::extractors::xmp::XmpExtractor;
    ///
    /// let mut doc = PdfDocument::open("document.pdf")?;
    /// if let Some(xmp) = XmpExtractor::extract(&mut doc)? {
    ///     if let Some(title) = &xmp.dc_title {
    ///         println!("Title: {}", title);
    ///     }
    ///     for creator in &xmp.dc_creator {
    ///         println!("Author: {}", creator);
    ///     }
    /// }
    /// # Ok::<(), pdf_oxide::error::Error>(())
    /// ```
    pub fn extract(doc: &PdfDocument) -> Result<Option<XmpMetadata>> {
        let catalog = doc.catalog()?;
        if catalog.as_dict().is_none() {
            return Err(Error::InvalidPdf("Catalog is not a dictionary".to_string()));
        }
        Self::extract_from(doc, &catalog)
    }

    /// Extract the XMP metadata of any component that carries a `/Metadata`
    /// stream (§14.3.2, Table 316): the catalog, a page, an image or form
    /// XObject, a font, a structure element. `owner` is the component's
    /// dictionary or stream, or a reference to it; `None` when it has no
    /// `/Metadata`.
    pub fn extract_from(doc: &PdfDocument, owner: &Object) -> Result<Option<XmpMetadata>> {
        let owner = Self::resolve_object(doc, owner)?;
        let owner_dict = match &owner {
            Object::Dictionary(d) => d,
            Object::Stream { dict, .. } => dict,
            _ => return Ok(None),
        };

        // Check if Metadata stream exists
        let metadata_obj = match owner_dict.get("Metadata") {
            Some(obj) => obj.clone(),
            None => return Ok(None),
        };

        // Resolve the metadata stream
        let metadata_resolved = Self::resolve_object(doc, &metadata_obj)?;

        // Get stream data. An indirect stream is decrypted like any other
        // (an encrypted document's XMP is encrypted unless /EncryptMetadata
        // is false, which the decryptor honours); a direct one cannot be.
        let xml_bytes = match (&metadata_resolved, &metadata_obj) {
            (Object::Stream { .. }, Object::Reference(r)) => {
                match doc.decode_stream_with_encryption(&metadata_resolved, *r) {
                    Ok(bytes) => bytes,
                    Err(e) => {
                        let packet = Self::unencrypted_packet(&metadata_resolved).ok_or(e)?;
                        // Said where callers look, not only in the log: this
                        // metadata was not protected as the document says.
                        doc.push_structured_warning(crate::extractors::warnings::Warning {
                            category: crate::extractors::warnings::WarningCategory::Encryption,
                            page: None,
                            message: format!(
                                "metadata stream {} {} does not decrypt but stores an XMP packet in \
                                 the clear; read as stored, though the document does not set \
                                 /EncryptMetadata false",
                                r.id, r.gen
                            ),
                            spec_section: Some("7.6.1"),
                        });
                        packet
                    },
                }
            },
            (Object::Stream { .. }, _) => metadata_resolved.decode_stream_data()?.to_vec(),
            _ => return Err(Error::InvalidPdf("Metadata is not a stream".to_string())),
        };

        let xml_str = decode_xmp_packet(&xml_bytes);

        // Parse the XMP XML
        Self::parse_xmp(&xml_str)
    }

    /// A metadata stream that cannot be decrypted, read as it is stored when
    /// what is stored is an XMP packet in the clear.
    ///
    /// A document encrypts its metadata unless `/EncryptMetadata` is false
    /// (ISO 32000-1:2008 §7.6.1, Table 20), and some producers store the XMP
    /// in the clear without saying so. Its decryption then fails — an AES
    /// stream is whole 16-byte blocks after its 16-byte vector (§7.6.2), and
    /// a 5,113-byte packet is not. The bytes as stored start an XMP packet
    /// (`<?xpacket`, `<x:xmpmeta`, `<rdf:RDF`, after an optional byte-order
    /// mark and white space), which ciphertext does not; anything else is
    /// left to fail.
    fn unencrypted_packet(stream: &Object) -> Option<Vec<u8>> {
        let bytes = stream.decode_stream_data().ok()?.to_vec();
        let body = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes);
        let start = body.iter().position(|b| !b.is_ascii_whitespace())?;
        let head = &body[start..];
        let is_packet = [&b"<?xpacket"[..], b"<x:xmpmeta", b"<rdf:RDF"]
            .iter()
            .any(|p| head.starts_with(p));
        is_packet.then_some(bytes)
    }

    /// Parse XMP XML content.
    pub fn parse_xmp(xml: &str) -> Result<Option<XmpMetadata>> {
        // Find the XMP packet boundaries
        let start = xml.find("<x:xmpmeta").or_else(|| xml.find("<rdf:RDF"));
        let end = xml
            .rfind("</x:xmpmeta>")
            .or_else(|| xml.rfind("</rdf:RDF>"));

        let xmp_content = match (start, end) {
            (Some(s), Some(e)) => {
                let end_adjusted = if xml[e..].starts_with("</x:xmpmeta") {
                    e + "</x:xmpmeta>".len()
                } else {
                    e + "</rdf:RDF>".len()
                };
                &xml[s..end_adjusted]
            },
            _ => return Ok(None),
        };

        let mut metadata = XmpMetadata::new();
        metadata.raw_xml = Some(xml.to_string());

        let mut reader = Reader::from_str(xmp_content);

        // Stack to track element hierarchy
        let mut element_stack: Vec<String> = Vec::new();
        // The `xml:lang` of the `rdf:li` being read, and the language
        // alternatives whose `x-default` item has been seen.
        let mut lang: Option<String> = None;
        let mut x_default: std::collections::HashSet<String> = std::collections::HashSet::new();
        // A value's text as read so far: the parser hands a reference
        // (`&amp;`, `&#9;`) over as its own event between pieces of text, so
        // the pieces are joined here and the value set once the element ends.
        let mut text = String::new();
        let flush = |text: &mut String,
                     element_stack: &[String],
                     lang: Option<&str>,
                     metadata: &mut XmpMetadata,
                     x_default: &mut std::collections::HashSet<String>| {
            let value = text.trim().to_string();
            text.clear();
            if value.is_empty() {
                return;
            }
            // Find the relevant property element (skip rdf:li, rdf:Seq, rdf:Bag, rdf:Alt)
            let property = element_stack
                .iter()
                .rev()
                .find(|el| !el.starts_with("rdf:") && !el.starts_with("x:"));
            if let Some(prop) = property {
                set_property(metadata, prop, value, lang, x_default);
            }
        };

        loop {
            let event = reader.read_event();
            if !matches!(event, Ok(Event::Text(_)) | Ok(Event::GeneralRef(_))) {
                flush(&mut text, &element_stack, lang.as_deref(), &mut metadata, &mut x_default);
            }
            match event {
                Ok(Event::Start(e)) => {
                    let name = e.name().as_ref().to_string();
                    if name == "rdf:li" {
                        lang = attribute(&e, "xml:lang");
                    }
                    if name == "rdf:Description" {
                        read_attribute_properties(&e, &mut metadata, &mut x_default);
                    }
                    element_stack.push(name);
                },
                Ok(Event::Empty(e)) => {
                    // `<rdf:Description a:b="…"/>` carries its properties as
                    // attributes, the form ISO 16684-1 makes equivalent to
                    // element content.
                    if e.name().as_ref() == "rdf:Description" {
                        read_attribute_properties(&e, &mut metadata, &mut x_default);
                    }
                },
                Ok(Event::Text(e)) => {
                    text.push_str(&e.xml11_content());
                },
                Ok(Event::GeneralRef(e)) => {
                    // A character reference is its character; a predefined
                    // entity its text. Anything else is kept as written.
                    match e.resolve_char_ref() {
                        Ok(Some(c)) => text.push(c),
                        _ => {
                            let name: &str = e.as_ref();
                            match quick_xml::escape::resolve_predefined_entity(name) {
                                Some(value) => text.push_str(value),
                                None => {
                                    text.push('&');
                                    text.push_str(name);
                                    text.push(';');
                                },
                            }
                        },
                    }
                },
                Ok(Event::End(e)) => {
                    if e.name().as_ref() == "rdf:li" {
                        lang = None;
                    }
                    element_stack.pop();
                },
                Ok(Event::Eof) => break,
                Err(e) => {
                    log::warn!("XMP parsing error: {:?}", e);
                    break;
                },
                _ => {},
            }
        }

        Ok(Some(metadata))
    }
}

/// The value of the attribute `key` of `e`, unescaped.
fn attribute(e: &quick_xml::events::BytesStart<'_>, key: &str) -> Option<String> {
    e.attributes()
        .flatten()
        .find(|a| a.key.as_ref() == key)
        .and_then(|a| {
            a.normalized_value(quick_xml::XmlVersion::Implicit1_0)
                .ok()
                .map(|v| v.into_owned())
        })
}

/// Read the simple properties written as attributes of an `rdf:Description`.
fn read_attribute_properties(
    e: &quick_xml::events::BytesStart<'_>,
    metadata: &mut XmpMetadata,
    x_default: &mut std::collections::HashSet<String>,
) {
    for a in e.attributes().flatten() {
        let key = a.key.as_ref().to_string();
        if key.starts_with("xmlns") || key.starts_with("rdf:") || key.starts_with("xml:") {
            continue;
        }
        if let Ok(value) = a.normalized_value(quick_xml::XmlVersion::Implicit1_0) {
            let value = value.trim().to_string();
            if !value.is_empty() {
                set_property(metadata, &key, value, None, x_default);
            }
        }
    }
}

/// Whether an item of the language alternative `prop` should replace the
/// value read so far: the `x-default` item always, which may come in any
/// position (ISO 16684-1), and otherwise only the first item, until
/// `x-default` is seen.
fn lang_alt_wins(
    current: &mut Option<String>,
    lang: Option<&str>,
    prop: &str,
    x_default: &mut std::collections::HashSet<String>,
) -> bool {
    if lang == Some("x-default") {
        x_default.insert(prop.to_string());
        true
    } else {
        current.is_none() && !x_default.contains(prop)
    }
}

/// Store the simple property `prop` with `text`, read from element content or
/// an attribute. `lang` is the `xml:lang` of the language-alternative item it
/// came from, if any.
fn set_property(
    metadata: &mut XmpMetadata,
    prop: &str,
    text: String,
    lang: Option<&str>,
    x_default: &mut std::collections::HashSet<String>,
) {
    match prop {
        // Dublin Core
        "dc:title" => {
            if lang_alt_wins(&mut metadata.dc_title, lang, prop, x_default) {
                metadata.dc_title = Some(text);
            }
        },
        "dc:creator" => {
            metadata.dc_creator.push(text);
        },
        "dc:description" => {
            if lang_alt_wins(&mut metadata.dc_description, lang, prop, x_default) {
                metadata.dc_description = Some(text);
            }
        },
        "dc:subject" => {
            metadata.dc_subject.push(text);
        },
        "dc:language" => metadata.dc_language = Some(text),
        "dc:rights" => {
            if lang_alt_wins(&mut metadata.dc_rights, lang, prop, x_default) {
                metadata.dc_rights = Some(text);
            }
        },
        "dc:format" => metadata.dc_format = Some(text),

        // XMP Core
        "xmp:CreatorTool" => metadata.xmp_creator_tool = Some(text),
        "xmp:CreateDate" => metadata.xmp_create_date = Some(text),
        "xmp:ModifyDate" => metadata.xmp_modify_date = Some(text),
        "xmp:MetadataDate" => metadata.xmp_metadata_date = Some(text),

        // PDF namespace
        "pdf:Producer" => metadata.pdf_producer = Some(text),
        "pdf:Keywords" => metadata.pdf_keywords = Some(text),
        "pdf:PDFVersion" => metadata.pdf_version = Some(text),
        "pdf:Trapped" => metadata.pdf_trapped = Some(text),

        // XMP Rights
        "xmpRights:UsageTerms" => {
            if lang_alt_wins(&mut metadata.xmp_rights_usage_terms, lang, prop, x_default) {
                metadata.xmp_rights_usage_terms = Some(text);
            }
        },
        "xmpRights:Marked" => {
            metadata.xmp_rights_marked = Some(text.to_lowercase() == "true");
        },
        "xmpRights:WebStatement" => metadata.xmp_rights_web_statement = Some(text),

        // Store unknown properties
        _ => {
            metadata.custom.insert(prop.to_string(), text);
        },
    }
}

/// Decode an XMP packet in the encoding it was written in.
///
/// ISO 16684-1 §7.3 permits UTF-8, UTF-16 and UTF-32. A byte-order mark
/// names the encoding; without one, the zero bytes around the packet's
/// leading `<` do (XML 1.0 Appendix F). Anything else is read as UTF-8.
fn decode_xmp_packet(bytes: &[u8]) -> String {
    fn units16(b: &[u8], be: bool) -> String {
        let units = b.as_chunks::<2>().0.iter().map(|&c| {
            if be {
                u16::from_be_bytes(c)
            } else {
                u16::from_le_bytes(c)
            }
        });
        char::decode_utf16(units)
            .map(|r| r.unwrap_or(char::REPLACEMENT_CHARACTER))
            .collect()
    }
    fn units32(b: &[u8], be: bool) -> String {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| {
                let v = if be {
                    u32::from_be_bytes(c)
                } else {
                    u32::from_le_bytes(c)
                };
                char::from_u32(v).unwrap_or(char::REPLACEMENT_CHARACTER)
            })
            .collect()
    }
    match bytes {
        [0x00, 0x00, 0xFE, 0xFF, rest @ ..] => units32(rest, true),
        [0xFF, 0xFE, 0x00, 0x00, rest @ ..] => units32(rest, false),
        [0xFE, 0xFF, rest @ ..] => units16(rest, true),
        [0xFF, 0xFE, rest @ ..] => units16(rest, false),
        [0xEF, 0xBB, 0xBF, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        [0x00, 0x00, 0x00, 0x3C, ..] => units32(bytes, true),
        [0x3C, 0x00, 0x00, 0x00, ..] => units32(bytes, false),
        [0x00, 0x3C, ..] => units16(bytes, true),
        [0x3C, 0x00, ..] => units16(bytes, false),
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

#[cfg(test)]
mod tests {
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
}
