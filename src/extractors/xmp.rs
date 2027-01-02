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
use crate::limits::Allowance;
use crate::object::Object;
use quick_xml::events::Event;
use quick_xml::Reader;

pub use crate::model::xmp::XmpMetadata;

/// The longest XMP packet that is read. One of a real document takes kilobytes, or some
/// megabytes with the history of its pictures.
const MAX_XMP_BYTES: usize = 64 << 20;

/// How deep the elements of a packet may stand in each other. A property and the lists
/// in it take a few levels.
const MAX_XMP_DEPTH: usize = 1024;

/// How many values the properties of a packet may have together.
const MAX_XMP_VALUES: usize = 1 << 20;

/// An element of a packet that is being read.
struct OpenElement {
    name: String,
    /// Whether it is a property, not a part of the syntax around the properties.
    is_property: bool,
    /// Its latest value, where it is a property that has no field of its own. It is
    /// kept under its name once, when the element ends.
    custom: Option<String>,
}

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
            (Object::Stream { .. }, _) => doc.stream_data_at(&metadata_obj)?,
            _ => return Err(Error::InvalidPdf("Metadata is not a stream".to_string())),
        };

        if xml_bytes.len() > MAX_XMP_BYTES {
            return Err(Error::InvalidPdf(format!(
                "the XMP packet has more than {} MB",
                MAX_XMP_BYTES >> 20
            )));
        }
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
        // The packet runs from its opening tag to the last closing tag after
        // it: one before it closes nothing here.
        let Some(start) = xml.find("<x:xmpmeta").or_else(|| xml.find("<rdf:RDF")) else {
            return Ok(None);
        };
        let from_start = &xml[start..];
        let end = ["</x:xmpmeta>", "</rdf:RDF>"]
            .iter()
            .find_map(|tag| from_start.rfind(tag).map(|at| at + tag.len()));
        let Some(end) = end else {
            return Ok(None);
        };
        let xmp_content = &from_start[..end];

        let mut metadata = XmpMetadata::new();
        metadata.raw_xml = Some(xml.to_string());

        let mut reader = Reader::from_str(xmp_content);

        // Stack to track element hierarchy
        let mut element_stack: Vec<OpenElement> = Vec::new();
        // The places in it of the properties.
        let mut open_properties: Vec<usize> = Vec::new();
        let values = Allowance::of(MAX_XMP_VALUES);
        // The `xml:lang` of the `rdf:li` being read, and the language
        // alternatives whose `x-default` item has been seen.
        let mut lang: Option<String> = None;
        let mut x_default: std::collections::HashSet<String> = std::collections::HashSet::new();
        // A value's text as read so far: the parser hands a reference
        // (`&amp;`, `&#9;`) over as its own event between pieces of text, so
        // the pieces are joined here and the value set once the element ends.
        let mut text = String::new();
        let flush = |text: &mut String,
                     property: Option<&mut OpenElement>,
                     lang: Option<&str>,
                     metadata: &mut XmpMetadata,
                     x_default: &mut std::collections::HashSet<String>| {
            let value = text.trim().to_string();
            text.clear();
            let Some(property) = property.filter(|_| !value.is_empty()) else {
                return Ok(());
            };
            if !values.take(1) {
                return Err(too_many_values());
            }
            property.custom = set_property(metadata, &property.name, value, lang, x_default);
            Ok(())
        };

        loop {
            let event = reader.read_event();
            if !matches!(event, Ok(Event::Text(_)) | Ok(Event::GeneralRef(_))) {
                // The property around the text (not rdf:li, rdf:Seq, rdf:Bag, rdf:Alt).
                let property = open_properties
                    .last()
                    .and_then(|&place| element_stack.get_mut(place));
                flush(&mut text, property, lang.as_deref(), &mut metadata, &mut x_default)?;
            }
            match event {
                Ok(Event::Start(e)) => {
                    let name = e.name().as_ref().to_string();
                    if name == "rdf:li" {
                        lang = attribute(&e, "xml:lang");
                    }
                    if name == "rdf:Description" {
                        read_attribute_properties(&e, &mut metadata, &mut x_default, &values)?;
                    }
                    if element_stack.len() == MAX_XMP_DEPTH {
                        return Err(Error::InvalidPdf(format!(
                            "the elements of the XMP packet stand more than {MAX_XMP_DEPTH} deep \
                             in each other"
                        )));
                    }
                    let is_property = !name.starts_with("rdf:") && !name.starts_with("x:");
                    if is_property {
                        open_properties.push(element_stack.len());
                    }
                    element_stack.push(OpenElement {
                        name,
                        is_property,
                        custom: None,
                    });
                },
                Ok(Event::Empty(e)) => {
                    // `<rdf:Description a:b="…"/>` carries its properties as
                    // attributes, the form ISO 16684-1 makes equivalent to
                    // element content.
                    if e.name().as_ref() == "rdf:Description" {
                        read_attribute_properties(&e, &mut metadata, &mut x_default, &values)?;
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
                    if let Some(ended) = element_stack.pop() {
                        if ended.is_property {
                            open_properties.pop();
                        }
                        if let Some(value) = ended.custom {
                            metadata.custom.insert(ended.name, value);
                        }
                    }
                },
                Ok(Event::Eof) => break,
                Err(e) => {
                    log::warn!("XMP parsing error: {:?}", e);
                    break;
                },
                _ => {},
            }
        }

        // A packet cut short keeps what its open properties had.
        for open in element_stack {
            if let Some(value) = open.custom {
                metadata.custom.insert(open.name, value);
            }
        }
        Ok(Some(metadata))
    }
}

fn too_many_values() -> Error {
    Error::InvalidPdf(format!(
        "the properties of the XMP packet have more than {MAX_XMP_VALUES} values"
    ))
}

/// The value of the attribute `key` of `e`, unescaped.
fn attribute(e: &quick_xml::events::BytesStart<'_>, key: &str) -> Option<String> {
    // Without the check that no name is repeated, which compares each name with
    // all before it.
    e.attributes()
        .with_checks(false)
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
    values: &Allowance,
) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    for a in e.attributes().with_checks(false).flatten() {
        let key = a.key.as_ref().to_string();
        // A name given twice stands for its first value.
        if !seen.insert(key.clone()) {
            continue;
        }
        if key.starts_with("xmlns") || key.starts_with("rdf:") || key.starts_with("xml:") {
            continue;
        }
        if let Ok(value) = a.normalized_value(quick_xml::XmlVersion::Implicit1_0) {
            let value = value.trim().to_string();
            if value.is_empty() {
                continue;
            }
            if !values.take(1) {
                return Err(too_many_values());
            }
            if let Some(value) = set_property(metadata, &key, value, None, x_default) {
                metadata.custom.insert(key, value);
            }
        }
    }
    Ok(())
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
/// came from, if any. Returns the text of a property that has no field of its own.
fn set_property(
    metadata: &mut XmpMetadata,
    prop: &str,
    text: String,
    lang: Option<&str>,
    x_default: &mut std::collections::HashSet<String>,
) -> Option<String> {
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

        _ => return Some(text),
    }
    None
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
#[path = "_tests/xmp__tests.rs"]
mod tests;
