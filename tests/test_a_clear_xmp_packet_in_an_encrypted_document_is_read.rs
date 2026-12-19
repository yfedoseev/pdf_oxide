//! An encrypted document whose producer stored the XMP metadata in the clear
//! without setting `/EncryptMetadata false` (ISO 32000-1:2008 §7.6.1,
//! Table 20) has its metadata read as stored, with a warning: the stream does
//! not decrypt (an AES stream is whole 16-byte blocks, §7.6.2) and what is
//! stored is an XMP packet. A metadata stream that is neither is still an
//! error.
//!
//! The fixture is a one-page file encrypted with AES-128 and an empty user
//! password by the library's own writer, then an incremental update (§7.5.6)
//! that adds a metadata stream written in the clear and a catalog naming it.
#![cfg(not(feature = "fips"))]

use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::extractors::XmpExtractor;
use pdf_oxide::writer::{DocumentBuilder, PageSize};
use pdf_oxide::PdfDocument;

fn encrypted_page() -> Vec<u8> {
    let mut builder = DocumentBuilder::new();
    {
        let page = builder.page(PageSize::Letter);
        page.at(72.0, 720.0)
            .text("Metadata kept in the clear")
            .done();
    }
    let plain = builder.build().expect("build");
    let mut editor = DocumentEditor::from_bytes(plain).expect("open");
    let config =
        EncryptionConfig::new("", "owner-password").with_algorithm(EncryptionAlgorithm::Aes128);
    editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .expect("save encrypted")
}

/// The text after the last occurrence of `key` up to the next `>>` of the
/// last trailer, or of the dictionary of the cross-reference stream.
fn last_after<'a>(pdf: &'a str, key: &str) -> &'a str {
    let at = pdf.rfind(key).unwrap_or_else(|| panic!("no {key}"));
    &pdf[at + key.len()..]
}

/// The integer that opens `s`, after white space.
fn leading_int(s: &str) -> usize {
    s.trim_start()
        .split(|c: char| !c.is_ascii_digit())
        .next()
        .and_then(|d| d.parse().ok())
        .expect("an integer")
}

/// The object number of the last `key N G R` in `pdf`: a reference, not a
/// name such as `/Type /Pages`.
fn last_ref(pdf: &str, key: &str) -> usize {
    pdf.rmatch_indices(key)
        .find_map(|(at, _)| {
            let rest = &pdf[at + key.len()..];
            let mut words = rest.split_whitespace();
            let num: usize = words.next()?.parse().ok()?;
            words.next()?.parse::<u32>().ok()?;
            (words.next()?.starts_with('R')).then_some(num)
        })
        .unwrap_or_else(|| panic!("no {key} reference"))
}

/// `pdf` with an update adding `metadata` as a stream in the clear and a
/// catalog that names it.
fn with_clear_metadata(mut pdf: Vec<u8>, metadata: &[u8]) -> Vec<u8> {
    let text = String::from_utf8_lossy(&pdf).into_owned();
    let prev = leading_int(last_after(&text, "startxref"));
    let root = last_ref(&text, "/Root");
    let encrypt = last_ref(&text, "/Encrypt");
    let size = leading_int(last_after(&text, "/Size"));
    let id = {
        let rest = last_after(&text, "/ID");
        let open = rest.find('[').expect("an /ID array");
        let close = rest.find(']').expect("an /ID array end");
        rest[open..=close].to_string()
    };
    let pages = last_ref(&text, "/Pages");
    let meta = size;
    let mut offsets = Vec::new();
    offsets.push((meta, pdf.len()));
    pdf.extend_from_slice(
        format!(
            "{meta} 0 obj\n<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n",
            metadata.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(metadata);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    offsets.push((root, pdf.len()));
    pdf.extend_from_slice(
        format!(
            "{root} 0 obj\n<< /Type /Catalog /Pages {pages} 0 R /Metadata {meta} 0 R >>\nendobj\n"
        )
        .as_bytes(),
    );
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n");
    offsets.sort();
    for (num, off) in &offsets {
        pdf.extend_from_slice(format!("{num} 1\n{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root {root} 0 R /Encrypt {encrypt} 0 R /ID {id} /Prev {prev} >>\n\
             startxref\n{xref}\n%%EOF\n",
            meta + 1
        )
        .as_bytes(),
    );
    pdf
}

fn packet(title: &str) -> Vec<u8> {
    let mut xml = format!(
        "<?xpacket begin=\"\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n\
         <x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF \
         xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
         <rdf:Description rdf:about=\"\" xmlns:dc=\"http://purl.org/dc/elements/1.1/\">\
         <dc:title><rdf:Alt><rdf:li xml:lang=\"x-default\">{title}</rdf:li></rdf:Alt></dc:title>\
         </rdf:Description></rdf:RDF></x:xmpmeta>\n<?xpacket end=\"w\"?>"
    )
    .into_bytes();
    // Not whole AES blocks, as a packet in the clear usually is not.
    if xml.len() % 16 == 0 {
        xml.push(b'\n');
    }
    xml
}

#[test]
fn test_a_clear_xmp_packet_in_an_encrypted_document_is_read() {
    let pdf = with_clear_metadata(encrypted_page(), &packet("A Packet In The Clear"));
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    assert!(doc.is_encrypted(), "the fixture is encrypted");
    let xmp = XmpExtractor::extract(&doc)
        .expect("metadata reads")
        .expect("metadata present");
    assert_eq!(xmp.dc_title.as_deref(), Some("A Packet In The Clear"));
    // The caller is told the metadata was not protected as the document says.
    assert!(
        doc.structured_warnings()
            .iter()
            .any(|w| w.message.contains("XMP packet in the clear")),
        "the cleartext fallback is reported as a warning"
    );
}

#[test]
fn test_an_undecryptable_metadata_stream_that_is_no_packet_is_an_error() {
    let junk: Vec<u8> = (0..61u8)
        .map(|b| b.wrapping_mul(97).wrapping_add(13))
        .collect();
    let pdf = with_clear_metadata(encrypted_page(), &junk);
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    assert!(
        XmpExtractor::extract(&doc).is_err(),
        "a stream that neither decrypts nor is a packet is reported"
    );
}
