//! An XMP packet written in UTF-16 or UTF-32 is read in its own encoding.
//!
//! ISO 16684-1 §7.3 lets an XMP packet be UTF-8, UTF-16 or UTF-32, told
//! apart by a byte-order mark or, without one, by the zero bytes around the
//! packet's leading `<` (XML 1.0 Appendix F). The packet was read as UTF-8
//! with invalid bytes replaced, so a UTF-16 packet — every other byte zero —
//! became a string no XML parser could read, and its title was lost.

use pdf_oxide::extractors::xmp::XmpExtractor;
use pdf_oxide::PdfDocument;

const PACKET: &str = "<?xpacket begin=\"\u{FEFF}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\
    <x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF \
    xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
    <rdf:Description rdf:about=\"\" xmlns:dc=\"http://purl.org/dc/elements/1.1/\">\
    <dc:title><rdf:Alt><rdf:li xml:lang=\"x-default\">Grüße aus Köln</rdf:li></rdf:Alt>\
    </dc:title></rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>";

fn document(packet: &[u8]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let heads = [
        "<< /Type /Catalog /Pages 2 0 R /Metadata 4 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_string(),
    ];
    for (i, body) in heads.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    offsets.push(pdf.len());
    pdf.extend_from_slice(
        format!(
            "4 0 obj\n<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n",
            packet.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(packet);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn title(packet: Vec<u8>) -> Option<String> {
    let doc = PdfDocument::from_bytes(document(&packet)).expect("open");
    XmpExtractor::extract(&doc)
        .expect("extract")
        .and_then(|m| m.dc_title)
}

fn utf16(be: bool, bom: bool) -> Vec<u8> {
    let mut out = Vec::new();
    if bom {
        out.extend_from_slice(if be { &[0xFE, 0xFF] } else { &[0xFF, 0xFE] });
    }
    for u in PACKET.encode_utf16() {
        out.extend_from_slice(&if be { u.to_be_bytes() } else { u.to_le_bytes() });
    }
    out
}

fn utf32(be: bool) -> Vec<u8> {
    PACKET
        .chars()
        .flat_map(|c| {
            if be {
                (c as u32).to_be_bytes()
            } else {
                (c as u32).to_le_bytes()
            }
        })
        .collect()
}

#[test]
fn test_a_utf16_packet_is_read() {
    let want = Some("Grüße aus Köln".to_string());
    assert_eq!(title(utf16(true, true)), want, "UTF-16BE with a BOM");
    assert_eq!(title(utf16(false, true)), want, "UTF-16LE with a BOM");
    assert_eq!(title(utf16(true, false)), want, "UTF-16BE without one");
    assert_eq!(title(utf16(false, false)), want, "UTF-16LE without one");
}

#[test]
fn test_a_utf32_packet_is_read() {
    let want = Some("Grüße aus Köln".to_string());
    assert_eq!(title(utf32(true)), want, "UTF-32BE");
    assert_eq!(title(utf32(false)), want, "UTF-32LE");
}

#[test]
fn test_a_utf8_packet_is_read() {
    // **The control.**
    assert_eq!(title(PACKET.as_bytes().to_vec()), Some("Grüße aus Köln".to_string()));
}
