//! `metadata --strip` removes what the file says of itself, in `/Info` and in
//! the XMP packet, and nothing that the pages show.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::extractors::xmp::XmpExtractor;
use pdf_oxide::object::ObjectRef;
use pdf_oxide::PdfDocument;
use std::process::Command;

const PACKET: &str = "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF \
    xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description rdf:about=\"\" \
    xmlns:dc=\"http://purl.org/dc/elements/1.1/\"><dc:title><rdf:Alt><rdf:li \
    xml:lang=\"x-default\">SecretTitle</rdf:li></rdf:Alt></dc:title></rdf:Description>\
    </rdf:RDF></x:xmpmeta>";

/// One page that says `Shown`, a title in `/Info` and in the XMP packet.
fn titled() -> Vec<u8> {
    let content = "BT /F1 18 Tf 20 100 Td (Shown) Tj ET";
    let bodies = [
        "<< /Type /Catalog /Pages 2 0 R /Metadata 7 0 R /OpenAction << /S /JavaScript \
         /JS (KeptScript) >> /Names << /EmbeddedFiles << /Names [(a) << /Type /Filespec \
         /F (kept.txt) /EF << /F 8 0 R >> >>] >> >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 5 0 R \
         /Metadata 9 0 R /PieceInfo << /App << /Private (PieceSecret) >> >> \
         /Resources << /Font << /F1 4 0 R >> /XObject << /X 10 0 R >> >> >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Title (SecretTitle) >>".to_string(),
        format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{PACKET}\nendstream",
            PACKET.len()
        ),
        "<< /Type /EmbeddedFile /Length 8 >>\nstream\nKeptFile\nendstream".to_string(),
        "<< /Type /Metadata /Subtype /XML /Length 10 >>\nstream\nPageSecret\nendstream".to_string(),
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
         /ColorSpace /DeviceGray /Metadata 11 0 R /Length 1 >>\nstream\n0\nendstream"
            .to_string(),
        "<< /Type /Metadata /Subtype /XML /Length 11 >>\nstream\nImageSecret\nendstream"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in bodies.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 12\n0000000000 65535 f \n");
    for offset in offsets {
        pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    let trailer =
        format!("trailer\n<< /Size 12 /Root 1 0 R /Info 6 0 R >>\nstartxref\n{xref}\n%%EOF\n");
    pdf.extend_from_slice(trailer.as_bytes());
    pdf
}

/// The titles a file gives, and the text of its page.
fn titles_and_text(file: Vec<u8>) -> (Option<String>, Option<String>, String) {
    let doc = PdfDocument::from_bytes(file.clone()).expect("opens");
    let packet = XmpExtractor::extract(&doc).expect("read");
    let text = doc.extract_text(0).expect("text").trim().to_string();
    let info = DocumentEditor::from_bytes(file)
        .and_then(|mut e| e.get_info())
        .expect("info");
    (info.title, packet.and_then(|p| p.dc_title), text)
}

/// Whether an object of the file, its streams decoded, has `text`.
fn holds(file: &[u8], text: &str) -> bool {
    let doc = PdfDocument::from_bytes(file.to_vec()).expect("opens");
    (1..40).any(|id| {
        doc.load_object(ObjectRef::new(id, 0)).is_ok_and(|object| {
            let data = object.decode_stream_data().unwrap_or_default();
            // The debug form of a string object lists its bytes.
            let bytes = format!("{:?}", text.as_bytes());
            String::from_utf8_lossy(&data).contains(text)
                || format!("{object:?}").contains(bytes.trim_matches(['[', ']']))
        })
    })
}

#[test]
fn test_strip_removes_the_title_from_info_and_xmp() {
    let secret = || Some("SecretTitle".to_string());
    assert_eq!(titles_and_text(titled()), (secret(), secret(), "Shown".to_string()));

    let dir = std::env::temp_dir().join(format!("pdfox_cli_strip_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder");
    let (file, output) = (dir.join("titled.pdf"), dir.join("stripped.pdf"));
    // A packet compressed on save would hide from a search of the bytes.
    let saved = DocumentEditor::from_bytes(titled())
        .expect("opens")
        .save_to_bytes_with_options(SaveOptions::full_rewrite())
        .expect("saves");
    let secrets = ["PageSecret", "ImageSecret", "PieceSecret"];
    assert!(secrets.iter().all(|s| holds(&saved, s)));
    std::fs::write(&file, saved).expect("written");
    let run = Command::new(env!("CARGO_BIN_EXE_pdf-oxide"))
        .args(["metadata", "--strip"])
        .arg(&file)
        .arg("--output")
        .arg(&output)
        .output()
        .expect("pdf-oxide runs");
    let stripped = std::fs::read(&output);
    std::fs::remove_dir_all(&dir).expect("removed");

    assert!(run.status.success(), "{run:?}");
    let stripped = stripped.expect("saved");
    assert!(!secrets.iter().any(|s| holds(&stripped, s)));
    // Scripts and attached files are no metadata.
    for kept in ["KeptFile", "KeptScript"] {
        assert!(holds(&stripped, kept), "{kept}");
    }
    assert_eq!(titles_and_text(stripped), (None, None, "Shown".to_string()));
}
