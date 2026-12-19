//! A classic trailer whose dictionary nests another dictionary is read to
//! its own closing `>>`, and a trailer that stops short is not taken for a
//! whole one.
//!
//! ISO 32000-1:2008 §7.5.5 makes the trailer "the keyword trailer followed
//! by a dictionary" and puts no limit on what that dictionary holds; a
//! writer that carries `/DecodeParms<</Columns 7/Predictor 12>>` in it is
//! conforming, and an encrypted file's `/ID` strings are arbitrary bytes.
//! The reader cut the trailer text fifty bytes after the *first* `>>` after
//! the keyword — the nested dictionary's — so the text ended inside the
//! second `/ID` string, and every entry after the nested dictionary was
//! lost: `/Encrypt` among them, which made an AES-encrypted test file
//! read as plain and its content stream fail to inflate.
//!
//! The same file showed the second half: once an unterminated string reads
//! to the end of the data, the truncated trailer parsed as a
//! dictionary of five keys and the recovery paths that used to find
//! `/Encrypt` never ran. A trailer text that does not end in `>>` is not a
//! trailer dictionary.
//!
//! The observable used here is `/Info`, placed after the nested dictionary
//! and after `/ID` strings that carry `>>`, `(` and `\` bytes.

use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

fn document(trailer_body: &str) -> Vec<u8> {
    let mut out: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut off = Vec::new();
    for (num, body) in [
        (1, "<</Type/Catalog/Pages 2 0 R>>"),
        (2, "<</Type/Pages/Kids[3 0 R]/Count 1>>"),
        (3, "<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]>>"),
        (4, "<</Title(Nested trailer)>>"),
    ] {
        off.push(out.len());
        out.extend_from_slice(format!("{num} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for o in &off {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(b"trailer\n");
    out.extend_from_slice(trailer_body.as_bytes());
    out.extend_from_slice(format!("\nstartxref\n{xref}\n%%EOF\n").as_bytes());
    out
}

fn title(pdf: Vec<u8>) -> Option<String> {
    let doc = PdfDocument::from_bytes(pdf).expect("parses");
    let Object::Dictionary(trailer) = doc.trailer() else {
        return None;
    };
    let info = trailer.get("Info")?;
    let info = doc.resolve_object(info).ok()?;
    let dict = info.as_dict()?;
    match dict.get("Title")? {
        Object::String(s) => Some(String::from_utf8_lossy(s).into_owned()),
        _ => None,
    }
}

#[test]
fn test_premise_a_flat_trailer_yields_its_info() {
    let pdf = document("<</Size 5/Root 1 0 R/Info 4 0 R>>");
    assert_eq!(title(pdf).as_deref(), Some("Nested trailer"));
}

#[test]
fn test_entries_after_a_nested_dictionary_are_read() {
    // The nested dictionary's `>>` comes first; /Info follows it, behind two
    // 32-byte /ID strings — the shape of an encrypted file's trailer — whose
    // bytes include `>>`, `(` and a backslash.
    let id = "(ab>>cd\\(ef0123456789abcdef0123456789)(\\(gh>>ij0123456789abcdef0123456789)";
    let pdf = document(&format!(
        "<</Type/XRef/DecodeParms<</Columns 7/Predictor 12>>/Root 1 0 R \
         /ID[{id}]/Info 4 0 R/Size 5>>"
    ));
    assert_eq!(title(pdf).as_deref(), Some("Nested trailer"));
}

#[test]
fn test_a_trailer_cut_inside_a_string_is_not_a_trailer() {
    // No closing `>>` anywhere: the reader must not accept the fragment as
    // the trailer dictionary and report an /Info it never saw — nor panic.
    let pdf = document("<</Type/XRef/Root 1 0 R /ID[(ab");
    let doc = PdfDocument::from_bytes(pdf).expect("parses by reconstruction");
    if let Object::Dictionary(trailer) = doc.trailer() {
        assert!(
            trailer.get("Info").is_none(),
            "a truncated trailer must not be accepted whole: {:?}",
            trailer.keys().collect::<Vec<_>>()
        );
    }
    assert_eq!(doc.page_count().expect("pages"), 1);
}

/// An AES-128 file whose trailer is rewritten into a real producer's shape: a
/// nested `/DecodeParms` dictionary first, and the two `/ID` strings as
/// literal strings of raw bytes rather than hex. The bytes are what an
/// encryption key is derived from; read through a lossy UTF-8 view they
/// authenticate nothing.
#[cfg(legacy_crypto)]
fn encrypted_with_a_nested_dict_and_literal_id_trailer() -> Vec<u8> {
    use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
    use pdf_oxide::writer::{DocumentBuilder, PageSize};

    let plain = {
        let mut b = DocumentBuilder::new();
        {
            let page = b.page(PageSize::Letter);
            page.at(72.0, 720.0).text("Only can print").done();
        }
        b.build().expect("plain")
    };
    let mut editor = DocumentEditor::from_bytes(plain).expect("open");
    let config = EncryptionConfig::new("", "owner").with_algorithm(EncryptionAlgorithm::Aes128);
    let bytes = editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .expect("encrypt");

    // Rewrite the trailer: `/ID [<hex> <hex>]` → `/ID[(raw)(raw)]`, and a
    // nested dictionary as the first entry. Byte offsets throughout: the
    // body holds encrypted binary.
    let find = |pat: &[u8], from: usize| -> usize {
        bytes[from..]
            .windows(pat.len())
            .position(|w| w == pat)
            .map(|p| p + from)
            .unwrap_or_else(|| panic!("{:?} not found", String::from_utf8_lossy(pat)))
    };
    let t = {
        let mut last = 0;
        let mut from = 0;
        while let Some(p) = bytes[from..].windows(7).position(|w| w == b"trailer") {
            last = p + from;
            from = last + 7;
        }
        last
    };
    let dict_open = find(b"<<", t) + 2;
    let id_start = find(b"/ID", t);
    let id_end = find(b"]", id_start) + 1;
    let id_text = String::from_utf8_lossy(&bytes[id_start..id_end]).into_owned();
    let hexes: Vec<Vec<u8>> = id_text
        .split('<')
        .skip(1)
        .map(|h| {
            let h = &h[..h.find('>').expect(">")];
            (0..h.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&h[i..i + 2], 16).expect("hex"))
                .collect()
        })
        .collect();
    assert_eq!(hexes.len(), 2, "two /ID strings");
    let literal = |raw: &[u8]| -> Vec<u8> {
        let mut out = vec![b'('];
        for &c in raw {
            // §7.3.4.2: an unescaped end-of-line in a literal string reads as
            // a single line feed, so a carriage return in the (random) /ID
            // bytes is written as an escape to come back unchanged.
            match c {
                b'\r' => out.extend_from_slice(b"\\r"),
                b'\n' => out.extend_from_slice(b"\\n"),
                b'(' | b')' | b'\\' => out.extend_from_slice(&[b'\\', c]),
                _ => out.push(c),
            }
        }
        out.push(b')');
        out
    };
    let mut out = bytes[..dict_open].to_vec();
    out.extend_from_slice(b"/DecodeParms<</Columns 7/Predictor 12>>");
    out.extend_from_slice(&bytes[dict_open..id_start]);
    out.extend_from_slice(b"/ID[");
    out.extend_from_slice(&literal(&hexes[0]));
    out.extend_from_slice(&literal(&hexes[1]));
    out.extend_from_slice(b"]");
    out.extend_from_slice(&bytes[id_end..]);
    out
}

// Revision 4 security needs the legacy algorithms (MD5, RC4).
#[cfg(legacy_crypto)]
#[test]
fn test_an_encrypted_file_with_binary_id_strings_behind_a_nested_dictionary_decrypts() {
    let doc = PdfDocument::from_bytes(encrypted_with_a_nested_dict_and_literal_id_trailer())
        .expect("parses");
    assert!(doc.is_encrypted(), "the /Encrypt entry behind the nested dictionary is seen");
    assert!(doc.authenticate(b"").expect("authenticate"), "the empty user password opens it");
    let text = doc.extract_text(0).expect("extracts");
    assert!(text.contains("Only can print"), "{text:?}");
}
