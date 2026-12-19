//! Names with 8-bit bytes keep their identity.
//!
//! "A name is … a sequence of any characters (8-bit values) except null",
//! and a byte outside the regular range may be written raw or as `#XX`
//! (ISO 32000-1:2008 §7.3.5); `/N#E9` and `/N` followed by the raw byte 0xE9
//! are the same name. The lexer emptied a name holding any byte that was not
//! valid UTF-8 and decoded `#XX` to the Latin-1 character instead of the byte,
//! and the content-stream parser did not decode `#XX` at all, so the two
//! spellings — and a resource key and the content operator naming it — were
//! different names.

use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

fn pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut v = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    v.extend_from_slice(data);
    v.extend_from_slice(b"\nendstream");
    v
}

/// A catalog key spelled with the raw byte is the name a value spells `#E9`.
#[test]
fn test_raw_and_escaped_spellings_are_one_name() {
    let bytes = pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R /Caf\xE9 1 /Which /Caf#E9 /Other /X#E9#00 >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_vec(),
    ]);
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let catalog = doc.catalog().unwrap();
    let dict = catalog.as_dict().unwrap();
    let Some(Object::Name(which)) = dict.get("Which") else {
        panic!("no /Which name: {dict:?}")
    };
    assert!(!which.is_empty() && which != "Caf");
    assert!(
        dict.contains_key(which.as_str()),
        "raw key and {which:?} differ: {:?}",
        dict.keys()
    );
}

/// An image named with the raw byte in the content stream is the resource
/// keyed `#E9`.
#[test]
fn test_a_content_operand_finds_its_resource() {
    let content = b"q 100 0 0 100 100 600 cm /Im\xE9 Do Q";
    let bytes = pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /XObject << /Im#E9 5 0 R >> >> >>"
            .to_vec(),
        stream("", content),
        stream(
            "/Type /XObject /Subtype /Image /Width 48 /Height 48 /ColorSpace /DeviceGray \
             /BitsPerComponent 8",
            &[0x80; 48 * 48],
        ),
    ]);
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    assert_eq!(doc.extract_images(0).unwrap().len(), 1, "the image was not found by name");
}
