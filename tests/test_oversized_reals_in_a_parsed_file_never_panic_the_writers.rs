//! A number in an untrusted file can be far larger than the float range.
//! ISO 32000-1 sets no limit on how a writer spells a real beyond forbidding
//! exponents, so a finite value past the float range is written as the exact
//! plain decimal and read back; only NaN and infinity cannot be written. No
//! writer that serialises parsed objects may panic or fail the whole document
//! over such a number.

mod common;

use common::{obj, stream};
use pdf_oxide::object::Object;
use pdf_oxide::parser::parse_object;
use pdf_oxide::writer::ObjectSerializer;
use pdf_oxide::PdfDocument;

/// 1e39 as a real token: a 1 and 39 zeros, with a decimal point. The lexer
/// reads it as a finite real, past the largest 32-bit float.
fn big_real_token() -> String {
    format!("1{}.0", "0".repeat(39))
}

/// The same value as an integer token without a decimal point; past the
/// 64-bit range the lexer saturates it to an integer.
#[cfg(any(feature = "signatures", feature = "rendering"))]
fn big_integer_token() -> String {
    "9".repeat(400)
}

/// One page; it, the information dictionary and the trailer carry `literal`.
fn document(literal: &str) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        &format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R /Huge {literal} >>"),
    );
    stream(&mut buf, &mut off, 4, b"");
    obj(&mut buf, &mut off, 5, &format!("<< /Title (Doc) /Huge {literal} >>"));
    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size 6 /Root 1 0 R /Info 5 0 R /Extra {literal} >>\n\
             startxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    buf
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

#[test]
fn test_the_lexer_reads_the_big_token_as_a_finite_real() {
    let (_, parsed) = parse_object(big_real_token().as_bytes()).expect("parse");
    match parsed {
        Object::Real(r) => assert!(r.is_finite() && r > f64::from(f32::MAX), "{r}"),
        other => panic!("not a real: {other:?}"),
    }
}

#[test]
fn test_a_real_beyond_the_float_range_is_written_as_its_plain_decimal() {
    let serializer = ObjectSerializer::new();
    let (_, parsed) = parse_object(big_real_token().as_bytes()).expect("parse");
    let text = serializer.try_serialize(&parsed).expect("finite value");
    assert_eq!(String::from_utf8(text.clone()).unwrap(), big_real_token());
    let (_, again) = parse_object(&text).expect("reparse");
    assert_eq!(again, parsed);
    // A negative one too.
    let negative = serializer
        .try_serialize(&Object::Real(-1e300))
        .expect("finite");
    let negative = String::from_utf8(negative).unwrap();
    assert!(negative.starts_with("-1") && negative.ends_with(".0"));
    assert!(!negative.contains(['e', 'E']));
}

#[test]
fn test_only_nan_and_infinity_are_refused() {
    let serializer = ObjectSerializer::new();
    for v in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let dict = Object::Dictionary([("X".to_string(), Object::Real(v))].into());
        assert!(serializer.try_serialize(&dict).is_err());
        assert!(serializer.try_serialize_indirect(1, 0, &dict).is_err());
        assert!(serializer.serialize_to_string(&dict).is_err());
    }
}

#[test]
fn test_editor_full_rewrite_keeps_a_big_real() {
    let mut editor =
        pdf_oxide::editor::DocumentEditor::from_bytes(document(&big_real_token())).expect("open");
    editor.set_title("Retitled");
    let saved = editor
        .save_to_bytes()
        .expect("save must not fail over a big real");
    assert!(contains(&saved, &big_real_token()), "the value is written in full");
    PdfDocument::from_bytes(saved).expect("reload");
}

#[cfg(feature = "signatures")]
#[test]
fn test_signing_a_file_with_a_big_real_in_its_trailer_keeps_it() {
    use pdf_oxide::signatures::{sign_pdf_bytes, SignOptions, SigningCredentials};
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    let credentials = SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12");
    for literal in [big_real_token(), big_integer_token()] {
        let signed = sign_pdf_bytes(&document(&literal), &credentials, SignOptions::default())
            .expect("signing must not fail over a big number");
        PdfDocument::from_bytes(signed.clone()).expect("reload");
        if literal == big_real_token() {
            assert!(contains(&signed, &format!("/Extra {literal}")));
        }
    }
}

#[cfg(feature = "rendering")]
#[test]
fn test_flattening_a_file_with_a_big_real_in_its_info_keeps_it() {
    for literal in [big_real_token(), big_integer_token()] {
        let doc = PdfDocument::from_bytes(document(&literal)).expect("parse");
        let flat = pdf_oxide::rendering::flatten_to_images(&doc, 36)
            .expect("flattening must not fail over a big number");
        if literal == big_real_token() {
            assert!(contains(&flat, &literal));
        }
    }
}
