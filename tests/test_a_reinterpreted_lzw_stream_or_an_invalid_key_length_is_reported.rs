//! LZW streams read through a recovery, and an encryption key length outside
//! its range, are reported.
//!
//! ISO 32000-1:2008 §7.4.4.2, Table 8: `/EarlyChange` (default 1) says when
//! the LZW code length grows. A stream that decodes only under the other
//! switch was accepted with a log line only, and a stream with an invalid code
//! part-way through lost everything, the text decoded before that code too.
//! Both are kept now, with a structured warning.
//!
//! §7.6.1, Table 20: at versions 2 and 3 `/Length` is a multiple of 8 from 40
//! to 128. `/Length 0` derived an empty key, and the document read as locked
//! by a wrong password.

mod common;

use common::{obj, write_xref};
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

/// One page whose content stream is `encoded`, labelled `/LZWDecode` with no
/// parameters, so `/EarlyChange` takes its default of 1.
fn page(encoded: &[u8]) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    off[4] = buf.len();
    buf.extend_from_slice(
        format!("4 0 obj\n<< /Length {} /Filter /LZWDecode >>\nstream\n", encoded.len()).as_bytes(),
    );
    buf.extend_from_slice(encoded);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

/// Nine-bit codes, MSB first, padded with zero bits.
fn nine_bit_codes(codes: &[u16]) -> Vec<u8> {
    let bits: Vec<bool> = codes
        .iter()
        .flat_map(|&c| (0..9).rev().map(move |b| c >> b & 1 == 1))
        .collect();
    bits.chunks(8)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(0u8, |acc, (i, &b)| acc | (u8::from(b) << (7 - i)))
        })
        .collect()
}

/// The page's text and its structured warnings of `category` that mention
/// `needle`.
fn read(pdf: Vec<u8>, category: WarningCategory, needle: &str) -> (String, Vec<String>) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let text = doc.extract_text(0).unwrap();
    let reports = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.category == category && w.message.contains(needle))
        .map(|w| w.message)
        .collect();
    (text, reports)
}

/// Lines of distinct text: enough for the LZW table to pass 511 entries, so
/// the code-size switch matters.
fn long_content() -> String {
    let mut s = String::from("BT /F1 9 Tf 50 760 Td 11 TL\n");
    for i in 0..40 {
        s.push_str(&format!(
            "(Line {i:02} quartz {} vex {} jump {}) Tj T*\n",
            i * 7919 % 1000,
            i * 104729 % 997,
            i * 31
        ));
    }
    s.push_str("ET");
    s
}

#[test]
fn test_an_lzw_stream_read_with_the_other_code_size_switch_is_reported() {
    // Coded with the late switch (/EarlyChange 0), declared as the default.
    let late = weezl::encode::Encoder::new(weezl::BitOrder::Msb, 8)
        .encode(long_content().as_bytes())
        .unwrap();
    let (text, reports) = read(page(&late), WarningCategory::SpecViolation, "LZWDecode");
    assert!(text.contains("Line 39 quartz"), "{text:?}");
    assert!(
        !reports.is_empty(),
        "an LZW stream that only decodes under the undeclared switch was read with no report"
    );
}

#[test]
fn test_an_lzw_stream_broken_by_a_bad_code_keeps_what_was_decoded_and_reports_it() {
    // CLEAR, a text object as one literal code per byte, then a code past
    // the table, then a second text object.
    let mut codes = vec![256u16];
    codes.extend(
        b"BT /F1 18 Tf 72 700 Td (Kept words) Tj ET\n"
            .iter()
            .map(|&b| u16::from(b)),
    );
    codes.push(500);
    codes.extend(b"BT (Lost) Tj ET".iter().map(|&b| u16::from(b)));
    codes.push(257);
    let (text, reports) =
        read(page(&nine_bit_codes(&codes)), WarningCategory::ContentSkipped, "LZWDecode");
    assert!(
        text.contains("Kept words"),
        "the text decoded before the bad code was dropped: {text:?}"
    );
    assert!(!text.contains("Lost"), "{text:?}");
    assert!(!reports.is_empty(), "the lost rest of the stream was not reported");
}

/// **The control.** A stream coded with the declared switch reads with no
/// report.
#[test]
fn test_an_lzw_stream_under_its_declared_switch_is_not_reported() {
    let early = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
        .encode(long_content().as_bytes())
        .unwrap();
    let doc = PdfDocument::from_bytes(page(&early)).unwrap();
    assert!(doc.extract_text(0).unwrap().contains("Line 39 quartz"));
    let lzw: Vec<_> = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.message.contains("LZWDecode"))
        .collect();
    assert!(lzw.is_empty(), "{lzw:?}");
}

#[cfg(legacy_crypto)]
mod key_length {
    use super::*;
    use md5::{Digest, Md5};
    use pdf_oxide::encryption::{
        compute_encryption_key, compute_owner_password_hash, compute_user_password_hash,
    };

    fn rc4(key: &[u8], data: &[u8]) -> Vec<u8> {
        let mut s: Vec<u8> = (0..=255).collect();
        let mut j = 0usize;
        for i in 0..256 {
            j = (j + s[i] as usize + key[i % key.len()] as usize) % 256;
            s.swap(i, j);
        }
        let (mut i, mut j) = (0usize, 0usize);
        data.iter()
            .map(|b| {
                i = (i + 1) % 256;
                j = (j + s[i] as usize) % 256;
                s.swap(i, j);
                b ^ s[(s[i] as usize + s[j] as usize) % 256]
            })
            .collect()
    }

    /// Algorithm 1: the key for object `num`, generation 0.
    fn object_key(file_key: &[u8], num: u32) -> Vec<u8> {
        let mut h = Md5::new();
        h.update(file_key);
        h.update(&num.to_le_bytes()[..3]);
        h.update([0u8, 0]);
        h.finalize()[..(file_key.len() + 5).min(16)].to_vec()
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02X}")).collect()
    }

    /// A one-page file encrypted with RC4 at `/V 2 /R 3` under a 40-bit key,
    /// its encryption dictionary declaring `/Length {length}`.
    fn encrypted_with_declared_length(length: i64) -> Vec<u8> {
        let file_id = b"0123456789abcdef";
        let permissions = -4i32;
        let owner = compute_owner_password_hash(b"owner", b"", 3, 5).unwrap();
        let key = compute_encryption_key(b"", &owner, permissions, file_id, 3, 5, true).unwrap();
        let user = compute_user_password_hash(&key, file_id, 3).unwrap();
        let content = rc4(&object_key(&key, 4), b"BT /F1 24 Tf 72 700 Td (Default key) Tj ET");

        let mut buf = b"%PDF-1.4\n".to_vec();
        let mut off = vec![0usize; 7];
        obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
        obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
        obj(
            &mut buf,
            &mut off,
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>",
        );
        off[4] = buf.len();
        buf.extend_from_slice(
            format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes(),
        );
        buf.extend_from_slice(&content);
        buf.extend_from_slice(b"\nendstream\nendobj\n");
        obj(&mut buf, &mut off, 5, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
        obj(
            &mut buf,
            &mut off,
            6,
            &format!(
                "<< /Filter /Standard /V 2 /R 3 /Length {length} /O <{}> /U <{}> /P {permissions} >>",
                hex(&owner),
                hex(&user)
            ),
        );
        let xref = buf.len();
        buf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
        for o in &off[1..] {
            buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
        }
        let id = hex(file_id);
        buf.extend_from_slice(
            format!(
                "trailer\n<< /Size 7 /Root 1 0 R /Encrypt 6 0 R /ID [<{id}> <{id}>] >>\n\
                 startxref\n{xref}\n%%EOF\n"
            )
            .as_bytes(),
        );
        buf
    }

    #[test]
    fn test_an_out_of_range_key_length_is_read_with_the_default_and_reported() {
        let (text, reports) =
            read(encrypted_with_declared_length(0), WarningCategory::Encryption, "/Length");
        assert!(
            text.contains("Default key"),
            "read with neither the declared nor the default key: {text:?}"
        );
        assert!(!reports.is_empty(), "/Length 0 was replaced with no report");
    }

    /// **The control.** A `/Length` in range is used as declared, with no
    /// report.
    #[test]
    fn test_a_key_length_in_range_is_not_reported() {
        let (text, reports) =
            read(encrypted_with_declared_length(40), WarningCategory::Encryption, "/Length");
        assert!(text.contains("Default key"), "{text:?}");
        assert!(reports.is_empty(), "{reports:?}");
    }
}
