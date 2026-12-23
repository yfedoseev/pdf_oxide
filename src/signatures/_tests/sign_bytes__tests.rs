use super::*;
use crate::signatures::cms_verify::SignerVerify;
use crate::signatures::verify_signer_detached;
use crate::signatures::ByteRangeCalculator;

fn load_test_creds() -> SigningCredentials {
    let cert =
        std::fs::read_to_string("tests/fixtures/test_signing_cert.pem").expect("cert fixture");
    let key = std::fs::read_to_string("tests/fixtures/test_signing_key.pem").expect("key fixture");
    SigningCredentials::from_pem(&cert, &key).expect("creds load")
}

fn minimal_pdf() -> Vec<u8> {
    // A valid single-page PDF with AcroForm stripped to the bare minimum
    // so the scanner tests have something real to work with.
    b"%PDF-1.4\n\
          1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
          2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n\
          3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n\
          xref\n0 4\n0000000000 65535 f \r\n0000000009 00000 n \r\n\
          0000000058 00000 n \r\n0000000115 00000 n \r\n\
          trailer\n<< /Size 4 /Root 1 0 R >>\n\
          startxref\n187\n%%EOF\n"
        .to_vec()
}

#[test]
fn test_patch_byterange_same_length() {
    let text = format!("pre {} post", BR_PLACEHOLDER);
    let original_len = text.len();
    let br = [0i64, 12345, 99999, 200];
    let patched = patch_byterange(text, &br);
    assert_eq!(patched.len(), original_len, "patch must not change text length");
    assert!(!patched.contains(BR_PLACEHOLDER), "placeholder must be replaced");
}

fn hex_decode(s: &str) -> Vec<u8> {
    s.as_bytes()
        .chunks(2)
        .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
        .collect()
}

#[test]
fn test_sign_pdf_bytes_roundtrip() {
    let pdf = minimal_pdf();
    let creds = load_test_creds();
    let opts = SignOptions {
        estimated_size: 16384,
        ..Default::default()
    };

    let signed = sign_pdf_bytes(&pdf, &creds, opts).expect("sign_pdf_bytes must succeed");

    // ── Parse the appended incremental update ─────────────────────
    // The incremental update is appended after the original PDF bytes.
    let tail = &signed[pdf.len()..];
    let tail_str = std::str::from_utf8(tail).unwrap();

    // Parse /ByteRange [...] from the sig dict text
    let br_pos = tail_str
        .find("/ByteRange [")
        .expect("/ByteRange must exist");
    let after_br = &tail_str[br_pos + 12..];
    let end = after_br.find(']').expect("] must follow /ByteRange");
    let nums: Vec<i64> = after_br[..end]
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(nums.len(), 4);
    let byte_range: [i64; 4] = [nums[0], nums[1], nums[2], nums[3]];

    // Validate ByteRange is sane
    assert_eq!(byte_range[0], 0);
    assert!(byte_range[1] > 0);
    assert!(byte_range[2] > byte_range[1]);
    assert!(byte_range[3] > 0);
    assert_eq!(
        byte_range[2] + byte_range[3],
        signed.len() as i64,
        "ByteRange must cover the whole file"
    );

    // ── Extract /Contents hex and decode the CMS blob ─────────────
    let ct_pos = tail_str.find("/Contents <").expect("/Contents must exist");
    let after_ct = &tail_str[ct_pos + 11..]; // skip "/Contents <"
    let close = after_ct.find('>').expect("> must follow /Contents <");
    let hex_str = &after_ct[..close];
    // Use the DER length field to find the exact CMS byte count rather than
    // trimming trailing '0' characters — a CMS whose last real byte is 0x00
    // would be silently truncated by the naive trim approach.
    let cms_len = der_sequence_len_from_hex(hex_str);
    let cms_blob = hex_decode(&hex_str[..cms_len * 2]);

    // ── Extract the signed bytes and verify ───────────────────────
    let signed_content = ByteRangeCalculator::extract_signed_bytes(&signed, &byte_range)
        .expect("extract_signed_bytes must succeed");

    let result = verify_signer_detached(&cms_blob, &signed_content).expect("verify must not error");
    assert_eq!(result, SignerVerify::Valid, "end-to-end PDF signature must verify as Valid");
}

/// Parse + verify the appended signature exactly as a reader would
/// (mirrors `test_sign_pdf_bytes_roundtrip`'s extraction). Returns
/// `(verification, decoded_cms, contents_string)`:
/// - `decoded_cms` — the CMS trimmed to its DER length, for
///   inspecting signed/unsigned attributes (the OID bytes are
///   hex-encoded in `/Contents`, never raw in the file).
/// - `contents_string` — the **full** `/Contents` value incl. the
///   zero-padding (every hex pair decoded), i.e. byte-identical to
///   what a PDF parser stores in `SignatureInfo::contents` and what
///   `classify_pades_level` / `vri_key` hash. Lets the VRI key be
///   checked for write/read parity without an AcroForm.
fn verify_appended_signature(orig_len: usize, signed: &[u8]) -> (SignerVerify, Vec<u8>, Vec<u8>) {
    // Byte-oriented scan: a B-LT file appends *binary* DSS streams
    // after the signature, so the tail is not valid UTF-8 — only
    // the small ASCII `/ByteRange [...]` and `/Contents <...>` runs
    // are. `windows().position()` finds the first match, i.e. the
    // signature appended at `orig_len` (before any DSS increment).
    let tail = &signed[orig_len..];
    let br = tail
        .windows(12)
        .position(|w| w == b"/ByteRange [")
        .expect("/ByteRange");
    let after = &tail[br + 12..];
    let end = after.iter().position(|&b| b == b']').unwrap();
    let n: Vec<i64> = std::str::from_utf8(&after[..end])
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let byte_range = [n[0], n[1], n[2], n[3]];
    let ct = tail
        .windows(11)
        .position(|w| w == b"/Contents <")
        .expect("/Contents");
    let after_ct = &tail[ct + 11..];
    let close = after_ct.iter().position(|&b| b == b'>').unwrap();
    let hex_str = std::str::from_utf8(&after_ct[..close]).unwrap();
    let cms_len = der_sequence_len_from_hex(hex_str);
    let cms = hex_decode(&hex_str[..cms_len * 2]);
    let contents_string = hex_decode(hex_str);
    let content = ByteRangeCalculator::extract_signed_bytes(signed, &byte_range).unwrap();
    let v = verify_signer_detached(&cms, &content).expect("verify must not error");
    (v, cms, contents_string)
}

#[test]
#[cfg(feature = "signatures")]
fn test_sign_pdf_bytes_pades_levels() {
    use crate::signatures::pades::vri_key;
    use crate::signatures::{
        classify_pades_level, read_dss, sign_pdf_bytes_pades, PadesLevel, RevocationMaterial,
        SignatureInfo,
    };

    // Build a `SignatureInfo` carrying just the parsed `/Contents`
    // (all `classify_pades_level` needs) — AcroForm-independent, so
    // it works on the bare `/Type /Sig` object `sign_pdf_bytes`
    // emits (which `enumerate_signatures` deliberately won't surface).
    let info_with = |contents: Vec<u8>| SignatureInfo {
        contents: Some(contents),
        ..Default::default()
    };

    let pdf = minimal_pdf();
    let creds = load_test_creds();
    let mk_opts = || SignOptions {
        estimated_size: 16384,
        ..Default::default()
    };
    let ts: &dyn Fn(&[u8]) -> Result<Vec<u8>> = &|sig| {
        Ok(super::super::timestamp::token_builder::signed_token(
            &creds.certificate,
            &creds.private_key,
            super::super::timestamp::token_builder::OID_CT_TSTINFO,
            &super::super::timestamp::token_builder::tst_info(
                super::super::timestamp::token_builder::ImprintHash::Sha256,
                sig,
            ),
        ))
    };

    // B-B: signs, verifies, and carries the ESS attribute.
    let bb = sign_pdf_bytes_pades(
        &pdf,
        &creds,
        mk_opts(),
        PadesLevel::BB,
        None,
        &RevocationMaterial::default(),
    )
    .expect("B-B sign");
    let (v_bb, cms_bb, contents_bb) = verify_appended_signature(pdf.len(), &bb);
    assert_eq!(v_bb, SignerVerify::Valid);
    // id-aa-signingCertificateV2 = 1.2.840.113549.1.9.16.2.47.
    const ESS_OID: &[u8] = &[
        0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x09, 0x10, 0x02, 0x2F,
    ];
    // The ESS OID lives in the *decoded* CMS (hex-encoded in the PDF).
    assert!(
        cms_bb.windows(ESS_OID.len()).any(|w| w == ESS_OID),
        "B-B CMS carries the ESS signing-certificate-v2 attribute"
    );
    // No timestamp attr ⇒ classifies as plain B-B.
    assert_eq!(classify_pades_level(&info_with(contents_bb), None), PadesLevel::BB);

    // B-T without a timestamper → fail-closed Unsupported.
    assert!(matches!(
        sign_pdf_bytes_pades(
            &pdf,
            &creds,
            mk_opts(),
            PadesLevel::BT,
            None,
            &RevocationMaterial::default()
        ),
        Err(Error::Unsupported(_))
    ));

    // B-T: signs with the timestamp attr, still verifies, classifies BT.
    let bt = sign_pdf_bytes_pades(
        &pdf,
        &creds,
        mk_opts(),
        PadesLevel::BT,
        Some(ts),
        &RevocationMaterial::default(),
    )
    .expect("B-T sign");
    let (v_bt, cms_bt, contents_bt) = verify_appended_signature(pdf.len(), &bt);
    assert_eq!(v_bt, SignerVerify::Valid);
    // id-aa-signatureTimeStampToken = 1.2.840.113549.1.9.16.2.14 —
    // the B-T unsigned attr must be spliced into the SignerInfo.
    const TS_OID: &[u8] = &[
        0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x09, 0x10, 0x02, 0x0E,
    ];
    assert!(
        cms_bt.windows(TS_OID.len()).any(|w| w == TS_OID),
        "B-T CMS carries the signature-time-stamp unsigned attribute"
    );
    // The timestamp attr present (no DSS) ⇒ classifies as B-T.
    assert_eq!(classify_pades_level(&info_with(contents_bt), None), PadesLevel::BT);

    // B-LT: B-T + a DSS appended as a 2nd incremental update.
    let material = RevocationMaterial {
        certificates: vec![creds.certificate.clone()],
        ..RevocationMaterial::default()
    };
    let blt = sign_pdf_bytes_pades(&pdf, &creds, mk_opts(), PadesLevel::BLt, Some(ts), &material)
        .expect("B-LT sign");
    // The DSS is an append-only 2nd incremental update (I2): the
    // B-T signature's own /ByteRange self-delimits the bytes it
    // signed (the DSS append falls outside it), so the signature
    // still verifies within the full B-LT file — I1. (Slicing to
    // `bt.len()` would be wrong: `bt` and `blt` are separate sign
    // calls whose `/M` signing time differs byte-for-byte.)
    assert!(blt.len() > bt.len());
    let (v_blt, _cms_blt, contents_blt) = verify_appended_signature(pdf.len(), &blt);
    assert_eq!(
        v_blt,
        SignerVerify::Valid,
        "I1: the B-T signature still verifies in the full B-LT file"
    );
    let doc_blt = crate::document::PdfDocument::from_bytes(blt).unwrap();
    let dss = read_dss(&doc_blt)
        .expect("read_dss ok")
        .expect("DSS present after B-LT");
    assert_eq!(dss.certificates, vec![creds.certificate.clone()]);
    // Write/read VRI-key parity: the DSS must carry a /VRI entry
    // keyed by SHA-1 of the *exact* /Contents bytes a reader parses
    // — proving the write-side key (computed in `sign_pdf_bytes_pades`
    // over the padded contents) equals the read-side key.
    let key = vri_key(&contents_blt).expect("provider supports SHA-1");
    assert!(
        dss.vri_for(&key).is_some(),
        "DSS /VRI is keyed by SHA-1(/Contents) — write/read parity"
    );
    // …and the public read API agrees: timestamp attr + matching
    // VRI ⇒ B-LT.
    assert_eq!(
        classify_pades_level(&info_with(contents_blt), Some(&dss)),
        PadesLevel::BLt,
        "signature classifies as B-LT with the DSS+VRI present"
    );

    // B-LTA: B-LT + a /DocTimeStamp (ETSI.RFC3161) over the whole
    // file *including* the DSS, as a 3rd incremental update.
    let blta = sign_pdf_bytes_pades(&pdf, &creds, mk_opts(), PadesLevel::BLta, Some(ts), &material)
        .expect("B-LTA sign");
    // The B-T signature still verifies — its ByteRange self-delimits;
    // the DSS and DocTimeStamp appends fall outside it.
    let (v_blta, _, _) = verify_appended_signature(pdf.len(), &blta);
    assert_eq!(v_blta, SignerVerify::Valid, "B-LTA: original sig still valid");
    // The archival document timestamp object is present…
    assert!(
        crate::signatures::has_document_timestamp(&blta),
        "B-LTA carries a /DocTimeStamp ETSI.RFC3161 object"
    );
    // …and it is appended *after* the DSS (so it covers it).
    let dts_pos = blta
        .windows(13)
        .position(|w| w == b"/DocTimeStamp")
        .expect("/DocTimeStamp present");
    let dss_pos = blta
        .windows(4)
        .position(|w| w == b"/DSS")
        .expect("/DSS present");
    assert!(dss_pos < dts_pos, "DocTimeStamp is appended after the DSS");

    // Fail-closed: B-LTA without a timestamper is Unsupported.
    assert!(matches!(
        sign_pdf_bytes_pades(&pdf, &creds, mk_opts(), PadesLevel::BLta, None, &material),
        Err(Error::Unsupported(_))
    ));
}

// ── Finding 7 regression: non-ASCII metadata must not be raw UTF-8 ───────

#[test]
fn test_pdf_text_hex_ascii_roundtrip() {
    // ASCII stays as PDFDocEncoding bytes (no BOM).
    let h = pdf_text_hex("Hello");
    assert!(h.starts_with('<') && h.ends_with('>'));
    let bytes = hex_decode(&h[1..h.len() - 1]);
    assert_eq!(bytes, b"Hello");
}

#[test]
fn test_pdf_text_hex_latin1_no_bom() {
    // "é" is U+00E9 — within PDFDocEncoding range → single byte 0xE9, no BOM.
    let h = pdf_text_hex("é");
    let bytes = hex_decode(&h[1..h.len() - 1]);
    assert_eq!(bytes, &[0xE9], "PDFDocEncoding for é must be 0xE9, not multi-byte UTF-8");
}

#[test]
fn test_pdf_text_hex_portuguese_reason() {
    // Regression guard: "Aprovado Lógico" — contains ó (U+00F3).
    // Must NOT emit the raw UTF-8 bytes 0xC3 0xB3 for ó.
    let h = pdf_text_hex("Aprovado Lógico");
    let bytes = hex_decode(&h[1..h.len() - 1]);
    // PDFDocEncoding: ó → 0xF3 (single byte), not 0xC3 0xB3 (UTF-8).
    assert!(
        !bytes.windows(2).any(|w| w == [0xC3, 0xB3]),
        "raw UTF-8 bytes for ó must not appear; got {:X?}",
        bytes
    );
    // ó must appear as its PDFDocEncoding byte 0xF3.
    assert!(bytes.contains(&0xF3), "PDFDocEncoding 0xF3 for ó must be present");
}

#[test]
fn test_pdf_text_hex_cjk_uses_utf16be_bom() {
    // CJK characters trigger UTF-16BE with leading BOM 0xFE 0xFF.
    let h = pdf_text_hex("中文");
    let bytes = hex_decode(&h[1..h.len() - 1]);
    assert_eq!(&bytes[..2], &[0xFE, 0xFF], "UTF-16BE BOM must be present for CJK");
}

#[test]
fn test_sign_metadata_non_ascii_encoded_in_sig_dict() {
    // End-to-end: signature dict text must contain hex-encoded metadata,
    // never raw multi-byte UTF-8 sequences for non-ASCII characters.
    let pdf = minimal_pdf();
    let creds = load_test_creds();
    let opts = SignOptions {
        reason: Some("Aprovado Lógico".to_string()), // ó = U+00F3
        location: Some("São Paulo".to_string()),     // ã = U+00E3, ~ ã
        name: Some("中文签名人".to_string()),
        estimated_size: 8192,
        ..Default::default()
    };

    let signed = sign_pdf_bytes(&pdf, &creds, opts).expect("sign must succeed");
    let tail = &signed[pdf.len()..];

    // The sig dict is written as UTF-8 text around hex strings, so we can
    // search the raw bytes for /Reason <...> etc.
    let tail_str = std::str::from_utf8(tail).unwrap();

    // Must contain hex string syntax (angle brackets) for /Reason.
    let reason_hex = tail_str.contains("/Reason <");
    let location_hex = tail_str.contains("/Location <");
    let name_hex = tail_str.contains("/Name <");
    assert!(reason_hex, "/Reason must use hex string syntax");
    assert!(location_hex, "/Location must use hex string syntax");
    assert!(name_hex, "/Name must use hex string syntax");

    // Raw UTF-8 encoding of ó is 0xC3 0xB3 — must NOT appear in the dict.
    let c3b3 = tail.windows(2).any(|w| w == [0xC3, 0xB3]);
    assert!(!c3b3, "raw UTF-8 bytes for ó must not appear in signed output");
}
