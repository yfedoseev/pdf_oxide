//! An embedded CMap whose program declares `/WMode 1` is vertical in an
//! encrypted file too.
//!
//! Input: a Type0 font whose `/Encoding` is an embedded CMap stream named
//! `/Custom-X` (no `-V` suffix), with no `/WMode` in the stream dictionary and
//! `/WMode 1 def` in the program. The file is encrypted with RC4 (`/V 2 /R 3`,
//! empty user password), so the CMap stream's bytes are encrypted. A control
//! builds the same file unencrypted.
//!
//! Expected: in both files the text runs are vertical (`wmode == 1`). ISO
//! 32000-1:2008 §9.7.5.3 / Table 120: the CMap program's `WMode` decides the
//! writing mode and the dictionary entry is optional; §7.6.2: every stream in
//! an encrypted file is decrypted before it is read. Scanning the still
//! encrypted bytes for `/WMode` finds nothing, and the font is read as
//! horizontal.
#![cfg(legacy_crypto)]

use md5::{Digest, Md5};
use pdf_oxide::encryption::{
    compute_encryption_key, compute_owner_password_hash, compute_user_password_hash,
};
use pdf_oxide::PdfDocument;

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

const CONTENT: &str = "BT /F1 12 Tf 100 700 Td <00010002> Tj ET";

const CMAP: &str = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                    /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> def\n\
                    /CMapName /Custom-X def\n/CMapType 1 def\n/WMode 1 def\n\
                    1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
                    1 begincidrange <0000> <FFFF> 0 endcidrange\n\
                    endcmap CMapName currentdict /CMap defineresource pop end end";

const TOUNICODE: &str = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                         1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
                         2 beginbfchar\n<0001> <4E00>\n<0002> <4E8C>\nendbfchar\n\
                         endcmap CMapName currentdict /CMap defineresource pop end end";

/// The file, RC4-encrypted with a 128-bit key when `encrypted`.
fn pdf(encrypted: bool) -> Vec<u8> {
    let file_id = b"0123456789abcdef";
    let permissions = -4i32;
    let key_bytes = 16;
    let owner = compute_owner_password_hash(b"owner", b"", 3, key_bytes).unwrap();
    let key =
        compute_encryption_key(b"", &owner, permissions, file_id, 3, key_bytes, true).unwrap();
    let user = compute_user_password_hash(&key, file_id, 3).unwrap();

    // Stream bodies and strings are encrypted with their object's key.
    let seal = |num: u32, data: &[u8]| -> Vec<u8> {
        if encrypted {
            rc4(&object_key(&key, num), data)
        } else {
            data.to_vec()
        }
    };
    let string = |num: u32, text: &str| format!("<{}>", hex(&seal(num, text.as_bytes())));
    let stream = |num: u32, dict: &str, data: &str| {
        let body = seal(num, data.as_bytes());
        let mut s = format!("<< {dict} /Length {} >>\nstream\n", body.len()).into_bytes();
        s.extend_from_slice(&body);
        s.extend_from_slice(b"\nendstream");
        s
    };

    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream(4, "", CONTENT),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /Cjk /Encoding 6 0 R \
          /DescendantFonts [7 0 R] /ToUnicode 8 0 R >>"
            .to_vec(),
        stream(6, "/Type /CMap /CMapName /Custom-X", CMAP),
        format!(
            "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /Cjk \
             /CIDSystemInfo << /Registry {} /Ordering {} /Supplement 0 >> \
             /FontDescriptor 9 0 R /DW 1000 >>",
            string(7, "Adobe"),
            string(7, "Identity")
        )
        .into_bytes(),
        stream(8, "", TOUNICODE),
        b"<< /Type /FontDescriptor /FontName /Cjk /Flags 4 /FontBBox [0 -120 1000 880] \
          /ItalicAngle 0 /Ascent 880 /Descent -120 /CapHeight 700 /StemV 80 >>"
            .to_vec(),
    ];
    if encrypted {
        objects.push(
            format!(
                "<< /Filter /Standard /V 2 /R 3 /Length 128 /O <{}> /U <{}> /P {permissions} >>",
                hex(&owner),
                hex(&user)
            )
            .into_bytes(),
        );
    }

    let mut out = b"%PDF-1.4\n".to_vec();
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
    let trailer_extra = if encrypted {
        let id = hex(file_id);
        format!(" /Encrypt {n_enc} 0 R /ID [<{id}> <{id}>]", n_enc = objects.len())
    } else {
        String::new()
    };
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R{trailer_extra} >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    out
}

fn wmodes(encrypted: bool) -> Vec<u8> {
    PdfDocument::from_bytes(pdf(encrypted))
        .unwrap()
        .extract_spans(0)
        .unwrap()
        .iter()
        .map(|s| s.wmode)
        .collect()
}

/// **The control.** Unencrypted, the program's `/WMode 1 def` is read.
#[test]
fn test_the_program_wmode_is_vertical_in_a_plain_file() {
    let w = wmodes(false);
    assert!(!w.is_empty() && w.iter().all(|&m| m == 1), "{w:?}");
}

#[test]
fn test_the_program_wmode_is_vertical_in_an_encrypted_file() {
    let w = wmodes(true);
    assert!(
        !w.is_empty() && w.iter().all(|&m| m == 1),
        "the CMap program says /WMode 1; it must be read after decryption. Got {w:?}"
    );
}
