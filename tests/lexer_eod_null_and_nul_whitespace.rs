//! Byte-level rules of the lexer and the ASCII filters.
//!
//! ISO 32000-1:2008:
//! - §7.4.2: in ASCIIHexDecode data, `>` is the end-of-data marker; what
//!   follows is not data.
//! - §7.3.7: a dictionary entry whose value is `null` is equivalent to an
//!   absent entry.
//! - §7.2.2, Table 1: NUL (00h) is a white-space character, ignored inside a
//!   hexadecimal string and in ASCII85 data like any other white space.

use pdf_oxide::PdfDocument;

fn file(objects: Vec<Vec<u8>>, trailer_extra: &str) -> Vec<u8> {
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
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R{trailer_extra} >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    out
}

/// A page whose content stream has the dictionary entries `dict` and the
/// stored bytes `data`.
fn page_with_content(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut stream = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    stream.extend_from_slice(data);
    stream.extend_from_slice(b"\nendstream");
    file(
        vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
                .to_vec(),
            stream,
        ],
        "",
    )
}

fn text(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02X}")).collect()
}

#[test]
fn test_ascii_hex_data_ends_at_the_eod_marker() {
    // After `>` comes more hex that would draw a second string; it is not
    // data.
    let shown = hex(b"BT /F1 24 Tf 72 700 Td (Kept) Tj ET");
    let after = hex(b" BT /F1 24 Tf 72 600 Td (Dropped) Tj ET");
    let text = text(page_with_content(
        "/Filter /ASCIIHexDecode",
        format!("{shown}>{after}").as_bytes(),
    ));
    assert!(text.contains("Kept"), "{text:?}");
    assert!(!text.contains("Dropped"), "data after the EOD marker was decoded: {text:?}");
}

#[test]
fn test_stream_with_a_null_f_entry_is_read_from_the_file() {
    // `/F null` is the same as no `/F`: the data is in the file.
    let text = text(page_with_content("/F null", b"BT /F1 24 Tf 72 700 Td (Internal data) Tj ET"));
    assert!(text.contains("Internal data"), "{text:?}");
}

#[test]
fn test_nul_is_white_space_inside_a_hex_string() {
    let pdf = file(
        vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_vec(),
            b"<< /Title <41\x0042\x0043> >>".to_vec(),
        ],
        " /Info 4 0 R",
    );
    let title = PdfDocument::from_bytes(pdf)
        .unwrap()
        .document_info()
        .unwrap()
        .title;
    assert_eq!(title.as_deref(), Some("ABC"));
}

#[test]
fn test_nul_is_white_space_in_ascii85_data() {
    // ASCII85 of the content with a NUL between two groups.
    let content = b"BT /F1 24 Tf 72 700 Td (Base85) Tj ET";
    let mut a85 = Vec::new();
    for (k, chunk) in content.chunks(4).enumerate() {
        let mut block = [0u8; 4];
        block[..chunk.len()].copy_from_slice(chunk);
        let mut n = u32::from_be_bytes(block);
        let mut digits = [0u8; 5];
        for d in digits.iter_mut().rev() {
            *d = (n % 85) as u8 + b'!';
            n /= 85;
        }
        a85.extend_from_slice(&digits[..chunk.len() + 1]);
        if k == 1 {
            a85.push(0);
        }
    }
    a85.extend_from_slice(b"~>");
    let text = text(page_with_content("/Filter /ASCII85Decode", &a85));
    assert!(text.contains("Base85"), "{text:?}");
}
