//! `/EarlyChange` decides when an LZW stream's codes grow a bit.
//!
//! ISO 32000-1:2008 §7.4.4, Table 8: with `/EarlyChange 1` (the default) the
//! code length increases one code early, as TIFF's LZW does; with
//! `/EarlyChange 0` it increases as late as possible, as GIF's does. The
//! decoder never read `/EarlyChange`: it tried the late switch and, when that
//! failed, the early one. A late-switch stream the first attempt rejected
//! (one ending without its end-of-data code, which readers accept) was then
//! read with the early switch, and the page came out empty.

use pdf_oxide::PdfDocument;

/// LZW-encode `data` the way §7.4.4 describes: 8-bit codes, clear (256) at
/// the start and, when `eod` is set, end-of-data (257) at the end, MSB-first,
/// the code length growing from 9 to 12 bits one code early when `early` is
/// set.
fn lzw_encode(data: &[u8], early: bool, eod: bool) -> Vec<u8> {
    use std::collections::HashMap;
    let mut out = Vec::new();
    let (mut acc, mut nbits) = (0u32, 0u32);
    let mut put = |code: u32, width: u32, out: &mut Vec<u8>| {
        acc = (acc << width) | code;
        nbits += width;
        while nbits >= 8 {
            out.push((acc >> (nbits - 8)) as u8);
            nbits -= 8;
            acc &= (1 << nbits) - 1;
        }
    };
    let mut table: HashMap<Vec<u8>, u32> = HashMap::new();
    let reset = |table: &mut HashMap<Vec<u8>, u32>| {
        table.clear();
        for b in 0..=255u32 {
            table.insert(vec![b as u8], b);
        }
    };
    reset(&mut table);
    let mut next = 258u32;
    let width_for = |next: u32| {
        let n = if early { next + 1 } else { next };
        if n > 2048 {
            12
        } else if n > 1024 {
            11
        } else if n > 512 {
            10
        } else {
            9
        }
    };
    put(256, 9, &mut out);
    let mut w: Vec<u8> = Vec::new();
    for &b in data {
        let mut wb = w.clone();
        wb.push(b);
        if table.contains_key(&wb) {
            w = wb;
            continue;
        }
        put(table[&w], width_for(next), &mut out);
        if next < 4094 {
            table.insert(wb, next);
            next += 1;
        } else {
            put(256, width_for(next), &mut out);
            reset(&mut table);
            next = 258;
        }
        w = vec![b];
    }
    if !w.is_empty() {
        put(table[&w], width_for(next), &mut out);
        next += 1;
    }
    if eod {
        put(257, width_for(next), &mut out);
    }
    // Seven zero bits flush a final partial byte; any left over are dropped.
    put(0, 7, &mut out);
    out
}

/// A page whose content stream is `content`, LZW-encoded with the given
/// switch, with or without its end-of-data code, and `/DecodeParms` (none
/// when `parms` is empty).
fn page(content: &str, early: bool, eod: bool, parms: &str) -> Vec<u8> {
    let encoded = lzw_encode(content.as_bytes(), early, eod);
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        {
            let mut s =
                format!("<< /Length {} /Filter /LZWDecode {parms} >>\nstream\n", encoded.len())
                    .into_bytes();
            s.extend_from_slice(&encoded);
            s.extend_from_slice(b"\nendstream");
            s
        },
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// Forty distinct lines of text: enough content for the LZW table to pass
/// 511 and 1023 entries, so the code-length switch matters.
fn content() -> (String, Vec<String>) {
    let mut s = String::from("BT /F1 9 Tf 50 760 Td 11 TL\n");
    let mut lines = Vec::new();
    for i in 0..40 {
        let line = format!(
            "Line {i:02} quartz {} vex {} jump {}",
            i * 7919 % 1000,
            i * 104729 % 997,
            i * 31
        );
        s.push_str(&format!("({line}) Tj T*\n"));
        lines.push(line);
    }
    s.push_str("ET");
    (s, lines)
}

fn assert_reads(pdf: Vec<u8>, lines: &[String]) {
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    for line in lines {
        assert!(text.contains(line.as_str()), "{line:?} missing from:\n{text}");
    }
}

#[test]
fn test_default_early_change_stream_decodes() {
    let (c, lines) = content();
    assert_reads(page(&c, true, true, ""), &lines);
}

#[test]
fn test_explicit_early_change_one_decodes() {
    let (c, lines) = content();
    assert_reads(page(&c, true, true, "/DecodeParms << /EarlyChange 1 >>"), &lines);
}

#[test]
fn test_early_change_zero_decodes() {
    let (c, lines) = content();
    assert_reads(page(&c, false, true, "/DecodeParms << /EarlyChange 0 >>"), &lines);
}

#[test]
fn test_default_stream_without_end_of_data_decodes() {
    let (c, lines) = content();
    assert_reads(page(&c, true, false, ""), &lines);
}

#[test]
fn test_early_change_zero_stream_without_end_of_data_decodes() {
    let (c, lines) = content();
    assert_reads(page(&c, false, false, "/DecodeParms << /EarlyChange 0 >>"), &lines);
}
