//! A single corrupted byte inside a page's Flate stream must not stop text
//! extraction from returning.
//!
//! One damaged byte in a compressed content stream can take away a string's
//! closing parenthesis and turn the bytes after it into garbage. The inflated
//! stream then opens a string that the next lines do not close, so the page's
//! operators are read as string bytes until a stray `)` in the garbage ends
//! it. Every reference engine reads such a page in
//! milliseconds and recovers the body text that follows. Text extraction must
//! do the same: return within a bounded time, keep the body, and not print the
//! operators that the unterminated string swallowed (`Tm`, `Tj`, `ET`) as if
//! they were page text.
//!
//! The page is built here: a heading, one line whose string has lost its
//! closing parenthesis, a few lines it swallows, a run of garbage holding a
//! stray `)`, and a body of ordinary lines after it.

use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::io::Write;
use std::sync::mpsc;
use std::time::Duration;

fn deflate(data: &[u8]) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(data).expect("deflate");
    enc.finish().expect("deflate")
}

/// One page whose Flate content stream holds an unterminated string.
fn page_with_an_unterminated_string() -> Vec<u8> {
    let mut content = String::from("BT /F1 12 Tf 1 0 0 1 72 720 Tm (Garden notes) Tj ET\n");
    // The damaged line: its string opens and the byte that closed it is gone.
    content.push_str("BT /F1 12 Tf 1 0 0 1 72 700 Tm (The gate was Tj ET\n");
    // Lines the open string swallows, operators and all.
    for i in 0..3 {
        let y = 690 - i * 4;
        content.push_str(&format!("BT /F1 12 Tf 1 0 0 1 72 {y} Tm (swallowed {i}) Tj ET\n"));
    }
    // Inflated garbage after the damage; its stray `)` ends the open string.
    content.push_str("Pj!}Pj!}) ET\n");
    for i in 0..40 {
        let y = 660 - i * 14;
        content.push_str(&format!(
            "BT /F1 12 Tf 1 0 0 1 72 {y} Tm (The garden gate opens at nine on line {i}) Tj ET\n"
        ));
    }
    let stream = deflate(content.as_bytes());

    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
    ];
    let mut o4 =
        format!("<< /Length {} /Filter /FlateDecode >>\nstream\n", stream.len()).into_bytes();
    o4.extend_from_slice(&stream);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);
    objs.push(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec());

    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for o in &offs {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_a_one_byte_flate_corruption_extracts_in_bounded_time() {
    let bytes = page_with_an_unterminated_string();

    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let doc = pdf_oxide::PdfDocument::from_bytes(bytes).expect("the page still opens");
        let text = doc.extract_text(0).expect("extract_text");
        let _ = tx.send(text);
    });
    let text = rx
        .recv_timeout(Duration::from_secs(30))
        .expect("extract_text did not return within 30 s on a damaged stream");

    assert!(text.contains("Garden notes"), "the line before the damage was lost: {text:?}");
    assert!(
        text.contains("The garden gate opens at nine on line 39"),
        "the body after the corrupted string was lost: {text:?}"
    );
    for op in ["Tj", "Tm", "ET"] {
        assert!(
            !text
                .split_whitespace()
                .any(|w| w.trim_matches(|c: char| !c.is_ascii_alphabetic()) == op),
            "operator {op} swallowed by the unterminated string was printed as text: {text:?}"
        );
    }
}
