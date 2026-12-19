//! Extracting one document must not depend on what was extracted before it.
//!
//! An earlier report's acceptance, verbatim: *"`extract_chars()` for a document must be
//! byte-for-byte and order-for-order identical regardless of which other
//! documents were previously processed in the same process."*
//!
//! The issue has no reproducer — the reporter's files are private — but the
//! plan says the second oracle is buildable without them: *"generate two PDFs
//! that share a `BaseFont` name but differ in `/Widths` and `/Differences`. If
//! that reproduces, the issue is solved without ever seeing the private
//! documents. **Try that before asking.**"* This is that.
//!
//! The shape being hunted is a process-global cache keyed on something a
//! second document can collide with — *"a key that is a font **name** rather
//! than a font **object identity** is the shape that produces exactly this
//! symptom"*. So the two documents below share `/BaseFont /SharedFace` and
//! agree about nothing else: different `/Widths`, different `/Differences`, so
//! the same code renders a different character at a different advance.
//!
//! **Order is the whole experiment, so it runs in child processes.** Reading B
//! to establish its baseline would itself warm any cache, and the second
//! reading could then agree with the first for that reason alone. One child
//! reads B; another reads A and then B. Nothing in the parent touches either.

use std::process::Command;

fn digest(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    format!("{h:016x}")
}

/// A one-page document in a font named `SharedFace`, whose glyph widths and
/// `/Differences` are supplied by the caller.
fn document(width: u32, differences: &str, show: &str) -> Vec<u8> {
    let widths = (32u8..=126)
        .map(|_| width.to_string())
        .collect::<Vec<_>>()
        .join(" ");
    let content = format!("BT /F1 24 Tf 1 0 0 1 60 700 Tm ({show}) Tj ET\n").into_bytes();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /SharedFace \
             /FirstChar 32 /LastChar 126 /Widths [{widths}] \
             /Encoding << /Type /Encoding /BaseEncoding /WinAnsiEncoding \
             /Differences [{differences}] >> >>"
        )
        .into_bytes(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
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

/// Document A: narrow glyphs, and code 65 is `zero`.
fn doc_a() -> Vec<u8> {
    document(300, "65 /zero 66 /one 67 /two", "ABC ABC ABC")
}

/// Document B: the same `/BaseFont`, wide glyphs, and code 65 is `X`.
fn doc_b() -> Vec<u8> {
    document(900, "65 /X 66 /Y 67 /Z", "ABC ABC ABC")
}

/// Everything observable about a reading of B: its text, and the geometry of
/// its glyphs — a width cache collision moves the boxes even when the
/// characters survive.
fn read_b() -> String {
    use pdf_oxide::PdfDocument;
    let doc = PdfDocument::from_bytes(doc_b()).expect("open B");
    let text = doc.extract_text(0).expect("extract_text");
    let chars = doc.extract_chars(0).expect("extract_chars");
    let geometry: String = chars
        .iter()
        .map(|c| format!("{}:{:.3}:{:.3};", c.char, c.bbox.x, c.bbox.width))
        .collect();
    format!("{}|{}|{}", digest(text.as_bytes()), digest(geometry.as_bytes()), chars.len())
}

#[test]
#[ignore]
fn test_child_reads_b_alone() {
    println!("OBSERVATION {}", read_b());
}

#[test]
#[ignore]
fn test_child_reads_a_then_b() {
    use pdf_oxide::PdfDocument;
    let a = PdfDocument::from_bytes(doc_a()).expect("open A");
    let _ = a.extract_text(0).expect("extract A");
    let _ = a.extract_chars(0).expect("chars A");
    drop(a);
    println!("OBSERVATION {}", read_b());
}

/// The child test's name as this binary lists it: its path below the crate
/// root, the bare name when this file is a test crate of its own and
/// `<file>::<name>` when it is a module of a larger test binary.
fn harness_name(name: &str) -> String {
    match module_path!().split_once("::") {
        Some((_, module)) => format!("{module}::{name}"),
        None => name.to_string(),
    }
}

fn child(name: &str) -> String {
    let exe = std::env::current_exe().expect("current_exe");
    let out = Command::new(exe)
        .args(["--exact", &harness_name(name), "--ignored", "--nocapture"])
        .output()
        .expect("spawn child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    stdout
        .lines()
        .find_map(|l| l.strip_prefix("OBSERVATION "))
        .unwrap_or_else(|| {
            panic!(
                "child {name} produced no observation.\nstdout:\n{stdout}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stderr)
            )
        })
        .to_string()
}

/// The premise: the two documents really do disagree, so a cache that keyed on
/// the shared `/BaseFont` name would have something to get wrong. Without this
/// the isolation test could pass because the documents are the same.
#[test]
fn test_two_documents_share_a_font_name_and_nothing_else() {
    use pdf_oxide::PdfDocument;
    let a = PdfDocument::from_bytes(doc_a()).expect("open A");
    let b = PdfDocument::from_bytes(doc_b()).expect("open B");
    let ta = a.extract_text(0).expect("A text");
    let tb = b.extract_text(0).expect("B text");
    assert_ne!(
        ta.trim(),
        tb.trim(),
        "the fixtures must differ through their /Differences: {ta:?} vs {tb:?}"
    );
    let ca = a.extract_chars(0).expect("A chars");
    let cb = b.extract_chars(0).expect("B chars");
    let wa = ca.first().map(|c| c.bbox.width).unwrap_or_default();
    let wb = cb.first().map(|c| c.bbox.width).unwrap_or_default();
    assert!(
        (wa - wb).abs() > 1.0,
        "the fixtures must differ through their /Widths: {wa} vs {wb}"
    );
}

/// The oracle.
#[test]
fn test_reading_another_document_first_does_not_change_this_one() {
    let alone = child("test_child_reads_b_alone");
    let after_a = child("test_child_reads_a_then_b");
    assert_eq!(
        alone, after_a,
        "reading a document that shares a /BaseFont name changed the reading \
         of this one — a process-global cache is keyed on the font name rather \
         than on the font's object identity"
    );
}

/// And the reading is stable when the same document is read twice in one
/// process, which is the weaker property the suite already had.
#[test]
fn test_reading_the_same_document_twice_agrees() {
    let first = read_b();
    let second = read_b();
    assert_eq!(first, second);
}
