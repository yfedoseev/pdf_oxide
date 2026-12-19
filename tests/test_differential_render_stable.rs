//! The same page, rendered and read in two processes, must come out identical.
//!
//! ISO 32000-1:2008 §7.3.7 (`docs/spec/pdf.md:1792`): a dictionary's entries
//! *"shall be unordered … That ordering shall be ignored"*. Nothing this
//! library emits may therefore depend on hash iteration order — not a rendered
//! pixel, not a byte of a `ToUnicode` CMap it writes, not an object number.
//!
//! **Two processes, not two calls in one.** Rust seeds each process's
//! `HashMap` hasher once, so every `HashMap` in a single process iterates the
//! same way for that process's whole life. An in-process repeat therefore
//! agrees with itself even when the code is order-dependent, and the
//! determinism tests that already exist — `test_repeated_extraction_deterministic`,
//! `test_three_independent_runs_identical` — all pass on a tree with the
//! defect in it. The only way to vary the seed is to spawn.
//!
//! These are guards rather than reproductions: an earlier report's three ordering sites
//! are fixed, so this is green on arrival. It exists because nothing else in
//! the suite can see the class of defect — the failure mode is a diff between
//! runs, and a single run cannot show one.
//!
//! The child re-runs this same binary with `--ignored` and one test named, so
//! no separate fixture binary is needed.

use std::process::Command;

/// FNV-1a, so the comparison needs no dependency and the value is stable
/// across platforms.
fn digest(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    format!("{h:016x}")
}

fn widths_array() -> String {
    (32u8..=126)
        .map(|c| if c == b' ' { "278" } else { "556" }.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

/// A page with several fonts, overlapping text and a shared base font under
/// two subset prefixes — the arrangement whose donor choice was picked
/// last-writer-wins over a `HashMap`.
fn fixture() -> Vec<u8> {
    let mut content = String::from("0.2 0.4 0.9 rg 40 600 300 80 re f\n");
    content.push_str("BT /F1 18 Tf 1 0 0 1 60 700 Tm (Donor coverage varies) Tj ET\n");
    content.push_str("BT /F2 14 Tf 1 0 0 1 60 660 Tm (the same base font twice) Tj ET\n");
    content.push_str("BT /F3 11 Tf 1 0 0 1 60 630 Tm (and a third face below it) Tj ET\n");
    content.push_str("0 g BT /F1 11 Tf 1 0 0 1 60 560 Tm (non breaking space and space) Tj ET\n");
    let content = content.into_bytes();

    let font = |name: &str| {
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /{name} \
             /Encoding /WinAnsiEncoding /FirstChar 32 /LastChar 126 /Widths [{}] >>",
            widths_array()
        )
        .into_bytes()
    };
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        // Two subset variants of one base font, plus an unrelated face.
        font("ABCDEF+Helvetica"),
        font("GHIJKL+Helvetica"),
        font("Times-Roman"),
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

/// What one process observes.
///
/// The rendered pixels are only observable when the `rendering` feature is
/// built, which is not in the default set; the extracted text always is, and
/// it exercises the extraction-side twin of the same cmap-sharing decision.
fn observe() -> (String, String, usize) {
    use pdf_oxide::PdfDocument;
    let doc = PdfDocument::from_bytes(fixture()).expect("open fixture");
    let text = doc.extract_text(0).expect("extract_text");
    let text_digest = digest(text.as_bytes());
    #[cfg(feature = "rendering")]
    let (pixels, len) = {
        // `RenderOptions` has a private field, so it is built from its
        // default and adjusted through the public one.
        let mut opts = pdf_oxide::rendering::RenderOptions::default();
        opts.dpi = 72;
        let image = pdf_oxide::rendering::render_page(&doc, 0, &opts).expect("render_page");
        (digest(&image.data), image.data.len())
    };
    #[cfg(not(feature = "rendering"))]
    let (pixels, len) = (String::from("norender"), text.len());
    (pixels, text_digest, len)
}

/// A digest of a `HashMap`'s iteration order over fixed keys.
///
/// This is the control on the whole file. Every assertion below is of the
/// form "two processes agree", and such an assertion is worth nothing unless
/// the two processes could have disagreed — if they shared a hash seed they
/// would agree even about code that is order-dependent. Rust seeds each
/// process once, so this digest differs between processes and is the same
/// within one.
fn hash_order_digest() -> String {
    use std::collections::HashMap;
    let map: HashMap<String, usize> = (0..64).map(|i| (format!("key{i}"), i)).collect();
    let order: String = map.keys().cloned().collect::<Vec<_>>().join(",");
    digest(order.as_bytes())
}

/// The child. Ignored so it never runs in an ordinary sweep; the parent names
/// it explicitly.
#[test]
#[ignore]
fn test_emit_observation_for_parent() {
    let (pixels, text, len) = observe();
    println!("OBSERVATION {pixels} {text} {len} {}", hash_order_digest());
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

/// Run this binary again and read one child's observation back.
fn child_observation() -> (String, String, usize, String) {
    let exe = std::env::current_exe().expect("current_exe");
    let out = Command::new(exe)
        .args([
            "--exact",
            &harness_name("test_emit_observation_for_parent"),
            "--ignored",
            "--nocapture",
        ])
        .output()
        .expect("spawn child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout
        .lines()
        .find(|l| l.starts_with("OBSERVATION "))
        .unwrap_or_else(|| {
            panic!(
                "child produced no observation.\nstdout:\n{stdout}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stderr)
            )
        });
    let mut parts = line.split_whitespace().skip(1);
    let pixels = parts.next().expect("pixel digest").to_string();
    let text = parts.next().expect("text digest").to_string();
    let len: usize = parts.next().expect("length").parse().expect("length");
    let seed = parts.next().expect("hash-order digest").to_string();
    (pixels, text, len, seed)
}

/// **The control.** Two children must disagree about `HashMap` iteration
/// order, or every comparison in this file is vacuous — two processes that
/// hash identically agree about order-dependent code too, and the assertions
/// would pass on a tree with the defect in it.
///
/// Rust randomises the hasher per process, so this all but always differs on
/// the first try; several children are consulted so a single unlucky
/// collision cannot fail the build.
#[test]
fn test_children_really_have_different_hash_seeds() {
    let seeds: Vec<String> = (0..4).map(|_| child_observation().3).collect();
    assert!(
        seeds.iter().any(|s| *s != seeds[0]),
        "four processes agreed about HashMap iteration order, so nothing in \
         this file can distinguish order-dependent code from order-independent \
         code. Seeds: {seeds:?}"
    );
}

/// The premise: the child really is a separate process, and it really read
/// the page. Without this the comparisons below could agree about nothing.
#[test]
fn test_child_reads_a_real_page() {
    let (_, text, len, _) = child_observation();
    assert!(len > 20, "the child produced {len} bytes, which is not the page");
    assert_ne!(text, digest(b""), "the text digest is of an empty string");
}

/// Rendered pixels do not depend on hash iteration order.
#[cfg(feature = "rendering")]
#[test]
fn test_same_page_renders_identically_in_separate_processes() {
    let first = child_observation();
    let second = child_observation();
    let third = child_observation();
    assert_eq!(first.0, second.0, "two processes rendered different pixels");
    assert_eq!(second.0, third.0, "a third process rendered different pixels again");
}

/// And neither does extracted text — the extraction-side twin of the same
/// cmap-sharing decision.
#[test]
fn test_same_page_extracts_identically_in_separate_processes() {
    let first = child_observation();
    let second = child_observation();
    assert_eq!(first.1, second.1, "two processes extracted different text");
}
