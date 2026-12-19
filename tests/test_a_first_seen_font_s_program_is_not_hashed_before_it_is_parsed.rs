//! A font seen for the first time is parsed without hashing its program
//! first: two fonts are compared by their dictionaries, and by their program
//! bytes only when the dictionaries match one already read. Identical fonts
//! under different objects still share one parse.
//!
//! Ten pages each draw with a TrueType subset of their own: a distinct tag
//! (ISO 32000-1:2008 §9.6.4) and distinct program bytes, so no dictionary
//! matches another and no program needs hashing. The shared-parse guard is
//! two pages whose subset fonts are the same font under two objects.
#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

const PROGRAM: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

/// A document of `pages` pages; page `p` draws with a TrueType font whose
/// program is the fixture program followed by `tail(p)` (bytes after the
/// tables, which no reader looks at), tagged `tag(p)`.
fn pdf(pages: usize, tag: impl Fn(usize) -> String, tail: impl Fn(usize) -> Vec<u8>) -> Vec<u8> {
    let first = 10u32;
    let kids: String = (0..pages as u32)
        .map(|p| format!("{} 0 R ", first + 4 * p))
        .collect();
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, format!("<< /Type /Pages /Kids [{kids}] /Count {pages} >>").into_bytes()),
    ];
    for p in 0..pages {
        let id = first + 4 * p as u32;
        let name = format!("{}+Body", tag(p));
        objects.push((
            id,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
                 /Resources << /Font << /F1 {} 0 R >> >> >>",
                id + 1,
                id + 2
            )
            .into_bytes(),
        ));
        objects.push((id + 1, 0, common::stream_body("", b"BT /F1 10 Tf 72 700 Td (ab) Tj ET")));
        objects.push((
            id + 2,
            0,
            format!(
                "<< /Type /Font /Subtype /TrueType /BaseFont /{name} /FirstChar 97 /LastChar 98 \
                 /Widths [556 556] /Encoding /WinAnsiEncoding /FontDescriptor {} 0 R >>",
                id + 3
            )
            .into_bytes(),
        ));
        let mut program = PROGRAM.to_vec();
        program.extend(tail(p));
        objects.push((
            id + 3,
            0,
            [format!(
                "<< /Type /FontDescriptor /FontName /{name} /Flags 32 /FontBBox [0 0 1000 1000] \
                     /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 \
                     /FontFile2 {} 0 R >>",
                id + 100
            )
            .into_bytes()]
            .concat(),
        ));
        objects.push((
            id + 100,
            0,
            common::stream_body(&format!("/Length1 {}", program.len()), &program),
        ));
    }
    common::build_pdf_from_objects(&objects)
}

/// A subset tag of six capital letters (ISO 32000-1:2008 §9.6.4), distinct
/// for each page.
fn tag(p: usize) -> String {
    format!("AAAAA{}", (b'A' + p as u8) as char)
}

#[test]
fn test_distinct_subset_fonts_are_parsed_without_hashing_their_programs() {
    let doc = PdfDocument::from_bytes(pdf(10, tag, |p| vec![p as u8; 4])).unwrap();
    for p in 0..10 {
        assert!(doc.extract_text(p).unwrap().contains("ab"), "page {p}");
    }
    assert_eq!(doc.font_program_decode_count(), 10, "each page's program is decoded once");
    assert_eq!(
        doc.font_stream_digest_count(),
        0,
        "ten subset fonts with distinct tags were compared by hashing their programs"
    );
}

#[test]
fn test_the_same_font_under_two_objects_is_parsed_once() {
    // Guard: one tag and one program on both pages, two font objects.
    let doc = PdfDocument::from_bytes(pdf(2, |_| "AAAAAA".to_string(), |_| vec![7; 4])).unwrap();
    let (a, b) = (doc.extract_text(0).unwrap(), doc.extract_text(1).unwrap());
    assert_eq!(a, b);
    assert_eq!(doc.font_program_decode_count(), 1, "the second object shares the first's parse");
    assert_eq!(
        doc.font_stream_digest_count(),
        2,
        "the share is decided by both programs' digests, taken when the dictionaries matched"
    );
}

#[test]
fn test_fonts_alike_but_for_their_program_bytes_are_parsed_apart() {
    // One tag and one dictionary on both pages, programs of one length that
    // differ in their bytes: the dictionaries match, so the programs are
    // hashed, and they differ, so each font is parsed for itself.
    let doc =
        PdfDocument::from_bytes(pdf(2, |_| "AAAAAA".to_string(), |p| vec![p as u8; 4])).unwrap();
    for p in 0..2 {
        assert!(doc.extract_text(p).unwrap().contains("ab"), "page {p}");
    }
    assert_eq!(
        doc.font_program_decode_count(),
        2,
        "two fonts whose dictionaries match but whose programs differ were shared"
    );
}

#[test]
fn test_a_font_alike_a_later_one_is_shared_with_it_after_a_different_one() {
    // One tag and one dictionary on three pages; the first program differs
    // from the second, the third is the second's. The second sighting of the
    // dictionaries hashes both programs; the third is matched to the second.
    let doc = PdfDocument::from_bytes(pdf(3, |_| "AAAAAA".to_string(), |p| vec![(p > 0) as u8; 4]))
        .unwrap();
    for p in 0..3 {
        assert!(doc.extract_text(p).unwrap().contains("ab"), "page {p}");
    }
    assert_eq!(
        doc.font_program_decode_count(),
        2,
        "the third page's font shares the second's parse"
    );
}
