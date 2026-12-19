//! A simple font with no `/ToUnicode` whose `/BaseFont` declares a GB
//! codepage, or is itself written in GBK bytes, draws two-byte GBK codes:
//! they read as Chinese, not as pairs of Latin-1 letters. A Latin font, or
//! a Latin subset whose widths stop below the GBK lead bytes, keeps its
//! single-byte reading.

use pdf_oxide::PdfDocument;

/// A page drawing `content` in a simple TrueType font `/F1` named
/// `base_font` (escaped as in a PDF name), `/WinAnsiEncoding`, widths over
/// `first..=last`.
fn page(base_font: &str, first: u32, last: u32, content: &str) -> Vec<u8> {
    let widths = vec!["500"; (last - first + 1) as usize].join(" ");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /{base_font} /Encoding /WinAnsiEncoding \
             /FirstChar {first} /LastChar {last} /Widths [{widths}] >>"
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

fn text(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .expect("open")
        .extract_text(0)
        .expect("text")
}

/// One hex show of `hex` at a fixed place.
fn show(hex: &str) -> String {
    format!("BT /F1 12 Tf 72 700 Td <{hex}> Tj ET")
}

/// The GBK bytes of "train" and "weather" (no pair of them is also a UTF-8 sequence).
const TRAIN_WEATHER: &str = "BBF0B3B5CCECC6F8";
const NAME_IN_GBK: &str = "#BB#A8#D4#B0";

#[test]
fn test_a_font_tagged_gb2312_reads_its_bytes_as_chinese() {
    let t = text(page("SampleSong_GB2312", 0, 255, &show(TRAIN_WEATHER)));
    assert!(t.contains("火车天气"), "{t:?}");
}

#[test]
fn test_a_font_named_in_gbk_bytes_reads_its_bytes_as_chinese() {
    let t = text(page(NAME_IN_GBK, 0, 255, &show(TRAIN_WEATHER)));
    assert!(t.contains("火车天气"), "{t:?}");
}

/// The pair whose low byte is 0xAD (the ellipsis) is not stripped as a soft
/// hyphen before it is decoded.
#[test]
fn test_a_gbk_pair_ending_in_the_soft_hyphen_byte_survives() {
    let t = text(page("SampleSong_GB2312", 0, 255, &show("A1AD")));
    assert!(t.contains('\u{2026}'), "{t:?}");
}

/// Each piece of a TJ array of GBK codes survives, kerning between them.
#[test]
fn test_gbk_pieces_of_a_tj_array_all_survive() {
    let content = "BT /F1 12 Tf 72 700 Td [<BBF0>10<B3B5>-200<CCEC>5<C6F8>] TJ ET";
    let t = text(page(NAME_IN_GBK, 0, 255, content));
    assert_eq!(t.split_whitespace().collect::<String>(), "火车天气", "{t:?}");
}

/// A Latin font keeps its single-byte reading even where its bytes form a
/// valid GBK pair.
#[test]
fn test_a_latin_font_is_not_read_as_gbk() {
    // "École" in WinAnsi: C9 63 is also a GBK pair.
    let t = text(page("Helvetica", 0, 255, &show("C9636F6C65")));
    assert!(t.contains("École"), "{t:?}");
    assert!(!t.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)), "{t:?}");
}

/// A kerned Latin line in a subset whose widths stop below any GBK lead
/// byte reads as Latin, whether the font is named in GBK or in Latin.
#[test]
fn test_a_latin_subset_of_a_font_named_in_gbk_reads_as_latin() {
    let latin = "BT /F1 9 Tf 1 0 0 1 90 700 Tm [(G)11(a)4(r)11(d)5(en)11(s)] TJ ET\n\
                 BT 1 0 0 1 122 700 Tm [(-)] TJ ET\n\
                 BT 1 0 0 1 126 700 Tm [(W)21(e)14(a)-10(t)5(h)-12(e)29(r)] TJ ET";
    for name in [
        &format!("ABCDEF+{NAME_IN_GBK}") as &str,
        "ABCDEF+SampleSans",
    ] {
        let t = text(page(name, 32, 116, latin));
        assert!(t.contains("Gardens") && t.contains("Weather"), "{name}: {t:?}");
    }
}
