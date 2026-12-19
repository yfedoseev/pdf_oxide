//! A Type 0 font that names a predefined CMap maps each code to a CID
//! through that CMap, and the CID to text through its character collection.
//!
//! ISO 32000-1:2008 §9.7.5.2, Table 118: the predefined CMaps a reader
//! supplies; §9.7.6.2: codes are read by the CMap's codespace ranges and
//! mapped to CIDs; §9.10.2 (b): the CID is mapped to Unicode through
//! `Adobe-<Ordering>-UCS2`. No code→CID tables were bundled: codes were
//! decoded by legacy text encodings chosen from the CMap name — CNS-EUC as
//! Big5, GB 18030's four-byte codes not at all — and CIDs for `/W` were
//! guessed by inverting the CID→Unicode table, one off for GBK-EUC's ASCII.
//! Expected values are those of Adobe's CMap and UCS2 files.

use pdf_oxide::PdfDocument;

/// A page showing the hex string `shown` in a non-embedded CIDFont of
/// collection `ordering`, under `/Encoding encoding`, with `cid_font_extra`
/// entries in the CIDFont dictionary; `extra` objects follow as 8, 9, ….
fn page(
    encoding: &str,
    ordering: &str,
    cid_font_extra: &str,
    shown: &str,
    extra: &[&str],
) -> Vec<u8> {
    let content = format!("BT /F1 10 Tf 72 700 Td <{shown}> Tj ET");
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /SynthCJK /Encoding {encoding} \
             /DescendantFonts [6 0 R] >>"
        ),
        format!(
            "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /SynthCJK \
             /CIDSystemInfo << /Registry (Adobe) /Ordering ({ordering}) /Supplement 2 >> \
             /FontDescriptor 7 0 R {cid_font_extra} >>"
        ),
        "<< /Type /FontDescriptor /FontName /SynthCJK /Flags 4 /FontBBox [0 -120 1000 880] \
         /ItalicAngle 0 /Ascent 880 /Descent -120 /CapHeight 700 /StemV 80 >>"
            .to_string(),
    ];
    objects.extend(extra.iter().map(|e| e.to_string()));
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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
        .unwrap()
        .extract_text(0)
        .unwrap()
        .trim()
        .to_string()
}

/// Successive origin differences, along x and along y.
fn steps(pdf: Vec<u8>) -> Vec<(f32, f32)> {
    let chars = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_chars(0)
        .unwrap();
    chars
        .windows(2)
        .map(|w| (w[1].origin_x - w[0].origin_x, w[1].origin_y - w[0].origin_y))
        .collect()
}

#[test]
fn test_cns_euc_codes_are_read_as_euc_tw() {
    // 一 is <C4A1> in plane 1, and <8EA1C4A1> names the same character with
    // its plane: both CID 595, U+4E00.
    let t = text(page("/CNS-EUC-H", "CNS1", "", "C4A1 8EA1C4A1", &[]));
    assert_eq!(t, "一一");
}

#[test]
fn test_gbk2k_four_byte_codes_are_read() {
    // `A`, then GB 18030 <81308436> (CID 22354, U+00A5), then <B0A1> (啊).
    let t = text(page("/GBK2K-H", "GB1", "", "41 81308436 B0A1", &[]));
    assert_eq!(t, "A¥啊");
}

#[test]
fn test_utf16_cmap_reads_a_surrogate_pair_as_one_character() {
    let t = text(page("/UniJIS-UTF16-H", "Japan1", "", "3042 D840DC0B", &[]));
    assert_eq!(t, "あ\u{2000B}");
}

#[test]
fn test_widths_are_keyed_by_the_cid_the_cmap_selects() {
    // GBK-EUC-H maps `1` (<31>) to CID 830. The CID after it is given a
    // different width, so reading the wrong one shows.
    let s = steps(page("/GBK-EUC-H", "GB1", "/DW 1000 /W [830 [250] 831 [900]]", "31 31", &[]));
    assert_eq!(s.len(), 1, "{s:?}");
    assert!((s[0].0 - 2.5).abs() < 0.01, "250/1000 em at 10 pt: {s:?}");
}

#[test]
fn test_vertical_cmap_selects_its_vertical_form() {
    // 90ms-RKSJ-V maps <8141> (、) to CID 7887, its vertical form, where the
    // horizontal CMap gives CID 634. Only CID 7887 has a /W2 entry, so its
    // vertical advance of 500 units shows the vertical CMap was used.
    let s = steps(page(
        "/90ms-RKSJ-V",
        "Japan1",
        "/DW2 [880 -1000] /W2 [7887 [-500 500 880]]",
        "8141 8141",
        &[],
    ));
    assert_eq!(s.len(), 1, "{s:?}");
    assert!((s[0].1.abs() - 5.0).abs() < 0.01, "a 500-unit advance at 10 pt: {s:?}");
    let t = text(page("/90ms-RKSJ-V", "Japan1", "", "8141", &[]));
    assert_eq!(t, "、");
}

#[test]
fn test_embedded_cmap_over_a_predefined_base() {
    // An embedded CMap that names 90ms-RKSJ-H as its base, by the
    // dictionary's /UseCMap and by its own `usecmap`, and maps one code
    // itself: <8140> to CID 1125 (亜). Every other code is the base's.
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
                /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 2 >> def \
                /CMapName /SynthOverRKSJ def /90ms-RKSJ-H usecmap \
                1 begincidchar <8140> 1125 endcidchar endcmap \
                CMapName currentdict /CMap defineresource pop end end";
    for dict in ["/UseCMap /90ms-RKSJ-H", ""] {
        let stream = format!(
            "<< /Type /CMap /CMapName /SynthOverRKSJ {dict} \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 2 >> \
             /Length {} >>\nstream\n{cmap}\nendstream",
            cmap.len()
        );
        let t = text(page("8 0 R", "Japan1", "", "8140 889F 41", &[&stream]));
        assert_eq!(t, "亜亜A", "with {dict:?}");
    }
}
