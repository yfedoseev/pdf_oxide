//! A code from 128 to 159 that a font copies into Unicode as if it were
//! Latin-1 is a WinAnsi code (ISO 32000-1 Annex D.2: quotation marks, dashes):
//! every extractor gives that character, and none a C1 control.

use pdf_oxide::PdfDocument;

/// A page showing `It's "so" 1-2` with WinAnsi's curly marks, in a font with
/// the dictionary entries `entries` and the `/ToUnicode` CMap `cmap`.
fn page(entries: &str, cmap: &str) -> PdfDocument {
    page_showing("4974927320 93736F9420 319632", "ABCDEF+Body", entries, cmap)
}

/// A page showing the codes `codes` in a font named `base`.
fn page_showing(codes: &str, base: &str, entries: &str, cmap: &str) -> PdfDocument {
    let content = format!("BT /F1 12 Tf 72 700 Td <{codes}> Tj ET");
    let to_unicode = if cmap.is_empty() {
        ""
    } else {
        "/ToUnicode 6 0 R"
    };
    let widths = ["600"; 256].join(" ");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /{base} /FirstChar 0 \
             /LastChar 255 /Widths [{widths}] {entries} {to_unicode} /FontDescriptor 7 0 R >>"
        ),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
        format!(
            "<< /Type /FontDescriptor /FontName /{base} /Flags 4 /ItalicAngle 0 \
             /FontBBox [0 -200 1000 900] /Ascent 900 /Descent -200 /CapHeight 700 /StemV 80 >>"
        ),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 8\n0000000000 65535 f \n");
    for o in offsets {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).expect("a well-formed page")
}

/// A `/ToUnicode` CMap mapping `<range>` to itself.
fn identity(range: &str) -> String {
    format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def \
         /CMapType 2 def 1 begincodespacerange <00> <FF> endcodespacerange \
         1 beginbfrange {range} endbfrange endcmap end end"
    )
}

fn assert_reads(doc: &PdfDocument, expected: &str) {
    let chars: String = doc
        .extract_chars(0)
        .expect("chars")
        .iter()
        .map(|c| c.char)
        .collect();
    let lines = doc.extract_text_lines(0).expect("lines");
    let lines: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(chars, expected, "chars");
    assert_eq!(lines, [expected], "lines");
    assert_eq!(doc.extract_text(0).expect("text").trim_end(), expected, "text");
}

const READ: &str = "It\u{2019}s \u{201c}so\u{201d} 1\u{2013}2";

#[test]
fn test_a_cmap_that_maps_each_code_to_itself_gives_the_marks() {
    assert_reads(&page("/Encoding /WinAnsiEncoding", &identity("<00> <FF> <0000>")), READ);
}

#[test]
fn test_a_font_that_names_no_encoding_gives_the_marks() {
    assert_reads(&page("", ""), READ);
    assert_reads(&page("", &identity("<20> <7E> <0020>")), READ);
}

/// Annex D.2, note 3: the unused codes of WinAnsiEncoding are its bullet.
#[test]
fn test_a_code_win_ansi_leaves_unused_is_a_bullet() {
    let doc = page_showing("8120 6974656D", "Helvetica", "/Encoding /WinAnsiEncoding", "");
    assert_reads(&doc, "\u{2022} item");
}

/// The name `/Differences` puts at a code replaces the encoding's character
/// (§9.6.6.1): a picture's name gives none, a glyph's number leaves the code.
#[test]
fn test_a_code_named_for_a_picture_is_no_win_ansi_mark() {
    let at = |code: u8, name: &str| {
        let encoding = format!("/Encoding << /Differences [{code} /{name}] >>");
        page_showing(&format!("4120{code:02X}2042"), "ABCDEF+Icons", &encoding, "")
            .extract_text(0)
            .expect("text")
    };
    let named = |name: &str| at(139, name);
    let picture = named("teapot");
    assert!(!picture.contains(['\u{2039}', '\u{8b}']), "{picture:?}");
    assert!(picture.contains('A') && picture.contains('B'), "{picture:?}");
    assert!(named("g139").contains('\u{2039}'));
    // Nor does a code WinAnsi leaves unused stay unused with a glyph on it.
    assert!(!at(129, "g129").contains('\u{2022}'), "{:?}", at(129, "g129"));
    let encoding = "/Encoding << /Differences [129 /g129] >>";
    let copied = page_showing("4981", "ABCDEF+Icons", encoding, &identity("<00> <FF> <0000>"));
    let copied = copied.extract_text(0).expect("text");
    assert!(!copied.contains('\u{2022}'), "{copied:?}");
    // The code's `/ToUnicode` entry comes first (§9.10.2).
    let encoding = "/Encoding << /Differences [146 /apostrophe] >>";
    let mapped = page_showing("4992", "ABCDEF+Body", encoding, &identity("<00> <FF> <0000>"));
    assert_reads(&mapped, "I\u{2019}");
}

/// The codes of a font of symbols are not WinAnsi's (§9.6.6.1).
#[test]
fn test_a_font_of_symbols_shows_no_win_ansi_marks() {
    for base in ["Symbol", "ZapfDingbats", "ABCDEF+FF1_0_Symbol_00"] {
        let doc = page_showing("41 93 95", base, "", "");
        let text = doc.extract_text(0).expect("text");
        assert!(!text.contains(['\u{201c}', '\u{2022}', '\u{93}', '\u{95}']), "{base}: {text:?}");
    }
}

#[test]
fn test_the_round_bullet_of_wingdings_is_a_bullet() {
    let doc = page_showing("9F", "ABCDEF+Wingdings-Regular", "", &identity("<00> <FF> <0000>"));
    assert_reads(&doc, "\u{2022}");
}

/// Arrows of a Wingdings font whose map copies its codes are arrows, and fill
/// the cells of a table that holds nothing else.
#[test]
fn test_a_wingdings_code_copied_into_unicode_is_the_font_s_character() {
    let reads = |base: &str| {
        let doc = page_showing("939495", base, "", &identity("<00> <FF> <0000>"));
        doc.extract_text(0).expect("text").trim().to_string()
    };
    assert_eq!(reads("ABCDEF+Wingdings3"), "\u{1F819}\u{1F81B}\u{1F81C}");
    assert_eq!(reads("ABCDEF+Wingdings2"), "\u{1F668}\u{1F669}\u{22C5}");
    assert_eq!(reads("Wingdings#203"), reads("Wingdings3"));
    assert_eq!(reads("Webdings"), "\u{1F4B3}\u{1F46A}\u{1F5E1}");
    // Numbered glyphs too, on a code WinAnsi leaves unused (129) or not (147).
    let encoding = "/Encoding << /Differences [129 /g129 147 /g147] >>";
    let read = page_showing("8193", "ABCDEF+Wingdings3", encoding, "");
    let read = read.extract_text(0).expect("text");
    assert!(!read.contains('\u{FFFD}') && read.contains('\u{1F819}'), "{read:?}");
    assert_eq!(read.trim().chars().count(), 2, "{read:?}");
}
