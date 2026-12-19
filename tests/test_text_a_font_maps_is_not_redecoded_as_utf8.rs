//! Text a font maps stays as mapped on every surface; it is not re-decoded
//! as UTF-8 afterwards.
//!
//! ISO 32000-1:2008 §9.10.2: a font's `/ToUnicode` CMap gives each code its
//! Unicode text. A page-level pass on plain text rewrote any run of Latin-1
//! characters whose byte values also formed UTF-8 into the letters those
//! bytes spell, after the font had decided them: `Ø°` became `ذ` and `×·`
//! an unassigned Hebrew code point, while spans and markdown kept the mapped
//! text. Whether a font's bytes are raw UTF-8 is decided where the font is
//! known, for a font with no `/ToUnicode` whose encoding does not explain
//! them, so raw UTF-8 Cyrillic in such a font still reads as Cyrillic, on
//! every surface. The cases cover one- and two-byte `/ToUnicode` code
//! spaces, since producers write `<0000> <FFFF>` for simple fonts too.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A one-page PDF showing the literal string `shown` (escapes included) in
/// Helvetica with a `/ToUnicode` CMap of `codespace` and the `count`
/// `bfchar` lines `bf`.
fn pdf(shown: &str, codespace: &str, bf: &str, count: usize) -> Vec<u8> {
    pdf_with(shown, Some(cmap(codespace, bf, count)))
}

/// A `/ToUnicode` CMap of `codespace` with the `count` `bfchar` lines `bf`.
fn cmap(codespace: &str, bf: &str, count: usize) -> String {
    format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CMapName /Sample-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n{codespace}\nendcodespacerange\n\
         {count} beginbfchar\n{bf}endbfchar\nendcmap\n\
         CMapName currentdict /CMap defineresource pop\nend\nend"
    )
}

/// A one-page PDF showing the literal string `shown` in Helvetica with
/// `/WinAnsiEncoding`, with the `/ToUnicode` CMap `cmap` or none.
fn pdf_with(shown: &str, cmap: Option<String>) -> Vec<u8> {
    let tu = if cmap.is_some() {
        " /ToUnicode 6 0 R"
    } else {
        ""
    };
    let content = format!("BT /F1 12 Tf 72 700 Td ({shown}) Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding{tu} >>"
        ),
    ];
    let mut objects = objects.to_vec();
    if let Some(cmap) = cmap {
        objects.push(format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()));
    }
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    let xref = out.len();
    out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).bytes());
    for o in offsets {
        out.extend(format!("{o:010} 00000 n \n").bytes());
    }
    out.extend(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .bytes(),
    );
    out
}

fn surfaces(bytes: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let squeeze = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    let spans: String = doc
        .extract_spans(0)
        .expect("spans")
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    vec![
        ("spans", squeeze(&spans)),
        ("text", squeeze(&doc.extract_text(0).expect("text"))),
        ("markdown", squeeze(&md)),
    ]
}

/// One-byte entries in a two-byte code space, beside a two-byte one: the
/// shown bytes `D8 B0`, read as one two-byte code, match nothing, and their
/// raw bytes are valid UTF-8 for a different letter; read as the two codes
/// they are, they are `Ø` and `°`.
#[test]
fn test_one_byte_entries_in_a_two_byte_codespace_read_one_byte_codes() {
    let bf = "<B0> <00B0>\n<D8> <00D8>\n<0020> <0020>\n";
    let pdf = pdf(r"\330\260\330\260\330\260", "<0000> <FFFF>", bf, 3);
    for (name, text) in surfaces(pdf) {
        assert_eq!(text, "\u{d8}\u{b0}\u{d8}\u{b0}\u{d8}\u{b0}", "{name}");
    }
}

/// A two-byte code space with four-digit source codes: each byte is still
/// one code, looked up as its two-byte value.
#[test]
fn test_a_two_byte_codespace_with_padded_entries_reads_one_byte_codes() {
    let bf = "<00B0> <00B0>\n<00D8> <00D8>\n";
    let pdf = pdf(r"\330\260\330\260", "<0000> <FFFF>", bf, 2);
    for (name, text) in surfaces(pdf) {
        assert_eq!(text, "\u{d8}\u{b0}\u{d8}\u{b0}", "{name}");
    }
}

/// The usual one-byte code space reads the same, as before.
#[test]
fn test_a_one_byte_codespace_reads_as_before() {
    let bf = "<B0> <00B0>\n<D8> <00D8>\n";
    let pdf = pdf(r"\330\260\330\260", "<00> <FF>", bf, 2);
    for (name, text) in surfaces(pdf) {
        assert_eq!(text, "\u{d8}\u{b0}\u{d8}\u{b0}", "{name}");
    }
}

/// Symbols a `/ToUnicode` CMap maps, whose byte values also happen to form
/// a UTF-8 sequence: a multiplication sign followed by a middle dot (`D7 B7`)
/// decodes as UTF-8 to an unassigned Hebrew code point. The page shows `×·`,
/// and so must every surface.
#[test]
fn test_mapped_symbols_whose_bytes_spell_utf8_stay_as_mapped() {
    let bf = "<D7> <00D7>\n<B7> <00B7>\n<6E> <006E>\n";
    let pdf = pdf(r"n\327\267n", "<00> <FF>", bf, 3);
    for (name, text) in surfaces(pdf) {
        assert_eq!(text, "n\u{d7}\u{b7}n", "{name}");
    }
}

/// The opposite case stays recovered on every surface: a font with no
/// `/ToUnicode` and a plain `/WinAnsiEncoding` whose shown bytes are raw
/// UTF-8 for Cyrillic (`D0 9B D0 B8 D1 81 D1 82`, "Лист") reads as the
/// Cyrillic the bytes encode, not as Latin-1 letters.
#[test]
fn test_raw_utf8_cyrillic_without_tounicode_reads_as_cyrillic_on_every_surface() {
    let pdf = pdf_with(r"\320\233\320\270\321\201\321\202", None);
    for (name, text) in surfaces(pdf) {
        assert_eq!(text, "\u{41b}\u{438}\u{441}\u{442}", "{name}");
    }
}
