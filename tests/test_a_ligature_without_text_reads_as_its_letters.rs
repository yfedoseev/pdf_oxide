//! A subset whose `/ToUnicode` maps its `fi` glyph to U+0000, or leaves it
//! out, gives the glyph no character by the methods of ISO 32000-1:2008
//! §9.10.2. The embedded program still says what it is: the glyph sets those
//! of `f` and `i` side by side, and the program's `cmap` names both.

mod common;

#[path = "common/truetype.rs"]
mod truetype;

use common::raw_pdf::{one_page, stream_body};
use pdf_oxide::PdfDocument;
use truetype::{Composite, Glyph, Subtable};

const F: u16 = 1;
const I: u16 = 2;
const O: u16 = 3;
const LIGATURE: u16 = 4;

/// Glyphs 1 to 3 are `f`, `i` and `o`; glyph 4 sets `parts`.
fn program(parts: &[(u16, i16)], mapped: &[(u16, u16)]) -> Vec<u8> {
    named_program("cust4", parts, mapped)
}

/// [`program`] with a name of its own for glyph 4.
fn named_program(name: &'static str, parts: &[(u16, i16)], mapped: &[(u16, u16)]) -> Vec<u8> {
    let glyph = |name, ink| Glyph { name, ink };
    let glyphs = [
        glyph(".notdef", 0),
        glyph("cust1", 300),
        glyph("cust2", 200),
        glyph("cust3", 400),
        glyph(name, 0),
    ];
    let subtable = Subtable {
        platform: 3,
        encoding: 1,
        map: mapped.to_vec(),
    };
    let ligature: Composite = (usize::from(LIGATURE), parts);
    truetype::font_with_composites(&glyphs, &[subtable], &[ligature])
}

const LETTERS: [(u16, u16); 3] = [(b'f' as u16, F), (b'i' as u16, I), (b'o' as u16, O)];

/// The characters of a page showing `o`, glyph 4 and `o`, whose `/ToUnicode`
/// has `entry` for glyph 4.
fn characters(program: &[u8], entry: Option<&str>) -> (String, String) {
    let document = shown(program, entry, "000300040003");
    let characters = document.extract_chars(0).unwrap();
    (
        characters.iter().map(|c| c.char).collect(),
        document.extract_text(0).unwrap().trim_end().to_string(),
    )
}

/// A page showing `codes`.
fn shown(program: &[u8], entry: Option<&str>, codes: &str) -> PdfDocument {
    let entries: String = [("<0003>", Some("<006F>")), ("<0004>", entry)]
        .iter()
        .filter_map(|(code, text)| Some(format!("{code} {}\n", (*text)?)))
        .collect();
    let to_unicode = format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n/CMapName /X def\n\
         1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
         {} beginbfchar\n{entries}endbfchar\n\
         endcmap CMapName currentdict /CMap defineresource pop end end",
        entries.lines().count()
    );
    let pdf = one_page(
        "/Resources << /Font << /F1 5 0 R >> >>",
        &format!("BT /F1 24 Tf 72 700 Td <{codes}> Tj ET"),
        "<< /Type /Font /Subtype /Type0 /BaseFont /ABCDEF+Sample /Encoding /Identity-H \
         /DescendantFonts [6 0 R] /ToUnicode 8 0 R >>",
        vec![
            b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ABCDEF+Sample \
              /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
              /FontDescriptor 7 0 R /DW 1000 /CIDToGIDMap /Identity >>"
                .to_vec(),
            b"<< /Type /FontDescriptor /FontName /ABCDEF+Sample /Flags 4 \
              /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
              /CapHeight 700 /StemV 80 /FontFile2 9 0 R >>"
                .to_vec(),
            stream_body("", to_unicode.as_bytes()),
            stream_body("", program),
        ],
    );
    PdfDocument::from_bytes(pdf).unwrap()
}

fn both(text: &str) -> (String, String) {
    (text.to_string(), text.to_string())
}

#[test]
fn test_a_ligature_mapped_to_a_control_reads_as_its_letters() {
    let program = program(&[(F, 0), (I, 600)], &LETTERS);
    assert_eq!(characters(&program, Some("<0000>")), both("ofio"));
}

#[test]
fn test_a_ligature_left_out_of_the_map_reads_as_its_letters() {
    let program = program(&[(F, 0), (I, 600)], &LETTERS);
    assert_eq!(characters(&program, None), both("ofio"));
}

/// The parts read from left to right, in whatever order the glyph lists them.
#[test]
fn test_the_letters_read_in_the_order_they_stand() {
    let program = program(&[(I, 1200), (F, 0), (F, 600)], &LETTERS);
    assert_eq!(characters(&program, None), both("offio"));
}

/// The map's own answer comes first (§9.10.2).
#[test]
fn test_a_ligature_the_map_gives_text_keeps_it() {
    let program = program(&[(F, 0), (I, 600)], &LETTERS);
    assert_eq!(characters(&program, Some("<0078>")), both("oxo"));
}

/// Parts set over each other are a letter with its accent, and a part the
/// `cmap` does not name is unknown: neither is guessed at.
#[test]
fn test_a_glyph_that_is_no_ligature_of_letters_stays_unknown() {
    let accented = program(&[(F, 0), (I, 50)], &LETTERS);
    let unnamed = program(&[(F, 0), (I, 600)], &[LETTERS[0], LETTERS[2]]);
    for font in [accented, unnamed] {
        let (characters, _) = characters(&font, None);
        assert_eq!(characters, "o\u{FFFD}o");
    }
}

/// A glyph the program itself gives a character or a name is that character,
/// though it is drawn from the parts of others, as `ы` is from `ь` and `ı`.
#[test]
fn test_a_glyph_with_a_character_of_its_own_reads_as_that() {
    let parts = [(F, 0), (I, 600)];
    let mapped = [LETTERS[0], LETTERS[1], LETTERS[2], (0x044B, LIGATURE)];
    assert_eq!(characters(&program(&parts, &mapped), Some("<0000>")), both("oыo"));
    let named = named_program("yen", &parts, &LETTERS);
    assert_eq!(characters(&named, Some("<0000>")), both("o¥o"));
}

/// A private-use character, which the program's `cmap` or the glyph's name
/// gives many a ligature, says nothing to a reader: the letters do.
#[test]
fn test_a_private_use_character_of_its_own_does_not_hide_the_letters() {
    let parts = [(F, 0), (I, 600)];
    let mapped = [LETTERS[0], LETTERS[1], LETTERS[2], (0xE001, LIGATURE)];
    assert_eq!(characters(&program(&parts, &mapped), Some("<0000>")), both("ofio"));
    let named = named_program("uniE001", &parts, &LETTERS);
    assert_eq!(characters(&named, Some("<0000>")), both("ofio"));
}

/// The apostrophe of `ď` is an accent beside its letter, and the order of
/// Arabic letters is not the one they stand in from the left.
#[test]
fn test_an_accent_beside_a_letter_and_arabic_letters_are_not_read_as_letters() {
    for parts in [[u16::from(b'd'), 0x02BC], [0x0627, 0x0644]] {
        let mapped = [(parts[0], F), (parts[1], I), LETTERS[2]];
        let font = program(&[(F, 0), (I, 600)], &mapped);
        assert_eq!(characters(&font, None).0, "o\u{FFFD}o", "{parts:04X?}");
    }
}

/// The program is read for its ligatures once, not for each glyph that has no
/// text.
#[cfg(feature = "test-support")]
#[test]
fn test_the_program_is_read_for_its_ligatures_once() {
    use pdf_oxide::work::{count, reset, Work};

    let glyph = |name, ink| Glyph { name, ink };
    let glyphs = [
        glyph(".notdef", 0),
        glyph("cust1", 300),
        glyph("cust2", 200),
        glyph("cust3", 400),
        glyph("cust4", 0),
        glyph("cust5", 0),
    ];
    let subtable = Subtable {
        platform: 3,
        encoding: 1,
        map: LETTERS.to_vec(),
    };
    let ligatures: [Composite; 2] = [(4, &[(F, 0), (I, 600)]), (5, &[(F, 0), (F, 600)])];
    let program = truetype::font_with_composites(&glyphs, &[subtable], &ligatures);
    let parses = |codes: &str| {
        reset();
        let page = shown(&program, None, codes);
        let text = page.extract_text(0).unwrap().trim_end().to_string();
        (text, count(Work::FontProgramParses))
    };
    let (one, parses_for_one) = parses("0004");
    let (both, parses_for_both) = parses("00040005");
    assert_eq!((one.as_str(), both.as_str()), ("fi", "fiff"));
    assert_eq!(parses_for_one, parses_for_both);
}
