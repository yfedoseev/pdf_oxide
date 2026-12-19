//! A TrueType subset whose program has no `cmap` and names none of its
//! glyphs a character, under a /ToUnicode that maps only some of its codes,
//! reads the codes the /ToUnicode leaves out through the `cmap` of another
//! subset of its family on the page — but only when the /ToUnicode itself
//! confirms that the two number their glyphs alike.
//!
//! ISO 32000-1:2008 §9.6.4 makes each subset a font of its own, with its own
//! glyph numbering, so another subset's `cmap` says nothing of this one's
//! glyphs by itself. §9.10.2 reads the codes through the font's own
//! resources first: the /ToUnicode, then the program. The /ToUnicode is
//! also the evidence: when at least two of the codes it maps land, through
//! the other subset's `cmap`, on the very characters it gives them, and none
//! lands elsewhere, the subsets share the numbering of the face they were
//! cut from, and the codes it leaves out read by that `cmap`. The subset
//! must also look like one that kept the face's numbering: as many glyph
//! slots as the donor's program, most of them empty. A contradicting
//! entry, a single overlap, no overlap, two donors that disagree, a donor
//! or subset numbered afresh, or a subset that names its glyphs leave the
//! codes unread. Invented text.
//!
//! Input: `/F1` = `ABCDEF+Sample`, a simple TrueType font whose program's
//! (3,1) `cmap` maps `a b c d` to glyphs 1-4, showing `a`; `/F2` =
//! `GHIJKL+Sample`, a Type0 Identity-H CIDFontType2 whose program has no
//! `cmap`, names its glyphs `g1`-`g4` and leaves the face's other slots
//! empty, showing glyphs 1-4 under the /ToUnicode the test gives.

#[path = "common/truetype.rs"]
mod truetype;

use pdf_oxide::PdfDocument;
use truetype::{Glyph, Subtable};

/// The glyph slots of the face the subsets are cut from.
const FACE_GLYPHS: usize = 12;

/// `.notdef`, then a box for each of `names`, then `empty` slots with no
/// outline.
fn glyphs(names: &[&'static str], empty: usize) -> Vec<Glyph> {
    let mut out = vec![Glyph {
        name: ".notdef",
        ink: 0,
    }];
    out.extend(names.iter().map(|&name| Glyph { name, ink: 400 }));
    out.extend((0..empty).map(|_| Glyph {
        name: "unused",
        ink: 0,
    }));
    out
}

const FACE_NAMES: [&str; FACE_GLYPHS - 1] = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"];

/// A simple TrueType font of the whole face whose (3,1) cmap maps `chars`
/// to glyphs 1-4.
fn donor(chars: [u8; 4]) -> Vec<u8> {
    donor_of(&FACE_NAMES, chars)
}

/// A simple TrueType font drawing `names` as glyphs 1 on, whose (3,1) cmap
/// maps `chars` to glyphs 1-4.
fn donor_of(names: &[&'static str], chars: [u8; 4]) -> Vec<u8> {
    truetype::font(
        &glyphs(names, 0),
        &[Subtable {
            platform: 3,
            encoding: 1,
            map: chars
                .iter()
                .enumerate()
                .map(|(i, &c)| (u16::from(c), i as u16 + 1))
                .collect(),
        }],
    )
}

/// The composite font's program as a subset that kept the face's
/// numbering: glyphs 1-4 named `names`, the rest of the face's slots empty.
fn kept_numbering(names: [&'static str; 4]) -> Vec<u8> {
    truetype::font(&glyphs(&names, FACE_GLYPHS - 5), &[])
}

/// The page: `donors` as simple fonts `/D0`, `/D1`, … each showing `a`, and
/// `/F2` showing glyphs 1-4 under a /ToUnicode with `entries`.
fn page(donors: &[(&str, Vec<u8>)], entries: &str) -> Vec<u8> {
    page_with(kept_numbering(["g1", "g2", "g3", "g4"]), donors, entries)
}

/// [`page`] with `own` as the composite font's program.
fn page_with(own: Vec<u8>, donors: &[(&str, Vec<u8>)], entries: &str) -> Vec<u8> {
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
         /CMapName /Test-UCS def /CMapType 2 def\n\
         1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
         {entries}\nendcmap CMapName currentdict /CMap defineresource pop end end"
    );
    let stream = |data: &[u8]| {
        let mut s = format!("<< /Length {} >>\nstream\n", data.len()).into_bytes();
        s.extend_from_slice(data);
        s.extend_from_slice(b"\nendstream");
        s
    };
    let descriptor = |name: &str, file: usize| {
        format!(
            "<< /Type /FontDescriptor /FontName /{name} /Flags 32 \
             /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
             /CapHeight 700 /StemV 80 /FontFile2 {file} 0 R >>"
        )
        .into_bytes()
    };

    let mut content = String::from("BT /F2 24 Tf 72 600 Td <0001000200030004> Tj ET\n");
    let mut fonts = String::from("/F2 5 0 R");
    // 1 catalog, 2 pages, 3 page, 4 content, 5-9 the composite font.
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        Vec::new(),
        Vec::new(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /GHIJKL+Sample /Encoding /Identity-H \
          /DescendantFonts [6 0 R] /ToUnicode 9 0 R >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /GHIJKL+Sample \
          /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
          /FontDescriptor 7 0 R /DW 500 /CIDToGIDMap /Identity >>"
            .to_vec(),
        descriptor("GHIJKL+Sample", 8),
        stream(&own),
        stream(cmap.as_bytes()),
    ];
    for (i, (tag, program)) in donors.iter().enumerate() {
        let font = objects.len() + 1;
        let name = format!("{tag}+Sample");
        objects.push(
            format!(
                "<< /Type /Font /Subtype /TrueType /BaseFont /{name} /Encoding /WinAnsiEncoding \
                 /FirstChar 97 /LastChar 97 /Widths [500] /FontDescriptor {} 0 R >>",
                font + 1
            )
            .into_bytes(),
        );
        objects.push(descriptor(&name, font + 2));
        objects.push(stream(program));
        content.push_str(&format!("BT /D{i} 24 Tf 72 {} Td (a) Tj ET\n", 700 + 40 * i));
        fonts.push_str(&format!(" /D{i} {font} 0 R"));
    }
    objects[2] = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << {fonts} >> >> >>"
    )
    .into_bytes();
    objects[3] = stream(content.as_bytes());

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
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

/// The composite font's line: the text below the donors' lines.
fn composite_line(pdf: Vec<u8>) -> String {
    // Only the composite font's runs: when its codes stay unread, its line
    // holds nothing, and a donor's line must not stand in for it.
    let spans = PdfDocument::from_bytes(pdf)
        .expect("parse")
        .extract_spans(0)
        .expect("extract");
    spans
        .iter()
        .filter(|s| s.font_name.starts_with("GHIJKL+"))
        .map(|s| s.text.as_str())
        .collect::<String>()
        .trim()
        .to_string()
}

/// `b` and `d` read through the donor's cmap as the /ToUnicode gives them,
/// so `a` and `c`, which it leaves out, read through the same cmap. The
/// donor is the whole face, every slot drawn; the subset kept its numbering.
#[test]
fn test_codes_left_out_read_through_the_family_cmap_the_tounicode_confirms() {
    let line = composite_line(page(
        &[("ABCDEF", donor(*b"abcd"))],
        "2 beginbfchar <0002> <0062> <0004> <0064> endbfchar",
    ));
    assert_eq!(line, "abcd", "the word reads whole");
}

/// The /ToUnicode gives code 2 `z`, which the donor reads `b`: the numbering
/// is not shown to be shared, and the codes left out stay unread.
#[test]
fn test_codes_left_out_stay_unread_when_the_tounicode_contradicts_the_family_cmap() {
    let line = composite_line(page(
        &[("ABCDEF", donor(*b"abcd"))],
        "2 beginbfchar <0002> <007A> <0004> <0064> endbfchar",
    ));
    assert!(line.contains('z') && line.contains('d'), "mapped codes read: {line:?}");
    assert!(!line.contains('a') && !line.contains('c'), "no borrowed letters: {line:?}");
}

/// One agreeing code is too little evidence of a shared numbering.
#[test]
fn test_codes_left_out_stay_unread_when_only_one_code_confirms_the_family_cmap() {
    let line = composite_line(page(
        &[("ABCDEF", donor(*b"abcd"))],
        "1 beginbfchar <0002> <0062> endbfchar",
    ));
    assert!(line.contains('b'), "the mapped code reads: {line:?}");
    assert!(
        !line.contains('a') && !line.contains('c') && !line.contains('d'),
        "no borrowed letters: {line:?}"
    );
}

/// Two subsets of the family read glyph 3 differently: neither is trusted.
#[test]
fn test_codes_left_out_stay_unread_when_the_family_cmaps_disagree() {
    let line = composite_line(page(
        &[("ABCDEF", donor(*b"abcd")), ("MNOPQR", donor(*b"abqd"))],
        "2 beginbfchar <0002> <0062> <0004> <0064> endbfchar",
    ));
    assert!(line.contains('b') && line.contains('d'), "mapped codes read: {line:?}");
    assert!(
        !line.contains('a') && !line.contains('c') && !line.contains('q'),
        "no borrowed letters: {line:?}"
    );
}

/// A donor numbered afresh (only the glyphs it shows, fewer than the face)
/// lends nothing, though its cmap agrees with the /ToUnicode.
#[test]
fn test_codes_left_out_stay_unread_when_the_family_donor_was_numbered_afresh() {
    let line = composite_line(page(
        &[("ABCDEF", donor_of(&["a", "b", "c", "d"], *b"abcd"))],
        "2 beginbfchar <0002> <0062> <0004> <0064> endbfchar",
    ));
    assert!(line.contains('b') && line.contains('d'), "mapped codes read: {line:?}");
    assert!(!line.contains('a') && !line.contains('c'), "no borrowed letters: {line:?}");
}

/// A subset whose slots are all drawn numbered its glyphs afresh: its
/// glyph 1 is not the face's glyph 1, whatever two codes agree.
#[test]
fn test_codes_left_out_stay_unread_when_the_subset_was_numbered_afresh() {
    let own = truetype::font(
        &glyphs(
            &[
                "g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8", "g9", "g10", "g11",
            ],
            0,
        ),
        &[],
    );
    let line = composite_line(page_with(
        own,
        &[("ABCDEF", donor(*b"abcd"))],
        "2 beginbfchar <0002> <0062> <0004> <0064> endbfchar",
    ));
    assert!(line.contains('b') && line.contains('d'), "mapped codes read: {line:?}");
    assert!(!line.contains('a') && !line.contains('c'), "no borrowed letters: {line:?}");
}

/// A subset whose program names its glyphs characters is read through its
/// own names, never through another subset's cmap.
#[test]
fn test_a_subset_that_names_its_glyphs_does_not_read_a_family_cmap() {
    let line = composite_line(page_with(
        kept_numbering(["x", "y", "z", "w"]),
        &[("ABCDEF", donor(*b"abcd"))],
        "2 beginbfchar <0002> <0062> <0004> <0064> endbfchar",
    ));
    assert!(line.contains('b') && line.contains('d'), "mapped codes read: {line:?}");
    assert!(!line.contains('a') && !line.contains('c'), "no borrowed letters: {line:?}");
}

/// Codes of the /ToUnicode that the donor's cmap does not map confirm
/// nothing.
#[test]
fn test_codes_left_out_stay_unread_when_no_code_overlaps_the_family_cmap() {
    let line = composite_line(page(
        &[("ABCDEF", donor(*b"abcd"))],
        "2 beginbfchar <0005> <0065> <0006> <0066> endbfchar",
    ));
    assert!(!line.contains('a') && !line.contains('c'), "no borrowed letters: {line:?}");
}
