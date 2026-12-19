//! On a tagged page, marked content is read where it stands on the page:
//! a one-space show whose span carries a space as its replacement text,
//! with a dot leader starting inside that space's advance, still parts a
//! contents title from its leader (with or without replacement text); and a
//! raised mark and the rest of a line that no structure element owns are
//! read on their line, before the list under it, which reads whole. All
//! text is invented.

mod common;

use common::run_page::reads;
use common::stream_page::{page, tagged_page, Font};
use common::tagged_update::{tagged, Elem, Kid};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const MEDIA: [f32; 4] = [0.0, 0.0, 595.0, 842.0];

fn font(
    name: &'static str,
    face: &'static str,
    cid: bool,
    glyphs: &'static [(u32, f32, &'static str)],
) -> Font {
    Font {
        name,
        face,
        cid,
        glyphs,
        flags: 32,
        italic: 0.0,
        ascent: 900.0,
        descent: -220.0,
        cap: 720.0,
        bbox: [-200.0, -220.0, 1200.0, 900.0],
    }
}

const TITLE: &[(u32, f32, &str)] = &[
    (3, 278.0, " "),
    (0x40, 611.0, "T"),
    (0x41, 278.0, "I"),
    (0x42, 722.0, "D"),
    (0x43, 667.0, "E"),
    (0x44, 722.0, "A"),
    (0x45, 722.0, "B"),
    (0x46, 611.0, "L"),
    (0x47, 667.0, "S"),
];
const SPACE: &[(u32, f32, &str)] = &[(32, 226.0, " ")];
const LEADER: &[(u32, f32, &str)] = &[(32, 226.0, " "), (46, 267.0, ".")];
const DOTS: &str = "..............................";

/// A space, the title "TIDE TABLES" (ends at x 145.56), a one-space show
/// at 145.6 and a dot leader from 146.2, each its own marked span in a
/// page-wide clip.
const CONTENTS_LINE: &str = "\
/Span <</MCID 0>> BDC q 0 0 595 842 re W* n BT /S1 10 Tf 1 0 0 1 62 400 Tm [( )] TJ ET Q EMC\n\
/Span <</MCID 1>> BDC q 0 0 595 842 re W* n BT /T1 10 Tf 1 0 0 1 80 400 Tm \
[<0040004100420043> 0 <0003> 0 <00400044004500460043> 0 <0047>] TJ ET Q EMC\n\
/Span <</MCID 2>> BDC q 0 0 595 842 re W* n BT /L1 10 Tf 1 0 0 1 145.6 400 Tm [( )] TJ ET Q EMC\n\
/Span <</MCID 3>> BDC q 0 0 595 842 re W* n BT /L1 10 Tf 1 0 0 1 146.2 400 Tm -0.02 Tc \
[(..............................)] TJ ET Q EMC\n";

fn contents_line(tags: &[Option<&str>]) -> String {
    let fonts = [
        font("T1", "Titleface-Bold", true, TITLE),
        font("S1", "Bodyface", false, SPACE),
        font("L1", "Bodyface-Bold", false, LEADER),
    ];
    PdfDocument::from_bytes(tagged_page(CONTENTS_LINE, tags, &fonts, MEDIA))
        .expect("open")
        .extract_text(0)
        .expect("text")
}

#[test]
fn test_a_tagged_space_under_a_dot_leader_parts_the_title_from_it() {
    let t = contents_line(&[Some(" "), None, Some(" "), Some(DOTS)]);
    assert!(t.contains("TIDE TABLES"), "{t:?}");
    assert!(!t.contains("TABLES."), "the leader is not glued to the title: {t:?}");
    assert!(t.contains("TABLES ."), "one space parts them: {t:?}");
    assert!(!t.contains("TABLES  "), "only one: {t:?}");
}

#[test]
fn test_a_space_under_a_dot_leader_parts_the_title_without_replacement_text() {
    let t = contents_line(&[None, None, None, None]);
    assert!(t.contains("TIDE TABLES ."), "{t:?}");
}

/// Every printable ASCII character, half an em wide.
fn even_font() -> &'static [(u32, f32, &'static str)] {
    let glyphs: Vec<(u32, f32, &'static str)> = (32u8..127)
        .map(|c| {
            let s: &'static str = Box::leak((c as char).to_string().into_boxed_str());
            (u32::from(c), 500.0, s)
        })
        .collect();
    Box::leak(glyphs.into_boxed_slice())
}

/// A sentence ends; a raised mark and the rest of the line follow, marked
/// content no element owns; a two-item list under it is in the structure.
const LINE_AND_LIST: &str = "\
/P <</MCID 0>> BDC BT /A1 11 Tf 1 0 0 1 72 700 Tm (The ferry left the quay at dawn.) Tj ET EMC\n\
/Span <</MCID 1>> BDC BT /A1 7 Tf 1 0 0 1 249 704 Tm (1) Tj ET EMC\n\
/P <</MCID 2>> BDC BT /A1 11 Tf 1 0 0 1 256 700 Tm (Its deck was wet with spray.) Tj ET EMC\n\
/LBody <</MCID 3>> BDC BT /A1 11 Tf 1 0 0 1 90 670 Tm (- ropes coiled on the bow) Tj ET EMC\n\
/LBody <</MCID 4>> BDC BT /A1 11 Tf 1 0 0 1 90 652 Tm (- nets hung up to dry) Tj ET EMC\n";

const TREE: &[Elem] = &[
    Elem {
        role: "Sect",
        parent: None,
        kids: &[Kid::Elem(1), Kid::Elem(2)],
    },
    Elem {
        role: "P",
        parent: Some(0),
        kids: &[Kid::Mcid(0)],
    },
    Elem {
        role: "L",
        parent: Some(0),
        kids: &[Kid::Elem(3), Kid::Elem(5)],
    },
    Elem {
        role: "LI",
        parent: Some(2),
        kids: &[Kid::Elem(4)],
    },
    Elem {
        role: "LBody",
        parent: Some(3),
        kids: &[Kid::Mcid(3)],
    },
    Elem {
        role: "LI",
        parent: Some(2),
        kids: &[Kid::Elem(6)],
    },
    Elem {
        role: "LBody",
        parent: Some(5),
        kids: &[Kid::Mcid(4)],
    },
];

fn line_and_list_md() -> String {
    let fonts = [font("A1", "Evenface", false, even_font())];
    let pdf = tagged(&page(LINE_AND_LIST, &fonts, [0.0, 0.0, 612.0, 792.0]), TREE, 5, &[]);
    PdfDocument::from_bytes(pdf)
        .expect("open")
        .to_markdown(0, &ConversionOptions::default())
        .expect("md")
}

#[test]
fn test_unowned_marked_content_is_read_on_its_line() {
    let md = line_and_list_md();
    assert!(
        reads(&md, "quay at dawn 1 Its deck was wet with spray"),
        "the rest of the line follows its sentence:\n{md}"
    );
}

#[test]
fn test_the_list_under_unowned_marked_content_reads_whole() {
    let md = line_and_list_md();
    assert!(reads(&md, "ropes coiled on the bow"), "{md}");
    assert!(reads(&md, "nets hung up to dry"), "{md}");
}
