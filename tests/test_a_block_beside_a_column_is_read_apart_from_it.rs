//! A block that stands beside or inside a column (a pull quote level with
//! the column's lines, a card in a row of cards, a caption under its own
//! column, an equation number at the column's edge, a reference in a narrow
//! column of an index) is read as a block of its own: the column's lines
//! follow one another, and the block is read whole where it belongs.

#[allow(dead_code)]
#[path = "common/run_page.rs"]
mod run_page;

use run_page::{before, read, reads};

/// A narrow right column of body lines; to its left a large bold pull quote
/// of two lines level with the column's lines; a bold greeting above both;
/// a left column lower down.
const PULL_QUOTE_BESIDE_A_COLUMN: &str = "\
B0\t10\t100\t280\t430\tDear friends of the river path,
R0\t9.5\t100\t380\t260\tthe trees along the river
R0\t9.5\t100\t380\t248\tgrew tall this summer and
R0\t9.5\t100\t380\t236\tthe benches by the water
R0\t9.5\t100\t380\t224\twere painted a bright green
R0\t9.5\t100\t380\t212\tby the volunteers at last.
B0\t14\t100\t190\t242\tA quiet walk
B0\t14\t100\t190\t226\tby the water
R0\t9.5\t100\t30\t160\tThe next meeting is in the hall
R0\t9.5\t100\t30\t148\ton the first Monday of the month.
";

const COLUMN: &str = "the trees along the river grew tall this summer and the benches \
                      by the water were painted a bright green";

#[test]
#[ignore = "open: the text surface reads a large quote's lines in among the body lines next to it"]
fn test_a_column_beside_a_pull_quote_reads_line_after_line_in_text() {
    let out = read(PULL_QUOTE_BESIDE_A_COLUMN, "text");
    assert!(reads(&out, COLUMN), "the column's lines follow one another:\n{out}");
    assert!(reads(&out, "A quiet walk by the water"), "the quote reads whole:\n{out}");
}

#[test]
fn test_each_line_of_a_column_beside_a_pull_quote_reads_whole_in_text() {
    let out = read(PULL_QUOTE_BESIDE_A_COLUMN, "text");
    for line in [
        "the trees along the river",
        "grew tall this summer and",
        "were painted a bright green",
        "by the volunteers at last",
    ] {
        assert!(reads(&out, line), "the line reads whole:\n{out}");
    }
}

#[test]
fn test_a_column_beside_a_pull_quote_reads_line_after_line_in_html() {
    let out = read(PULL_QUOTE_BESIDE_A_COLUMN, "html");
    assert!(reads(&out, COLUMN), "the column's lines follow one another:\n{out}");
}

/// Three columns of address cards a few tens of points apart, 12 pt lines
/// on a 14 pt pitch, a card's lines one under another.
fn address_cards() -> String {
    let columns: [[&[&str]; 2]; 3] = [
        [
            &[
                "GARDEN CLUB",
                "Rose Lane Hall",
                "12 Rose Lane",
                "Hilltown 1001",
            ],
            &[
                "BOAT HOUSE",
                "River Office",
                "3 Quay Street",
                "Lowford 2002",
            ],
        ],
        [
            &[
                "TRAIN SOCIETY",
                "Station Room",
                "8 Rail Road",
                "Millbury 3003",
                "Open on Sundays",
            ],
            &[
                "WEATHER GROUP",
                "Roof Office",
                "5 Cloud Way",
                "Windham 4004",
            ],
        ],
        [
            &[
                "CHESS CIRCLE",
                "Library Annex",
                "40 Book Row",
                "Stonecross 5005",
            ],
            &["BIRD WATCHERS", "Marsh Hut", "9 Reed Path", "Fenwick 6006"],
        ],
    ];
    let mut rows = String::new();
    for (c, cards) in columns.iter().enumerate() {
        let x = 72 + 166 * c;
        // The columns' lines stand half a line apart, so no row is shared.
        let mut y = 560 - 7 * c;
        for card in cards {
            for (i, line) in card.iter().enumerate() {
                let face = if i == 0 { "B0" } else { "R0" };
                rows.push_str(&format!("{face}\t12\t100\t{x}\t{y}\t{line}\n"));
                y -= 14;
            }
            y -= 28;
        }
    }
    rows
}

#[test]
fn test_address_cards_side_by_side_are_read_card_by_card() {
    let rows = address_cards();
    for surface in ["text", "md", "html"] {
        let out = read(&rows, surface);
        for card in [
            "GARDEN CLUB Rose Lane Hall 12 Rose Lane Hilltown 1001",
            "TRAIN SOCIETY Station Room 8 Rail Road Millbury 3003 Open on Sundays",
            "CHESS CIRCLE Library Annex 40 Book Row Stonecross 5005",
            "BIRD WATCHERS Marsh Hut 9 Reed Path Fenwick 6006",
        ] {
            assert!(reads(&out, card), "{surface}: the card reads whole:\n{out}");
        }
    }
}

/// Two columns of Courier lines. The left column ends above a figure; its
/// caption stands under it past an empty band taller than a paragraph gap,
/// while the right column runs on past the caption's level. Lower down a
/// note line starts in the left column's lane, has a lowered letter, and
/// runs on across the gutter with no gap.
fn caption_and_note() -> String {
    let mut rows = String::new();
    for k in 0..18 {
        let y = 700 - 12 * k;
        rows.push_str(&format!("R2\t10\t100\t72\t{y}\twest {k} the lane runs by the field\n"));
    }
    rows.push_str("R2\t8\t100\t90\t450\tFigure one. A field by the lane\n");
    for k in 0..30 {
        let y = 700 - 12 * k;
        rows.push_str(&format!("R2\t10\t100\t320\t{y}\teast {k} the hill and the wood\n"));
    }
    // Courier 9 pt: 5.4 pt a glyph; 39 glyphs end at 282.6.
    rows.push_str("R2\t9\t100\t72\t300\tNote: the pump sets the level of tank T\n");
    rows.push_str("R2\t6\t100\t282.6\t298.4\tA\n");
    rows.push_str("R2\t9\t100\t286.2\t300\t and the pipe B.\n");
    rows
}

#[test]
fn test_a_caption_under_its_column_is_read_before_the_other_column() {
    let out = read(&caption_and_note(), "text");
    assert!(
        before(&out, "west 17", "Figure one") && before(&out, "Figure one", "east 0"),
        "the caption is read with its column, before the other:\n{out}"
    );
}

#[test]
fn test_a_note_line_across_the_gutter_is_read_whole() {
    let out = read(&caption_and_note(), "text");
    let line = out
        .lines()
        .find(|l| l.contains("level of tank"))
        .unwrap_or_else(|| panic!("the note is read:\n{out}"));
    assert!(
        line.contains("and the pipe B."),
        "the note line is not cut at the gutter:\n{out}"
    );
}

/// The right column of a two-column page: a sentence, an equation of two
/// lines numbered `(4)` at the column's right edge between its lines, and
/// the prose under it.
const NUMBERED_EQUATION: &str = "\
R1\t10\t100\t72\t600\tThe left column tells of the long walk
R1\t10\t100\t72\t588\tover the hills and down into the valley
R1\t10\t100\t72\t576\twhere the old mill stands by the stream
R1\t10\t100\t320\t600\tThe flow of water through the gate is
R4\t10\t100\t380\t580\tflow = width x depth
R4\t10\t100\t380\t566\tspeed = flow / width
R1\t10\t100\t540\t573\t(4)
R1\t10\t100\t320\t546\twhich the keeper reads at every dawn
R1\t10\t100\t320\t534\tbefore the boats come down the river
";

#[test]
fn test_an_equation_number_is_read_with_its_equation_before_the_prose_under_it() {
    let out = read(NUMBERED_EQUATION, "text");
    assert!(before(&out, "flow width", "4"), "the number follows its equation:\n{out}");
    assert!(
        before(&out, "4", "which the keeper reads"),
        "the number precedes the prose under it:\n{out}"
    );
}

/// The right column with a display formula: a letter carrying a raised word
/// and a lowered letter stacked after it, between two sentences.
const DISPLAY_FORMULA: &str = "\
R1\t10\t100\t320\t600\tThe size of the harvest depends on rain.
R4\t12\t100\t400\t580\tH
R4\t7\t100\t409\t585\tcrop
R4\t7\t100\t409\t576\ta
R1\t12\t100\t428\t580\t= 2 r
R1\t10\t100\t320\t560\twhere r counts the rainy days of spring.
";

#[test]
fn test_a_display_formula_is_read_where_it_stands() {
    for surface in ["text", "md"] {
        let out = read(DISPLAY_FORMULA, surface);
        assert!(
            reads(&out, "where r counts the rainy days of spring"),
            "{surface}: the sentence after the formula reads whole:\n{out}"
        );
        assert!(
            matches!(
                (out.find("depends on rain"), out.find("crop"), out.find("where r counts")),
                (Some(a), Some(b), Some(c)) if a < b && b < c
            ),
            "{surface}: the formula is read between its sentences:\n{out}"
        );
    }
}

/// An index page: titles in a column with leader dots, each entry's
/// reference in a narrow column of its own (letters at 8.4 pt, then page
/// numbers at 8.2 pt half an em after them on one baseline), beside the
/// next column of titles. `invisible` sets the text as a recogniser's
/// invisible layer over a page image.
fn index_page(invisible: bool) -> String {
    let mut rows = String::new();
    if invisible {
        rows.push_str("img\t0\t0\t612\t792\nmode\t3\n");
    }
    for (k, (title, letters, pages)) in [
        ("Boats and oars", "Vol A.", "12/14"),
        ("Garden tools", "Vol B.", "20/22"),
        ("Weather signs", "Vol C.", "31/35"),
    ]
    .iter()
    .enumerate()
    {
        let y = 600 - 14 * k;
        rows.push_str(&format!("R1\t9\t100\t60\t{y}\t{title}\n"));
        rows.push_str(&format!("R1\t9\t100\t140\t{y}\t..............\n"));
        rows.push_str(&format!("R1\t8.4\t100\t200\t{y}\t{letters}\n"));
        rows.push_str(&format!("R1\t8.2\t100\t228\t{y}\t{pages}\n"));
        rows.push_str(&format!("R1\t9\t100\t300\t{y}\tPart {} of the list\n", k + 1));
    }
    rows
}

#[test]
fn test_a_reference_on_a_visible_index_page_is_read_whole() {
    for surface in ["text", "md"] {
        let out = read(&index_page(false), surface);
        assert!(reads(&out, "Vol B. 20/22"), "{surface}: the reference reads whole:\n{out}");
    }
}

#[test]
fn test_a_reference_on_an_invisible_text_layer_is_read_whole() {
    for surface in ["text", "md"] {
        let out = read(&index_page(true), surface);
        assert!(reads(&out, "Vol B. 20/22"), "{surface}: the reference reads whole:\n{out}");
    }
}
