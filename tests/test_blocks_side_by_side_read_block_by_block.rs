//! Blocks set side by side read one block after another: address cards in
//! three columns, cards under header lines that span one gutter, short
//! lines beside a paragraph at another leading, a three-column page, a
//! two-column page with a turned margin stamp and a running head reaching
//! past the page; while a single column of prose with inline formulas, and
//! two tables side by side under running text, are not cut into columns.
//!
//! Every page is built by hand: plain words at round places.

mod common;

use common::run_page::{before, read, reads};
use common::text_pages::width;
use pdf_oxide::PdfDocument;

fn run(face: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("{face}\t{size}\t100\t{x}\t{y}\t{text}\n")
}

fn block(x: f32, top: f32, pitch: f32, size: f32, lines: &[&str]) -> String {
    lines
        .iter()
        .enumerate()
        .map(|(i, l)| run("R0", size, x, top - pitch * i as f32, l))
        .collect()
}

const CARDS: [[&str; 4]; 3] = [
    [
        "Harbour Office",
        "Mary Stone",
        "12 Quay Street",
        "Port Hill",
    ],
    ["Garden Centre", "Tom Reed", "4 Orchard Lane", "Green Vale"],
    ["Railway Museum", "Anna Field", "9 Station Road", "Old Town"],
];

/// Three columns of address cards, each card a name, an office and an
/// address set line by line, the cards of a row a blank line apart from the
/// next row's; each line most of its column's width.
const CARD_COLUMNS: [&[&[&str]]; 3] = [
    &[
        &[
            "Harbour Office Enquiries",
            "Mary Stone, Harbour Clerk",
            "12 Quay Street, Port Hill",
            "harbour@example.org",
        ],
        &[
            "Lock Keepers Cottage",
            "Paul Brook, Lock Keeper",
            "Canal Road, Mill End",
            "locks@example.org",
        ],
    ],
    &[
        &[
            "Garden Centre and Shop",
            "Tom Reed, Head Gardener",
            "4 Orchard Lane, Green Vale",
            "garden@example.org",
        ],
        &[
            "Allotment Society Office",
            "Ruth Lake, Secretary",
            "Allotment Lane, Green Vale",
            "plots@example.org",
        ],
    ],
    &[
        &[
            "Railway Museum Office",
            "Anna Field, Curator",
            "9 Station Road, Old Town",
            "museum@example.org",
        ],
        &[
            "Bus Station Help Desk",
            "Ned Moor, Station Clerk",
            "Market Square, Old Town",
            "buses@example.org",
        ],
    ],
];

fn cards_page() -> String {
    let mut page = run("B0", 14.0, 72.0, 740.0, "Local Services");
    for (c, x) in [72.0, 250.0, 428.0].iter().enumerate() {
        let mut y = 700.0;
        for card in CARD_COLUMNS[c] {
            page += &block(*x, y, 14.0, 12.0, card);
            y -= 14.0 * (card.len() + 1) as f32;
        }
    }
    page
}

#[test]
fn test_address_cards_in_three_columns_read_card_by_card() {
    let page = cards_page();
    let cards: Vec<&[&str]> = CARD_COLUMNS
        .iter()
        .flat_map(|c| c.iter().copied())
        .collect();
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        for card in &cards {
            assert!(reads(&out, &card.join(" ")), "{surface}: a card reads whole:\n{out}");
        }
    }
    let text = read(&page, "text");
    for line in text.lines() {
        let holds = cards
            .iter()
            .filter(|c| c.iter().any(|l| line.contains(l)))
            .count();
        assert!(holds <= 1, "a line holds lines of two cards: {line:?}\n{text}");
    }
}

#[test]
fn test_header_lines_over_the_second_gutter_keep_the_third_column_apart() {
    // Header lines that run from the second column over the second gutter
    // into the third, then three columns of cards under them.
    let mut page =
        run("R0", 10.0, 250.0, 750.0, "Opening hours are the same on every day of the week.");
    page += &run(
        "R0",
        10.0,
        250.0,
        737.0,
        "Please call ahead before you visit any of these places.",
    );
    for (c, x) in [72.0, 250.0, 428.0].iter().enumerate() {
        page += &block(*x, 700.0, 14.0, 12.0, &CARDS[c]);
    }
    let md = read(&page, "md");
    for line in md.lines() {
        let holds = CARDS
            .iter()
            .filter(|c| c.iter().any(|l| line.contains(l)))
            .count();
        assert!(holds <= 1, "a line joins two columns' cards: {line:?}\n{md}");
    }
    assert!(reads(&md, &CARDS[2].join(" ")), "the third card reads whole:\n{md}");
}

#[test]
fn test_short_lines_beside_a_paragraph_at_a_drifting_leading_read_whole() {
    // A question and four choices in small type, 10 pt apart, beside an
    // answer in slightly larger type at 12.5 pt: the two blocks begin
    // together and drift apart line by line.
    let question = [
        "Which bird sings at dawn?",
        "a. The robin",
        "b. The owl",
        "c. The bat",
        "d. The moth",
    ];
    let answer = [
        "The robin is often the first bird",
        "heard in the morning, singing from",
        "a high branch before the sun rises",
        "over the garden wall and the roofs",
        "of the houses along the lane.",
    ];
    let mut page = block(72.0, 700.0, 10.0, 8.0, &question);
    page += &block(240.0, 700.0, 12.5, 9.0, &answer);
    for surface in ["text", "md"] {
        let out = read(&page, surface);
        assert!(
            reads(&out, &question.join(" ")),
            "{surface}: the short lines read whole:\n{out}"
        );
        assert!(reads(&out, &answer.join(" ")), "{surface}: the paragraph reads whole:\n{out}");
    }
}

#[test]
fn test_a_three_column_page_reads_each_column_whole() {
    let cols = [
        [
            "Snow fell on the hills",
            "through the night and",
            "the roads were closed",
            "until the plough came.",
        ],
        [
            "In the village the baker",
            "opened early and sold",
            "warm bread to everyone",
            "who walked to his shop.",
        ],
        [
            "By noon the sun was out",
            "and children were out on",
            "their sledges until the",
            "light began to fade.",
        ],
    ];
    let mut page = String::new();
    for (c, x) in [72.0, 250.0, 428.0].iter().enumerate() {
        page += &block(*x, 700.0, 13.0, 10.0, &cols[c]);
    }
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        for col in &cols {
            assert!(reads(&out, &col.join(" ")), "{surface}: a column reads whole:\n{out}");
        }
        assert!(before(&out, cols[1][3], cols[2][0]), "{surface}: second before third:\n{out}");
    }
}

#[test]
fn test_a_single_column_with_inline_formulas_in_many_runs_is_read_line_by_line() {
    // One column of prose whose lines are cut into short runs at every
    // change of face, the cuts falling at different places on each line.
    let lines: [&[(&str, &str)]; 6] = [
        &[
            ("R0", "Let the length of the fence be "),
            ("R4", "a"),
            ("R0", " metres and its height be "),
            ("R4", "b"),
            ("R0", " metres."),
        ],
        &[
            ("R0", "Then the paint needed is "),
            ("R4", "a"),
            ("R0", " times "),
            ("R4", "b"),
            ("R0", " times the number of coats."),
        ],
        &[
            ("R0", "For a fence of "),
            ("R4", "a"),
            ("R0", " = 20 and "),
            ("R4", "b"),
            ("R0", " = 2 with two coats we need eighty."),
        ],
        &[
            ("R0", "A second fence beside the shed has "),
            ("R4", "c"),
            ("R0", " = 12 metres of length,"),
        ],
        &[
            ("R0", "so it takes "),
            ("R4", "c"),
            ("R0", " times "),
            ("R4", "b"),
            ("R0", " times two, or forty-eight square metres."),
        ],
        &[("R0", "The garden needs one hundred and twenty-eight square metres in all.")],
    ];
    let mut page = String::new();
    let mut plain = Vec::new();
    for (i, parts) in lines.iter().enumerate() {
        let y = 700.0 - 14.0 * i as f32;
        let mut pen = 72.0;
        let mut line = String::new();
        for (face, text) in parts.iter() {
            page += &run(face, 10.0, pen, y, text);
            pen += width(text, 10.0);
            line.push_str(text);
        }
        plain.push(line);
    }
    let text = read(&page, "text");
    assert!(reads(&text, &plain.join(" ")), "the column is read line by line:\n{text}");
}

#[test]
fn test_two_tables_side_by_side_under_running_text_keep_their_rows_whole() {
    let mut page = String::new();
    for (i, l) in [
        "The two tables below give the number of boats and of crew in each harbour,",
        "first for the spring season and then for the autumn season of the year.",
    ]
    .iter()
    .enumerate()
    {
        page += &run("R0", 10.0, 72.0, 720.0 - 13.0 * i as f32, l);
    }
    let rows = [
        ("North", "12", "30"),
        ("South", "8", "21"),
        ("East", "15", "44"),
        ("West", "6", "17"),
    ];
    for (t, x) in [72.0, 330.0].iter().enumerate() {
        page += &run("B0", 10.0, *x, 670.0, if t == 0 { "Spring" } else { "Autumn" });
        page += &run("B0", 10.0, x + 90.0, 670.0, "Boats");
        page += &run("B0", 10.0, x + 160.0, 670.0, "Crew");
        for (i, (a, b, c)) in rows.iter().enumerate() {
            let y = 655.0 - 14.0 * i as f32;
            page += &run("R0", 10.0, *x, y, a);
            page += &run("R0", 10.0, x + 90.0, y, b);
            page += &run("R0", 10.0, x + 160.0, y, c);
        }
    }
    let text = read(&page, "text");
    for (a, b, c) in rows {
        let row = format!("{a} {b} {c}");
        assert!(
            text.lines().any(|l| l
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .contains(&row)),
            "a table row is read on one line: {row}\n{text}"
        );
    }
    assert!(
        reads(&text, "harbour first for the spring season"),
        "the running text reads whole:\n{text}"
    );
}

#[test]
fn test_two_columns_are_found_past_a_turned_margin_stamp_and_a_running_head_past_the_page() {
    // Two columns, a running head whose run reaches far past the page's
    // right edge, and a stamp turned up the left margin.
    let left = [
        "The ferry crosses the bay",
        "twice a day in summer and",
        "once a day in the winter",
        "when the sea is rough.",
    ];
    let right = [
        "Tickets are sold on the quay",
        "at the small blue kiosk by",
        "the gate, and children ride",
        "for half the adult fare.",
    ];
    let mut c = String::new();
    c += "BT /F1 9 Tf 72 750 Td (Harbour notes for visitors                                                                                                                  ) Tj ET\n";
    c += "BT /F1 9 Tf 0 1 -1 0 40 200 Tm (Received at the harbour office on the first of May) Tj ET\n";
    for (i, (l, r)) in left.iter().zip(right.iter()).enumerate() {
        let y = 700 - 13 * i;
        c += &format!("BT /F1 10 Tf 72 {y} Td ({l}) Tj ET\nBT /F1 10 Tf 330 {y} Td ({r}) Tj ET\n");
    }
    let doc = PdfDocument::from_bytes(common::one_page(&c)).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(reads(&text, &left.join(" ")), "the left column reads whole:\n{text}");
    assert!(reads(&text, &right.join(" ")), "the right column reads whole:\n{text}");
}

#[test]
fn test_prose_set_a_word_per_run_beside_a_table_at_a_columns_head_reads_column_by_column() {
    // A two-column page set a word per run; a small table of figures at the
    // top of the right column, the columns' lines level below it.
    let word_runs = |x: f32, y: f32, line: &str| {
        let mut out = String::new();
        let mut pen = x;
        for w in line.split(' ') {
            out += &run("R0", 10.0, pen, y, w);
            pen += width(w, 10.0) + width(" ", 10.0);
        }
        out
    };
    let left = [
        "The farm grows three crops on",
        "the fields beside the river and",
        "sells them at the market in town",
        "every Saturday through the year.",
        "Oats go to the horses at home.",
    ];
    let right = [
        "Barley is the best of the three",
        "when the summer has been wet.",
    ];
    let mut page = String::new();
    for (i, l) in left.iter().enumerate() {
        page += &word_runs(72.0, 700.0 - 13.0 * i as f32, l);
    }
    for (i, (a, b)) in [("Oats", "14"), ("Barley", "22"), ("Wheat", "31")]
        .iter()
        .enumerate()
    {
        let y = 700.0 - 13.0 * i as f32;
        page += &run("R0", 10.0, 320.0, y, a);
        page += &run("R0", 10.0, 440.0, y, b);
    }
    for (i, l) in right.iter().enumerate() {
        page += &word_runs(320.0, 661.0 - 13.0 * i as f32, l);
    }
    let text = read(&page, "text");
    assert!(reads(&text, &left.join(" ")), "the left column reads whole:\n{text}");
    assert!(reads(&text, &right.join(" ")), "the right column reads whole:\n{text}");
}
