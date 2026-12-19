//! Labels, captions, headings and cells read whole and with what they
//! belong to: a label with its value, a leadered label with its cell, bold
//! labels before a column of colons with their values, a footnote under a
//! table as one line, captions of two tables side by side each whole, a
//! heading beside a table of figures whole, close header cells apart,
//! prose around a code listing in order, a paragraph with bracketed figures
//! under a table whole, a column paragraph broken at a hyphen where a
//! turned margin stamp ends whole, the descriptions of a register block
//! once each, and day names of a timetable read apart.

mod common;

use common::run_page::{read, words};
use common::sized_page;
use common::text_pages::width;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn run(face: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("{face}\t{size}\t100\t{}\t{y}\t{text}\n", x.round())
}

fn right(face: &str, size: f32, right: f32, y: f32, text: &str) -> String {
    run(face, size, right - width(text, size), y, text)
}

fn joined(s: &str) -> String {
    words(s).join(" ")
}

const LEFT: [&str; 8] = [
    "The garden path runs down past the old",
    "apple trees to the stream, where a small",
    "wooden bridge leads over to the meadow.",
    "In spring the grass is full of flowers",
    "and the bees work from dawn to dusk.",
    "By summer the hay is cut and stacked",
    "in the barn beside the farm house, and",
    "the children play in the long shadows.",
];
const RIGHT: [&str; 8] = [
    "The train leaves the station at nine",
    "and follows the river for an hour before",
    "climbing into the hills, where the line",
    "turns through a tunnel and comes out",
    "above a lake. Most travellers get off",
    "at the next town to walk the shore",
    "path back down to the valley below, and",
    "catch the evening train home again.",
];

#[test]
fn test_a_label_beside_its_value_is_read_on_the_values_line() {
    let pairs = [
        ("Name", "Riverside Garden Club newsletter for the spring"),
        ("Place", "The old boat house at the end of the harbour"),
        ("Time", "Every Saturday morning from nine until noon"),
    ];
    let mut rows = String::new();
    for (i, (l, v)) in pairs.iter().enumerate() {
        let y = 700.0 - 30.0 * i as f32;
        rows += &run("B0", 9.0, 72.0, y, l);
        rows += &run("R0", 9.0, 180.0, y, v);
    }
    let text = read(&rows, "text");
    for (l, v) in pairs {
        assert!(
            text.lines()
                .any(|line| line.contains(l) && line.contains(v)),
            "{l}: {text}"
        );
    }
}

#[test]
fn test_a_leadered_row_label_is_read_with_its_cell() {
    let cells = [
        ("Length", "9 metres"),
        ("Beam", "3 metres"),
        ("Sails", "two, a main and a jib set"),
        ("Crew", "four"),
    ];
    let mut rows = String::new();
    for (i, l) in LEFT[..3].iter().enumerate() {
        rows += &run("R0", 10.0, 72.0, 720.0 - 12.0 * i as f32, l);
    }
    let mut y = 680.0;
    for (label, cell) in cells {
        let dots = ((90.0 - width(label, 9.0)) / width(". ", 9.0)) as usize;
        rows += &run("R0", 9.0, 80.0, y, format!("{label} {}", ". ".repeat(dots)).trim_end());
        rows += &run("R0", 9.0, 180.0, y, cell);
        y -= 12.0;
    }
    for (i, l) in LEFT[3..].iter().enumerate() {
        rows += &run("R0", 10.0, 72.0, y - 6.0 - 12.0 * i as f32, l);
    }
    for (i, r) in RIGHT.iter().enumerate() {
        rows += &run("R0", 10.0, 320.0, 720.0 - 12.0 * i as f32, r);
    }
    rows += &run("R0", 11.0, 300.0, 60.0, "12");
    for surface in ["text", "md", "html"] {
        let have = joined(&read(&rows, surface));
        for (label, cell) in cells {
            let at = have
                .find(label)
                .unwrap_or_else(|| panic!("{surface}: {label}: {have}"));
            assert!(
                have[at + label.len()..]
                    .trim_start()
                    .starts_with(&joined(cell)),
                "{surface}: {cell} after {label}: {have}"
            );
        }
    }
}

#[test]
fn test_bold_labels_before_a_column_of_colons_read_with_their_values() {
    let pairs = [
        ("BOAT NAME", "Blue Heron"),
        ("Hull", "WH-2047"),
        ("Owner", "Harbour Club"),
        ("Berth", "C12"),
    ];
    let mut rows = String::new();
    for (i, (l, v)) in pairs.iter().enumerate() {
        let y = 700.0 - 16.0 * i as f32;
        rows += &right("B0", 10.0, 200.0, y, l);
        rows += &run("R0", 10.0, 206.0, y, ":");
        rows += &run("R0", 10.0, 216.0, y, v);
    }
    let md = read(&rows, "md");
    for (l, v) in pairs {
        let line = md
            .lines()
            .find(|x| x.contains(l))
            .unwrap_or_else(|| panic!("{l}: {md}"));
        assert!(line.contains(v) && !line.trim_start().starts_with('#'), "{l}: {md}");
    }
}

#[test]
fn test_a_footnote_under_a_table_reads_whole() {
    let mut rows = String::new();
    for (i, (p, d)) in [
        ("Supply level", "3.3 V"),
        ("Standby draw", "2 mA"),
        ("Run draw", "40 mA"),
        ("Start time", "10 ms"),
    ]
    .iter()
    .enumerate()
    {
        let y = 700.0 - 14.0 * i as f32;
        rows += &run("R0", 9.0, 72.0, y, p);
        rows += &run("R0", 9.0, 250.0, y, d);
    }
    let first = "Note one: the level is measured at the pump inlet";
    let x = 72.0 + width(first, 8.0);
    rows += &format!("R0\t8\t100\t72\t630\t{first}\n");
    rows += &format!("R0\t8\t100\t{x}\t630\tand\n");
    rows += &format!("R0\t8\t100\t{}\t630\t Q is the flow at full load.\n", x + width("and", 8.0));
    let text = read(&rows, "text");
    let line: String = text
        .lines()
        .find(|l| l.contains("Note one"))
        .expect("the footnote")
        .split_whitespace()
        .collect();
    assert!(line.contains("inletandQistheflowatfullload."), "{text}");
}

#[test]
fn test_side_by_side_table_captions_are_each_read_whole() {
    let mut rows = run(
        "R0",
        10.0,
        72.0,
        740.0,
        "The survey counted birds at two lakes over the summer, and the figures below give the totals for",
    );
    rows += &run(
        "R0",
        10.0,
        72.0,
        728.0,
        "each lake by month and by kind of bird seen from the shore.",
    );
    let left = [
        "Table 5. Birds seen at the upper",
        "lake from May to August, counted",
        "from the north shore.",
    ];
    let right_caption = [
        "Table 6. Birds seen at the lower",
        "lake from May to August, counted",
        "from the boat house.",
    ];
    for (i, (a, b)) in left.iter().zip(right_caption).enumerate() {
        rows += &run("R0", 9.0, 72.0, 700.0 - 11.0 * i as f32, a);
        rows += &run("R0", 9.0, 320.0, 700.0 - 11.0 * i as f32, b);
    }
    for base in [72.0, 320.0] {
        for k in 0..7 {
            rows += &format!("re\t{base}\t{}\t220\t0\n", 662 - 12 * k);
        }
        for x in [0.0, 100.0, 160.0, 220.0] {
            rows += &format!("re\t{}\t590\t0\t72\n", base + x);
        }
        for (x, h) in [(4.0, "Bird"), (104.0, "May"), (164.0, "June")] {
            rows += &run("B0", 9.0, base + x, 652.0, h);
        }
        for (i, r) in [
            ["Heron", "12", "15"],
            ["Swan", "8", "9"],
            ["Duck", "40", "52"],
            ["Grebe", "6", "4"],
            ["Coot", "3", "5"],
        ]
        .iter()
        .enumerate()
        {
            let y = 640.0 - 12.0 * i as f32;
            for (x, c) in [4.0, 104.0, 164.0].iter().zip(r) {
                rows += &run("R0", 9.0, base + x, y, c);
            }
        }
    }
    rows += &run(
        "R0",
        10.0,
        72.0,
        570.0,
        "Both lakes saw more ducks in June than in May, while the herons stayed about the same.",
    );
    for surface in ["md", "html"] {
        let have = joined(&read(&rows, surface));
        assert!(have.contains(&joined(&left.join(" "))), "{surface}: {have}");
        assert!(have.contains(&joined(&right_caption.join(" "))), "{surface}: {have}");
    }
}

#[test]
fn test_a_heading_beside_a_table_of_figures_is_read_whole() {
    let mut rows = run("B0", 16.0, 360.0, 720.0, "Life on the");
    rows += &run("B0", 16.0, 360.0, 700.0, "Upper River");
    for (x, h) in [(180.0, "Boats"), (240.0, "Crew"), (300.0, "Days")] {
        rows += &right("B0", 9.0, x, 700.0, h);
    }
    for (i, l) in [
        "Mill reach",
        "Bridge reach",
        "Weir pool",
        "Lock cut",
        "Ferry bend",
    ]
    .iter()
    .enumerate()
    {
        let y = 686.0 - 12.0 * i as f32;
        rows += &run("R0", 9.0, 72.0, y, l);
        for (x, v) in [180.0, 240.0, 300.0]
            .iter()
            .zip([4 + i, 12 + 3 * i, 30 + 5 * i])
        {
            rows += &right("R0", 9.0, *x, y, &v.to_string());
        }
    }
    for (i, l) in [
        "The harbour has grown each year as",
        "more families keep a small boat for",
        "summer trips along the coast.",
    ]
    .iter()
    .enumerate()
    {
        rows += &run("R0", 10.0, 360.0, 680.0 - 12.0 * i as f32, l);
    }
    let md = read(&rows, "md");
    let have = joined(&md);
    assert!(have.contains("Life on the Upper River"), "{md}");
    let html = read(&rows, "html");
    assert!(joined(&html).contains("Life on the Upper River"), "{html}");
    let at = |w: &str| have.find(w).unwrap_or_else(|| panic!("{w}: {md}"));
    assert!(at("Boats") < at("Crew") && at("Crew") < at("Days"), "{md}");
}

#[test]
fn test_a_tables_header_cells_read_apart_in_markdown() {
    let heads = ["Small (<1)", "Medium (1 to 5)", "Large (>5)"];
    let mut rows = String::new();
    let mut x = 72.0;
    let mut xs = Vec::new();
    for h in heads {
        rows += &run("B0", 8.0, x, 700.0, h);
        xs.push(x);
        x += width(h, 8.0) + 12.0;
    }
    for i in 0..4 {
        let y = 688.0 - 10.0 * i as f32;
        for (x, h) in xs.iter().zip(heads) {
            rows += &run("R0", 8.0, *x, y, &(10 + 7 * i + h.len()).to_string());
        }
        rows += &run("R0", 8.0, 330.0, y, &(20 + i).to_string());
        rows += &run("R0", 8.0, 390.0, y, &(30 + i).to_string());
    }
    rows += &run("B0", 8.0, 330.0, 700.0, "Spring");
    rows += &run("B0", 8.0, 390.0, 700.0, "Autumn");
    let md = read(&rows, "md");
    let head = md.lines().find(|l| l.contains("Small")).expect("header");
    for h in heads {
        assert!(head.contains(&format!("| {h} |")), "{h}: {md}");
    }
}

#[test]
fn test_prose_around_a_code_listing_reads_in_order() {
    let before = [
        "Before planting, the gardener writes a short list of the beds",
        "and what goes in each one, so that nothing is forgotten when",
        "the seeds arrive in the post.",
    ];
    let code = [
        "bed north = carrots, onions",
        "bed south = beans, peas",
        "bed west = herbs",
    ];
    let after = [
        "The list then goes on the shed door, where everyone",
        "can see which bed is ready and which still needs to be",
        "dug over before the first frost has passed.",
    ];
    let mut rows = String::new();
    for (i, l) in before.iter().enumerate() {
        rows += &run("R0", 10.0, 72.0, 720.0 - 12.0 * i as f32, l);
    }
    for (i, l) in code.iter().enumerate() {
        rows += &run("R2", 9.0, 90.0, 672.0 - 11.0 * i as f32, l);
    }
    rows += &run("R0", 10.0, 87.0, 612.0, after[0]);
    rows += &run("R0", 10.0, 72.0, 600.0, after[1]);
    rows += &run("R0", 10.0, 72.0, 588.0, after[2]);
    let md = read(&rows, "md");
    let a = md.find(before[2]).expect("before");
    let b = md.find(after[0]).expect("after");
    assert!(a < b, "{md}");
    let para = md[b..].lines().next().unwrap_or("");
    assert!(para.contains(after[2]), "the indented first line opens the paragraph: {md}");
}

#[test]
fn test_a_paragraph_with_bracketed_figures_under_a_table_reads_whole() {
    let mut rows = run("R0", 9.0, 72.0, 740.0, "Table 2. Visits to the gardens by group");
    let xs = [
        (220.0, "Spring"),
        (300.0, "p"),
        (380.0, "Summer"),
        (460.0, "p"),
    ];
    rows += &run("B0", 9.0, 72.0, 726.0, "Group");
    for (x, h) in xs {
        rows += &right("B0", 9.0, x, 726.0, h);
    }
    for (i, r) in [
        ["Families", "33", "< .001", "47", "< .001"],
        ["Schools", "45", ".004", "29", ".379"],
        ["Walkers", "20", "< .001", "8", ".084"],
    ]
    .iter()
    .enumerate()
    {
        let y = 712.0 - 12.0 * i as f32;
        rows += &run("R0", 9.0, 72.0, y, r[0]);
        for ((x, _), v) in xs.iter().zip(&r[1..]) {
            rows += &right("R0", 9.0, *x, y, v);
        }
    }
    let para = [
        "Families came most often in spring [w2 = 4.22,",
        "p = .004], and schools in summer, while the",
        "walkers kept a steady pace through the year",
        "[r2 = 5.29, d < .001].",
    ];
    for (i, l) in para.iter().enumerate() {
        rows += &run("R0", 10.0, 72.0, 660.0 - 12.0 * i as f32, l);
        rows += &run("R0", 10.0, 320.0, 660.0 - 12.0 * i as f32, RIGHT[i]);
    }
    let md = read(&rows, "md");
    assert!(md.lines().any(|l| l.contains(&para.join(" "))), "{md}");
}

#[test]
fn test_a_turned_margin_stamp_leaves_a_hyphen_broken_paragraph_whole() {
    let left = [
        "The harbour keeps a list of every boat",
        "moored in the inner basin, with the",
        "owner's name and the length of the hull.",
    ];
    let right_column = [
        "The harbour master walks the pontoons",
        "every morning to check the ropes and the",
        "fenders, and writes down any boat whose",
        "mast-",
        "head light is broken or whose cover is",
        "loose after a windy night.",
    ];
    let line = |x: f32, y: f32, t: &str| format!("BT /F1 10 Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET\n");
    let mut c = line(72.0, 720.0, "Boats");
    for (i, l) in left.iter().enumerate() {
        c += &line(72.0, 706.0 - 12.0 * i as f32, l);
    }
    for (i, l) in right_column.iter().enumerate() {
        c += &line(320.0, 720.0 - 12.0 * i as f32, l);
    }
    c += "BT /F1 14 Tf 0 1 -1 0 40 510 Tm (Harbour notes 12 May copy) Tj ET\n";
    let doc = PdfDocument::from_bytes(sized_page(&c, (612.0, 792.0), "", "", &[])).expect("open");
    let opts = ConversionOptions::default();
    let md = doc.to_markdown(0, &opts).expect("md");
    let para = md
        .lines()
        .find(|l| l.contains("boat whose mast"))
        .expect("paragraph");
    assert!(para.contains("head light is broken"), "{md}");
    let html = doc.to_html(0, &opts).expect("html");
    let start = html.find("boat whose mast").expect("paragraph");
    let end = html.find("head light is broken").expect("continuation");
    assert!(end > start && !html[start..end].contains("</p>"), "{html}");
}

#[test]
fn test_a_register_blocks_descriptions_are_printed_once() {
    let mut rows = run("B0", 11.0, 72.0, 740.0, "Alarm control register");
    for k in 0..8 {
        let x = 72.0 + 56.0 * k as f32;
        rows += &format!("re\t{x}\t720\t54\t0\nre\t{x}\t704\t54\t0\n");
        rows += &run("R0", 8.0, x + 20.0, 708.0, &(7 - k).to_string());
    }
    rows += "fill\t72\t704\t54\t16\t0.5\nfill\t128\t704\t54\t16\t0.5\n";
    rows += "fill\t72\t680\t100\t16\t0.8\nfill\t172\t680\t350\t16\t0.8\n";
    rows += &run("B0", 9.0, 76.0, 685.0, "Field");
    rows += &run("B0", 9.0, 176.0, 685.0, "What it does");
    let mut y = 664.0;
    for (name, desc, last) in [
        ("SILENCE", "ring the bell at dusk from the keeper", "1: Lamp on"),
        ("MUTE", "ring the bell at dusk from the yard", "1: Read: Idle"),
    ] {
        rows += &format!("fill\t172\t{}\t350\t36\t0.95\n", y - 30.0);
        rows += &run("R0", 9.0, 76.0, y, name);
        rows += &run("R0", 9.0, 176.0, y, desc);
        rows += &run("R0", 9.0, 176.0, y - 12.0, "0: Turnoff");
        rows += &run("R0", 9.0, 176.0, y - 24.0, last);
        y -= 40.0;
    }
    let md = read(&rows, "md");
    assert_eq!(md.matches("ring the bell at dusk").count(), 2, "{md}");
    assert_eq!(md.matches("Turnoff").count(), 2, "{md}");
    assert_eq!(md.matches("Read: Idle").count(), 1, "{md}");
}

/// Nearest simple shape of a table of wrapped cells under a group heading:
/// each cell of the "where it grows" column reads its lines together.
#[test]
fn test_wrapped_cells_under_a_group_heading_read_their_lines_together() {
    let xs = [72.0, 190.0, 330.0, 450.0];
    let mut rows = String::new();
    for (x, h) in xs
        .iter()
        .zip(["Plant", "Where it grows", "Care needed", "Season"])
    {
        rows += &run("B0", 9.0, *x, 720.0, h);
    }
    rows += "re\t72\t714\t480\t0\n";
    let groups: [(f32, [&[&str]; 4]); 3] = [
        (
            700.0,
            [
                &["Water lily"],
                &["still ponds and", "slow streams"],
                &["thin the leaves", "each summer"],
                &["June to", "August"],
            ],
        ),
        (
            648.0,
            [
                &["Yellow iris"],
                &["wet ground near", "the water edge"],
                &["cut back old", "stems in spring"],
                &["May and", "June"],
            ],
        ),
        (
            616.0,
            [
                &["Marsh mallow"],
                &["salty marsh", "land"],
                &["needs little", "care"],
                &["late", "summer"],
            ],
        ),
    ];
    for (y, cells) in groups {
        for (x, lines) in xs.iter().zip(cells) {
            for (k, l) in lines.iter().enumerate() {
                rows += &run("R0", 9.0, *x, y - 11.0 * k as f32, l);
            }
        }
    }
    rows += &run("B0", 9.0, 190.0, 664.0, "Plants of the river");
    rows += &run("B0", 9.0, 330.0, 664.0, "bank");
    rows += "re\t72\t590\t480\t0\n";
    let md = joined(&read(&rows, "md"));
    for cell in [
        "still ponds and slow streams",
        "wet ground near the water edge",
    ] {
        assert!(md.contains(cell), "{cell}: {md}");
    }
}

/// Nearest simple shape of a timetable of day panels: each day's name is
/// read once and apart from the others, and each event with its time.
#[test]
fn test_a_timetables_day_names_and_events_read_apart() {
    let mut rows = run("B0", 14.0, 220.0, 740.0, "Summer Fair Timetable");
    let events = [
        ("10:00", "Opening"),
        ("11:30", "Dog show"),
        ("14:00", "Cake contest"),
    ];
    for (day, x0) in [("Monday", 72.0), ("Tuesday", 250.0), ("Wednesday", 428.0)] {
        rows += &run("B0", 11.0, x0 + 80.0 - width(day, 11.0) / 2.0, 716.0, day);
        rows += &run("B0", 9.0, x0, 702.0, "Time");
        rows += &run("B0", 9.0, x0 + 50.0, 702.0, "Event");
        for (i, (t, e)) in events.iter().enumerate() {
            rows += &run("R0", 9.0, x0, 688.0 - 12.0 * i as f32, t);
            rows += &run("R0", 9.0, x0 + 50.0, 688.0 - 12.0 * i as f32, e);
        }
    }
    let html = read(&rows, "html");
    for day in ["Monday", "Tuesday", "Wednesday"] {
        assert_eq!(html.matches(day).count(), 1, "{html}");
        assert!(html.contains(&format!("<strong>{day}</strong></td>")), "{day}: {html}");
    }
    assert!(html.contains("<td>11:30</td><td>Dog show</td>"), "{html}");
}

/// Nearest simple shape of a title stack beside a table: the table's rows
/// read whole and every word of each title is read, in order.
#[test]
fn test_a_title_stack_beside_a_table_keeps_its_words_and_rows() {
    let mut rows = String::new();
    for (i, s) in ["Sailing", "for", "Beginners"].iter().enumerate() {
        rows += &run("B0", 12.0, 72.0, 700.0 - 15.0 * i as f32, s);
    }
    let table = [
        ("1", "Knots and ropes"),
        ("2", "Rigging the boat"),
        ("3", "Reading the wind"),
    ];
    for (i, (a, b)) in table.iter().enumerate() {
        let y = 702.0 - 10.0 * i as f32;
        rows += &run("R0", 8.0, 200.0, y, a);
        rows += &run("R0", 8.0, 240.0, y, b);
    }
    let text = read(&rows, "text");
    for (a, b) in table {
        assert!(text.lines().any(|l| l.contains(&format!("{a} {b}"))), "{text}");
    }
    let have = joined(&text);
    let at = |w: &str| have.find(w).unwrap_or_else(|| panic!("{w}: {text}"));
    assert!(at("Sailing") < at("Beginners"), "{text}");
}
