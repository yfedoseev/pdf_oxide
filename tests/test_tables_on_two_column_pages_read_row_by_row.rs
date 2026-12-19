//! Tables on a page of two prose columns. A table across the gutter, over
//! the columns or beside them, reads each row whole (its label with all its
//! figures), while the prose reads column by column; a table inside one
//! column keeps its rows whole and leaves the column order alone.

mod common;

use common::run_page::{read, reads};
use common::text_pages::width;
use pdf_oxide::PdfDocument;

fn run(face: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("{face}\t{size}\t100\t{}\t{y}\t{text}\n", x.round())
}

/// A run set flush right at `right`.
fn right(face: &str, size: f32, right: f32, y: f32, text: &str) -> String {
    run(face, size, right - width(text, size), y, text)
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

/// The two prose columns from `top` down, the right column's baselines
/// `offset` below the left's.
fn columns(top: f32, offset: f32) -> String {
    let mut rows = String::new();
    for (i, (l, r)) in LEFT.iter().zip(RIGHT).enumerate() {
        let y = top - 12.0 * i as f32;
        rows += &run("R0", 10.0, 72.0, y, l);
        rows += &run("R0", 10.0, 320.0, y - offset, r);
    }
    rows
}

/// Where each line of `text` holding `needle` is, by line number.
fn line_of(text: &str, needle: &str) -> usize {
    text.lines()
        .position(|l| l.contains(needle))
        .unwrap_or_else(|| panic!("{needle}: {text}"))
}

/// The left column is read to its foot before the right column begins.
fn assert_left_column_first(text: &str) {
    let last_left = LEFT.iter().map(|l| line_of(text, l)).max().expect("left");
    let first_right = RIGHT.iter().map(|l| line_of(text, l)).min().expect("right");
    assert!(last_left < first_right, "{text}");
}

fn row_line<'a>(text: &'a str, label: &str) -> &'a str {
    text.lines()
        .find(|l| l.contains(label))
        .unwrap_or_else(|| panic!("{label}: {text}"))
}

#[test]
fn test_a_five_column_table_across_the_gutter_reads_its_rows_whole() {
    let heads = [
        (200.0, "Sail"),
        (260.0, "Row"),
        (350.0, "Motor"),
        (430.0, "Ferry"),
        (510.0, "Total"),
    ];
    let names = [
        "North", "South", "East", "West", "Inner", "Outer", "Upper", "Lower", "Old", "New",
    ];
    let mut rows = run("R0", 9.0, 72.0, 730.0, "Table 1. Boats counted at each harbour");
    rows += &run("B0", 9.0, 72.0, 712.0, "Harbour");
    for (x, h) in heads {
        rows += &right("B0", 9.0, x, 712.0, h);
    }
    for (i, name) in names.iter().enumerate() {
        let y = 698.0 - 12.0 * i as f32;
        rows += &run("R0", 9.0, 72.0, y, name);
        for (j, (x, _)) in heads.iter().enumerate() {
            rows += &right("R0", 9.0, *x, y, &((i * 7 + j * 13) % 90 + 5).to_string());
        }
    }
    rows += &columns(548.0, 0.0);
    let text = read(&rows, "text");
    for name in names {
        let line = row_line(&text, &format!("{name} "));
        assert_eq!(line.split_whitespace().count(), 6, "{line:?}: {text}");
    }
    assert!(reads(&text, "Harbour Sail Row Motor Ferry Total"), "{text}");
    assert_left_column_first(&text);
}

#[test]
fn test_a_full_page_table_with_two_value_groups_keeps_each_row_whole() {
    let xs = [250.0, 300.0, 350.0, 403.0, 453.0, 503.0];
    let labels = [
        "Rose garden by the west gate",
        "Herb beds near the kitchen",
        "Orchard of apples and pears",
        "Pond and water lilies",
        "Long border of summer flowers",
        "Vegetable plots and glasshouse",
    ];
    let values = [
        ["5", "17", ".004", "4", "9", ".066"],
        ["11", "20", ".052", "4", "9", ".066"],
        ["7", "12", ".210", "3", "8", ".140"],
        ["9", "30", ".001", "6", "5", ".700"],
        ["14", "22", ".090", "2", "7", ".030"],
        ["3", "10", ".020", "5", "6", ".800"],
    ];
    let mut rows = run("B0", 11.0, 72.0, 740.0, "Visitors to the gardens by season");
    rows += &run("B0", 9.0, 72.0, 716.0, "Garden");
    for (x, h) in xs
        .iter()
        .zip(["Spring", "Summer", "Share", "Spring", "Summer", "Share"])
    {
        rows += &right("B0", 9.0, *x, 716.0, h);
    }
    for (i, (l, v)) in labels.iter().zip(values).enumerate() {
        let y = 700.0 - 14.0 * i as f32;
        rows += &run("R0", 9.0, 72.0, y, l);
        for (x, s) in xs.iter().zip(v) {
            rows += &right("R0", 9.0, *x, y, s);
        }
    }
    let text = read(&rows, "text");
    let squeezed: Vec<String> = text
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    for (l, v) in labels.iter().zip(values) {
        let row = format!("{l} {}", v.join(" "));
        assert!(squeezed.iter().any(|s| s.contains(&row)), "{row}: {text}");
    }
}

#[test]
fn test_a_grid_of_charts_reads_its_axis_labels_by_row() {
    let mut rows = String::new();
    for cy in [560.0, 380.0] {
        for cx in [72.0, 330.0] {
            rows += &format!("re\t{}\t{cy}\t180\t120\n", cx + 20.0);
            for (i, m) in ["Jan", "Apr", "Jul", "Oct"].iter().enumerate() {
                rows += &run("R0", 7.0, cx + 20.0 + 55.0 * i as f32, cy - 12.0, m);
            }
            for (i, v) in ["0", "50", "100"].iter().enumerate() {
                rows += &right("R0", 7.0, cx + 16.0, cy + 55.0 * i as f32, v);
            }
            let title = if cx < 300.0 {
                "Rain at the coast"
            } else {
                "Rain at the hills"
            };
            rows += &run("B0", 8.0, cx + 60.0, cy + 128.0, title);
        }
    }
    let text = read(&rows, "text");
    let label_rows = text
        .lines()
        .filter(|l| l.matches("Jan Apr Jul Oct").count() == 2)
        .count();
    assert_eq!(label_rows, 2, "{text}");
}

#[test]
fn test_a_narrow_table_in_one_column_keeps_each_row_whole() {
    let mut rows = run("R0", 9.0, 72.0, 720.0, "Table 2. Hours of sun by month");
    rows += &run("B0", 9.0, 72.0, 706.0, "Town");
    for (x, h) in [(200.0, "May"), (240.0, "Jun"), (280.0, "Jul")] {
        rows += &right("B0", 9.0, x, 706.0, h);
    }
    let table = [
        ["Seaport", "70.3", "74.1", "77.7"],
        ["Hillcrest", "62.0", "66.5", "69.2"],
        ["Rivermouth", "58.4", "61.9", "64.0"],
        ["Lakeside", "66.1", "70.0", "72.8"],
    ];
    for (i, r) in table.iter().enumerate() {
        let y = 692.0 - 12.0 * i as f32;
        rows += &run("R0", 9.0, 72.0, y, r[0]);
        for (x, v) in [200.0, 240.0, 280.0].iter().zip(&r[1..]) {
            rows += &right("R0", 9.0, *x, y, v);
        }
    }
    for (i, l) in LEFT[..4].iter().enumerate() {
        rows += &run("R0", 10.0, 72.0, 620.0 - 12.0 * i as f32, l);
    }
    for (i, r) in RIGHT.iter().enumerate() {
        rows += &run("R0", 10.0, 320.0, 720.0 - 12.0 * i as f32, r);
    }
    let text = read(&rows, "text");
    for r in table {
        assert!(row_line(&text, r[0]).contains(&r[1..].join(" ")), "{text}");
    }
}

/// A title, a caption, a header and `n` rows of figures across the gutter,
/// then the two prose columns, the right one `offset` below the left.
fn figures_over_columns(n: usize, offset: f32) -> String {
    let kinds = [
        "ALDER", "ASH", "BEECH", "BIRCH", "CEDAR", "ELM", "HAZEL", "LARCH", "MAPLE", "OAK", "PINE",
        "WILLOW", "YEW", "HOLLY", "ROWAN", "SPRUCE", "LIME", "POPLAR",
    ];
    let xs = [
        (200.0, "Rows"),
        (260.0, "Trees"),
        (330.0, "Cost"),
        (400.0, "Share"),
    ];
    let mut rows = run("B0", 12.0, 72.0, 740.0, "Trees planted along the river");
    rows += &run("R0", 9.0, 72.0, 724.0, "Table 3. Planting by stretch of the bank");
    rows += &run("B0", 9.0, 72.0, 710.0, "Kind");
    for (x, h) in xs {
        rows += &right("B0", 9.0, x, 710.0, h);
    }
    let mut y = 698.0;
    for (i, kind) in kinds.iter().take(n).enumerate() {
        let cost = 1000 + 250 * i;
        let v = [
            (3 + i).to_string(),
            (40 + 5 * i).to_string(),
            format!("{},{:03}", cost / 1000, cost % 1000),
            format!("0.{}", 50 + i),
        ];
        rows += &run("R0", 9.0, 72.0, y, kind);
        for ((x, _), s) in xs.iter().zip(&v) {
            rows += &right("R0", 9.0, *x, y, s);
        }
        y -= 11.0;
    }
    rows + &columns(y - 20.0, offset)
}

#[test]
fn test_a_table_of_figures_across_the_gutter_leaves_the_columns_below_it_whole() {
    for (n, offset) in [(12, 5.0), (12, 0.0), (18, 0.0)] {
        let rows = figures_over_columns(n, offset);
        let text = read(&rows, "text");
        let row = row_line(&text, "ALDER");
        for cell in ["3", "40", "1,000", "0.50"] {
            assert!(row.contains(cell), "{n} rows, offset {offset}: {row:?}");
        }
        assert_left_column_first(&text);
        let md = read(&rows, "md");
        let last_left = LEFT.iter().map(|l| md.find(l).expect("left line")).max();
        let first_right = RIGHT.iter().map(|l| md.find(l).expect("right line")).min();
        assert!(last_left < first_right, "{md}");
    }
    let doc = PdfDocument::from_bytes(common::run_page::pdf(&figures_over_columns(12, 5.0)))
        .expect("open");
    let words: Vec<String> = doc
        .extract_words(0)
        .expect("words")
        .into_iter()
        .map(|w| w.text)
        .collect();
    let at = |w: &str| {
        words
            .iter()
            .position(|x| x == w)
            .unwrap_or_else(|| panic!("{w}"))
    };
    assert!(at("children") < at("travellers"), "{words:?}");
}

#[test]
fn test_a_table_across_the_full_measure_over_two_columns_reads_its_rows_whole() {
    let names = [
        "Island of gulls",
        "North shore",
        "Lighthouse point",
        "Old fort",
        "Seal rocks",
        "Long beach",
        "Fishing village",
        "Castle steps",
        "Pine island",
        "Mill quay",
    ];
    let mut rows = columns(720.0, 0.0);
    rows += &run("R0", 9.0, 72.0, 624.0, "Table 5. Ferries from the harbour");
    rows += &run("B0", 9.0, 72.0, 610.0, "Route");
    let xs = [
        (220.0, "Boats"),
        (330.0, "Crossings"),
        (440.0, "Minutes"),
        (540.0, "Fare"),
    ];
    for (x, h) in xs {
        rows += &right("B0", 9.0, x, 610.0, h);
    }
    let mut y = 598.0;
    let mut whole = Vec::new();
    for (i, name) in names.iter().enumerate() {
        let v = [
            (1 + i % 4).to_string(),
            (4 + 2 * i).to_string(),
            (20 + 5 * i).to_string(),
            format!("{}.50", 4 + i),
        ];
        rows += &run("R0", 9.0, 72.0, y, name);
        for ((x, _), s) in xs.iter().zip(&v) {
            rows += &right("R0", 9.0, *x, y, s);
        }
        whole.push(format!("{name} {}", v.join(" ")));
        y -= 12.0;
    }
    let text = read(&rows, "text");
    for w in whole {
        assert!(text.lines().any(|l| l.contains(&w)), "{w}: {text}");
    }
}

#[test]
fn test_long_row_labels_across_the_gutter_read_with_their_figures() {
    let kinds = [
        "alder", "beech", "cedar", "oak", "ash", "birch", "elm", "hazel", "maple", "willow",
    ];
    let places = [
        "near the river bank in the first spring",
        "on the dry slope above the old orchard",
        "beside the lake path in the late autumn",
        "in the open field north of the farm house",
    ];
    let mut rows = run("R0", 9.0, 72.0, 730.0, "Table 4. Growth of young trees");
    for (x, h) in [(420.0, "Height"), (480.0, "Count"), (540.0, "Rate")] {
        rows += &right("B0", 9.0, x, 716.0, h);
    }
    let mut y = 702.0;
    for (i, kind) in kinds.iter().enumerate() {
        rows +=
            &run("R0", 9.0, 72.0, y, &format!("Plot of {kind} trees planted {}", places[i % 4]));
        let v = [
            (40 + i).to_string(),
            (100 + 10 * i).to_string(),
            format!("0.{}", 5 + i % 5),
        ];
        for (x, s) in [420.0, 480.0, 540.0].iter().zip(&v) {
            rows += &right("R0", 9.0, *x, y, s);
        }
        y -= 12.0;
    }
    rows += &columns(y - 20.0, 0.0);
    let text = read(&rows, "text");
    let row = row_line(&text, "Plot of alder");
    for cell in ["40", "100", "0.5"] {
        assert!(row.contains(cell), "{row:?}: {text}");
    }
    assert_left_column_first(&text);
}

#[test]
fn test_a_table_of_year_groups_beside_a_text_column_reads_by_row() {
    let years = [(150.0, "2019"), (235.0, "2020"), (320.0, "2021")];
    let mut rows = run("R0", 9.0, 72.0, 730.0, "Table 9. Boats in the harbour");
    for (x, yr) in years {
        rows += &run("B0", 9.0, x - 25.0, 716.0, yr);
        rows += &right("B0", 8.0, x - 18.0, 704.0, "Sail");
        rows += &right("B0", 8.0, x + 12.0, 704.0, "Row");
    }
    let labels = ["North", "South", "East", "West", "Inner", "Outer"];
    let mut whole = Vec::new();
    for (i, l) in labels.iter().enumerate() {
        let y = 692.0 - 12.0 * i as f32;
        rows += &run("R0", 9.0, 72.0, y, l);
        let mut figures = Vec::new();
        for (j, (x, _)) in years.iter().enumerate() {
            let (a, b) = ((10 + i + j).to_string(), (20 + 2 * i + j).to_string());
            rows += &right("R0", 9.0, x - 18.0, y, &a);
            rows += &right("R0", 9.0, x + 12.0, y, &b);
            figures.push(a);
            figures.push(b);
        }
        whole.push(format!("{l} {}", figures.join(" ")));
    }
    let text_column = [
        "The harbour has grown each year as",
        "more families keep a small boat for",
        "summer trips along the coast. Sail",
        "boats still outnumber rowing boats,",
        "though the gap is closing as rowing",
        "clubs win new members in the town.",
    ];
    for (i, l) in text_column.iter().enumerate() {
        rows += &run("R0", 10.0, 360.0, 716.0 - 12.0 * i as f32, l);
    }
    let text = read(&rows, "text");
    for w in whole {
        assert!(text.lines().any(|l| l.contains(&w)), "{w}: {text}");
    }
}

#[test]
fn test_a_two_column_page_with_a_table_in_its_right_column_reads_the_left_column_first() {
    let mut rows = String::new();
    let left = [
        &LEFT[..],
        &[
            "When autumn comes the leaves turn gold",
            "and the stream fills with fallen twigs,",
            "so the bridge must be swept each week",
            "before the first of the winter rains.",
        ],
    ]
    .concat();
    for (i, l) in left.iter().enumerate() {
        rows += &run("R0", 10.0, 72.0, 720.0 - 12.0 * i as f32, l);
    }
    for (i, r) in RIGHT.iter().enumerate() {
        rows += &run("R0", 10.0, 320.0, 720.0 - 12.0 * i as f32, r);
    }
    rows += &run("R0", 9.0, 320.0, 616.0, "Table 6. Rain by week");
    rows += &run("B0", 9.0, 320.0, 602.0, "Week");
    rows += &right("B0", 9.0, 420.0, 602.0, "Rain");
    rows += &right("B0", 9.0, 480.0, 602.0, "Days");
    for i in 0..5 {
        let y = 590.0 - 12.0 * i as f32;
        rows += &run("R0", 9.0, 320.0, y, &format!("Week {}", i + 1));
        rows += &right("R0", 9.0, 420.0, y, &(10 + 3 * i).to_string());
        rows += &right("R0", 9.0, 480.0, y, &(2 + i).to_string());
    }
    let text = read(&rows, "text");
    assert_left_column_first(&text);
    assert!(text.contains("before the first of the winter rains."), "{text}");
    assert!(row_line(&text, "Week 3").contains("16 4"), "{text}");
}

#[test]
fn test_an_unruled_table_in_one_column_reads_row_by_row() {
    let mut rows = run("R0", 9.0, 72.0, 720.0, "Table 7. Weight of apples by orchard");
    rows += &run("B0", 9.0, 72.0, 706.0, "Orchard");
    rows += &right("B0", 9.0, 220.0, 706.0, "Mean");
    rows += &right("B0", 9.0, 270.0, 706.0, "Error");
    let table = [
        ("Hill farm", "", "41.2", "1.4"),
        ("", "Early", "36.9", "2.1"),
        ("", "Late", "44.0", "1.8"),
        ("River farm", "", "39.5", "1.1"),
        ("", "Sweet", "35.2", "0.9"),
        ("", "Sour", "42.3", "1.6"),
    ];
    for (i, (a, b, m, e)) in table.iter().enumerate() {
        let y = 694.0 - 12.0 * i as f32;
        if !a.is_empty() {
            rows += &run("R0", 9.0, 72.0, y, a);
        }
        if !b.is_empty() {
            rows += &run("R0", 9.0, 130.0, y, b);
        }
        rows += &right("R0", 9.0, 220.0, y, m);
        rows += &run("R0", 9.0, 226.0, y, "+/-");
        rows += &right("R0", 9.0, 270.0, y, e);
    }
    for (i, l) in LEFT[..4].iter().enumerate() {
        rows += &run("R0", 10.0, 72.0, 600.0 - 12.0 * i as f32, l);
    }
    for (i, r) in RIGHT.iter().enumerate() {
        rows += &run("R0", 10.0, 320.0, 720.0 - 12.0 * i as f32, r);
    }
    let text = read(&rows, "text");
    assert!(row_line(&text, "Early").contains("36.9 +/- 2.1"), "{text}");
    assert!(row_line(&text, "Hill farm").contains("41.2 +/- 1.4"), "{text}");
    assert!(row_line(&text, "Sour").contains("42.3 +/- 1.6"), "{text}");
}

#[test]
fn test_prose_columns_under_a_table_in_one_column_read_down_each_column() {
    let left = [
        &LEFT[..],
        &[
            "When autumn comes the leaves turn gold",
            "and the stream fills with fallen twigs.",
        ],
    ]
    .concat();
    let mut rows = String::new();
    for (i, l) in left.iter().enumerate() {
        rows += &run("R0", 10.0, 72.0, 720.0 - 12.0 * i as f32, l);
    }
    rows += &run("R0", 9.0, 320.0, 720.0, "Table 8. Fish seen in the stream");
    for (i, fish) in ["Trout", "Perch", "Pike", "Carp", "Eel"].iter().enumerate() {
        let y = 706.0 - 12.0 * i as f32;
        rows += &run("R0", 9.0, 320.0, y, fish);
        rows += &right("R0", 9.0, 430.0, y, &(12 + i).to_string());
        rows += &right("R0", 9.0, 500.0, y, &(3 + i).to_string());
    }
    for (i, r) in RIGHT[..4].iter().enumerate() {
        rows += &run("R0", 10.0, 320.0, 636.0 - 12.0 * i as f32, r);
    }
    let text = read(&rows, "text");
    let foot = line_of(&text, "and the stream fills with fallen twigs.");
    let right_prose = line_of(&text, RIGHT[0]);
    assert!(line_of(&text, LEFT[4]) < right_prose && foot < right_prose, "{text}");
}

#[test]
fn test_a_label_and_value_table_inside_a_column_reads_each_row_whole() {
    let mut rows = String::new();
    for (i, l) in LEFT[..3].iter().enumerate() {
        rows += &run("R0", 10.0, 72.0, 720.0 - 12.0 * i as f32, l);
    }
    rows += &run("R0", 9.0, 72.0, 676.0, "Table 3. Average wait in minutes");
    for (i, (l, a, b)) in [
        ("Quay", "29.6", ""),
        ("Door", "56.6", "1.1"),
        ("Gate", "31.2", "0.8"),
    ]
    .iter()
    .enumerate()
    {
        let y = 662.0 - 12.0 * i as f32;
        rows += &run("R0", 9.0, 72.0, y, l);
        rows += &right("R0", 9.0, 180.0, y, a);
        if !b.is_empty() {
            rows += &right("R0", 9.0, 240.0, y, b);
        }
    }
    for (i, l) in LEFT[3..].iter().enumerate() {
        rows += &run("R0", 10.0, 72.0, 618.0 - 12.0 * i as f32, l);
    }
    for (i, r) in RIGHT.iter().enumerate() {
        rows += &run("R0", 10.0, 320.0, 720.0 - 12.0 * i as f32, r);
    }
    let text = read(&rows, "text");
    assert!(text.lines().any(|l| l.trim() == "Quay 29.6"), "{text}");
    assert!(text.lines().any(|l| l.trim() == "Door 56.6 1.1"), "{text}");
    assert_left_column_first(&text);
}
