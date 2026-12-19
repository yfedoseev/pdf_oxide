//! Rows of ruled tables read as one line with their values: a parameter row
//! whose rules stop at the label column (drawn stroke by stroke or as one
//! path), a timing row beside an empty column with a lowered symbol, rows
//! ruled a piece at a time between paragraphs. A grid of filled-rectangle
//! rules with values spanning several columns is one table.

mod common;

use common::sized_page;
use common::text_pages::width;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn run(x: f32, y: f32, size: f32, text: &str) -> String {
    format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

fn right(x: f32, y: f32, size: f32, text: &str) -> String {
    run(x - width(text, size), y, size, text)
}

fn doc(content: &str) -> PdfDocument {
    PdfDocument::from_bytes(sized_page(content, (612.0, 792.0), "", "", &[])).expect("open")
}

/// A parameter table: a heading row across the grid, a row holding a label
/// and a unit only, then two value rows. The label column's row rules stop
/// at that column; the value columns are ruled only along the value rows.
fn parameter_table(one_path: bool) -> String {
    let segments = [
        (72, 736, 480, 736),
        (72, 720, 480, 720),
        (72, 704, 250, 704),
        (410, 704, 480, 704),
        (250, 704, 410, 704),
        (72, 688, 480, 688),
        (72, 672, 480, 672),
        (72, 672, 72, 736),
        (480, 672, 480, 736),
        (250, 672, 250, 720),
        (410, 672, 410, 720),
        (330, 672, 330, 704),
    ];
    let mut c = String::from("0.5 w ");
    for (a, b, x, y) in segments {
        c += &format!("{a} {b} m {x} {y} l ");
        if !one_path {
            c += "S ";
        }
    }
    if one_path {
        c += "S";
    }
    c += "\n";
    c += &run(76.0, 724.0, 9.0, "Pump timing");
    c += &right(326.0, 724.0, 9.0, "Typ");
    c += &right(406.0, 724.0, 9.0, "Max");
    c += &run(414.0, 724.0, 9.0, "Unit");
    c += &run(76.0, 708.0, 9.0, "Start delay after power on");
    c += &run(414.0, 708.0, 9.0, "s");
    c += &run(76.0, 692.0, 9.0, "Warm-up time");
    c += &right(326.0, 692.0, 9.0, "15.5");
    c += &right(406.0, 692.0, 9.0, "17.5");
    c += &run(414.0, 692.0, 9.0, "ms");
    c += &run(76.0, 676.0, 9.0, "Shut-down time");
    c += &right(326.0, 676.0, 9.0, "4.0");
    c += &right(406.0, 676.0, 9.0, "6.0");
    c += &run(414.0, 676.0, 9.0, "ms");
    c + &run(
        72.0,
        640.0,
        10.0,
        "The pump keeps running until the tank is full, then stops on its own.",
    )
}

fn row_on_one_line(out: &str) -> bool {
    out.lines().any(|l| {
        ["Warm-up time", "15.5", "17.5", "ms"]
            .iter()
            .all(|w| l.contains(w))
    })
}

#[test]
fn test_a_ruled_parameter_row_is_one_line_of_plain_text_and_markdown() {
    let d = doc(&parameter_table(false));
    let text = d.extract_text(0).expect("text");
    assert!(row_on_one_line(&text), "{text}");
    let opts = ConversionOptions {
        extract_tables: false,
        ..ConversionOptions::default()
    };
    let text = d.extract_text_with_options(0, &opts).expect("text");
    assert!(row_on_one_line(&text), "without tables: {text}");
    let md = d.to_markdown(0, &ConversionOptions::default()).expect("md");
    assert!(row_on_one_line(&md), "{md}");
}

#[test]
fn test_a_ruled_parameter_row_drawn_as_one_path_is_one_line() {
    let d = doc(&parameter_table(true));
    let text = d.extract_text(0).expect("text");
    assert!(row_on_one_line(&text), "{text}");
    let md = d.to_markdown(0, &ConversionOptions::default()).expect("md");
    assert!(row_on_one_line(&md), "{md}");
}

#[test]
fn test_a_ruled_row_beside_an_empty_column_is_one_markdown_line() {
    let mut c = String::from("0.5 w ");
    for y in [700, 684, 668] {
        c += &format!("72 {y} m 540 {y} l S ");
    }
    for x in [72, 140, 470, 540] {
        c += &format!("{x} 668 m {x} 700 l S ");
    }
    c += "\n";
    c += &run(200.0, 730.0, 9.0, "Figure 3. Gate timing");
    c += &run(150.0, 716.0, 9.0, "0   40   80   120   160");
    c += &run(76.0, 688.0, 9.0, "Sym");
    c += &run(144.0, 688.0, 9.0, "What it is");
    c += &run(380.0, 688.0, 9.0, "Load");
    c += &run(474.0, 688.0, 9.0, "Unit");
    c += &run(76.0, 672.0, 9.0, "t");
    c += &run(80.0, 670.0, 6.0, "open");
    c += &run(144.0, 672.0, 9.0, "time from the first bell");
    c += &run(380.0, 672.0, 9.0, "100 pF");
    c += &right(450.0, 672.0, 9.0, "160");
    c += &run(474.0, 672.0, 9.0, "ns");
    let md = doc(&c)
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    let row = ["open", "time from the first bell", "100 pF", "160", "ns"];
    assert!(md.lines().any(|l| row.iter().all(|w| l.contains(w))), "{md}");
}

#[test]
fn test_a_table_ruled_a_row_at_a_time_reads_row_by_row() {
    let xs = [72.0, 200.0, 380.0, 540.0];
    let mut c = run(
        72.0,
        740.0,
        10.0,
        "The keepers kept a record of each lamp they lit along the pier, and the",
    );
    c += &run(
        72.0,
        728.0,
        10.0,
        "table below lists them in the order they were lit each night.",
    );
    c += "0.5 w 72 712 m 540 712 l S 72 697 m 540 697 l S\n";
    for (x, h) in xs.iter().zip(["Lamp", "Place on the pier", "Lit at"]) {
        c += &run(x + 4.0, 701.0, 9.0, h);
    }
    let data = [
        ["First lamp", "at the gate", "six"],
        ["Second lamp", "by the steps", "ten past six"],
        ["Third lamp", "at the far end", "twenty past six"],
    ];
    let mut y = 697.0;
    for row in data {
        for x in xs {
            c += &format!("{x} {} m {x} {y} l S\n", y - 14.0);
        }
        for (x, cell) in xs.iter().zip(row) {
            c += &run(x + 4.0, y - 10.0, 9.0, cell);
        }
        y -= 14.0;
    }
    c += &format!("72 {y} m 540 {y} l S\n");
    c += &run(
        72.0,
        y - 20.0,
        10.0,
        "After the last lamp was lit the keepers walked back to the hut for tea.",
    );
    let text = doc(&c).extract_text(0).expect("text");
    for row in data {
        assert!(text.lines().any(|l| l.contains(&row.join(" "))), "{row:?}: {text}");
    }
    let at = |s: &str| text.find(s).unwrap_or_else(|| panic!("{s}: {text}"));
    assert!(at("First lamp") < at("Second lamp") && at("Second lamp") < at("Third lamp"));
}

#[test]
fn test_a_ruled_grid_with_spanning_values_is_one_table() {
    let xs = [72.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0, 500.0];
    let ys: Vec<f32> = (0..18).map(|i| 720.0 - 16.0 * i as f32).collect();
    let mut c = String::new();
    for y in &ys {
        c += &format!("72 {y} 428 0.5 re f\n");
    }
    for i in 0..17 {
        let y = ys[i] - 12.0;
        c += &run(76.0, y, 9.0, &format!("Setting {}", i + 1));
        let edges: &[f32] = if i % 4 == 3 {
            c += &run(204.0, y, 9.0, "same for all");
            c += &run(354.0, y, 9.0, "see note");
            &[72.0, 200.0, 350.0, 500.0]
        } else {
            for (j, x) in xs[1..7].iter().enumerate() {
                c += &run(x + 4.0, y, 9.0, &(i * 6 + j).to_string());
            }
            &xs
        };
        for x in edges {
            c += &format!("{x} {} 0.5 16 re f\n", ys[i + 1]);
        }
    }
    let tables = doc(&c).extract_tables(0).expect("tables");
    assert!(
        tables
            .iter()
            .any(|t| t.rows.len() >= 15 && t.col_count >= 7),
        "{:?}",
        tables
            .iter()
            .map(|t| (t.rows.len(), t.col_count))
            .collect::<Vec<_>>()
    );
}

#[test]
fn test_a_ruled_grid_inside_a_ruled_frame_prints_each_row_once() {
    let mut c = String::from("0.5 w 60 560 m 560 560 l S 60 740 m 560 740 l S\n");
    c += "60 560 m 60 740 l S 560 560 m 560 740 l S 72 580 m 540 580 l S\n";
    for y in [720, 700, 680, 660, 640, 620, 600] {
        c += &format!("72 {y} m 540 {y} l S\n");
    }
    for x in [72, 200, 330, 460, 540] {
        c += &format!("{x} 600 m {x} 720 l S\n");
    }
    let kinds = ["Alder", "Beech", "Cedar", "Hazel", "Maple"];
    let mut rows = vec![[
        "Kind".to_string(),
        "Spring".into(),
        "Summer".into(),
        "Autumn".into(),
    ]];
    for (i, k) in kinds.iter().enumerate() {
        rows.push([
            k.to_string(),
            (10 + i).to_string(),
            (20 + i).to_string(),
            (30 + i).to_string(),
        ]);
    }
    for (i, r) in rows.iter().enumerate() {
        let y = 710.0 - 20.0 * i as f32;
        for (x, t) in [76.0, 204.0, 334.0, 464.0].iter().zip(r) {
            c += &run(*x, y, 9.0, t);
        }
    }
    c += &run(76.0, 586.0, 9.0, "Total");
    c += &run(204.0, 586.0, 9.0, "60");
    let md = doc(&c)
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    for k in kinds {
        assert_eq!(md.matches(k).count(), 1, "{k}: {md}");
    }
    assert!(md.contains("| Alder | 10 | 20 | 30 |"), "{md}");
    assert_eq!(md.matches("Total").count(), 1, "{md}");
}
