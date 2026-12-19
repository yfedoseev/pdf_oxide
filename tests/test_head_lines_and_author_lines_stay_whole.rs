//! Lines at the head of a page stay whole: a running head set in two pieces
//! across the page, a running head over a row of figure panels, a centred
//! address line drawn in runs that touch across the gutter, an author line
//! broken by an icon's width, an author list wrapped past a comma drawn on
//! its own, a byline wrapped under a headline; and a drop cap three lines
//! tall is not glued to the word on its baseline.
//!
//! Every page is built by hand: plain words at round places.

mod common;

use common::run_page::{before, folded, read, reads, word_at, words};
use common::text_pages::width;

fn run(face: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("{face}\t{size}\t100\t{x}\t{y}\t{text}\n")
}

fn two_columns(top: f32) -> String {
    let left = [
        "The canal was dug two hundred years",
        "ago to carry coal from the hills to",
        "the river, and the barges were drawn",
        "by horses walking on the towpath.",
    ];
    let right = [
        "Today the canal carries holiday boats",
        "and the old towpath is a quiet walk",
        "for families, anglers and cyclists",
        "on the long summer evenings.",
    ];
    let mut out = String::new();
    for (i, (l, r)) in left.iter().zip(right.iter()).enumerate() {
        let y = top - 13.0 * i as f32;
        out += &run("R0", 10.0, 72.0, y, l);
        out += &run("R0", 10.0, 320.0, y, r);
    }
    out
}

#[test]
fn test_a_running_head_in_two_pieces_across_the_page_stays_one_line() {
    let mut page = run("R0", 8.0, 72.0, 750.0, "Canal History Review, Spring");
    let authors = "Tom Reed, Anna Field";
    page += &run("R0", 8.0, 540.0 - width(authors, 8.0), 750.0, authors);
    page += &two_columns(700.0);
    let text = read(&page, "text");
    let first = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    assert!(
        first.contains("Spring") && first.contains("Anna Field"),
        "the running head is one line at the top:\n{text}"
    );
    for surface in ["md", "html"] {
        let out = read(&page, surface);
        let (Some(venue), Some(names)) =
            (word_at(&out, "Review Spring"), word_at(&out, "Tom Reed"))
        else {
            panic!("{surface}: the head is read:\n{out}");
        };
        assert!(names > venue && names - venue < 6, "{surface}: the head is split:\n{out}");
    }
}

#[test]
fn test_a_running_head_over_three_figure_panels_is_read_first() {
    // The running head in pieces over the last panel, then panels three
    // across, each a small chart of tick values labelled over its top left
    // corner.
    let mut page = run("R0", 8.0, 410.0, 750.0, "Pond Life");
    page += &run("R0", 10.0, 455.0, 750.0, "Volume 3, page 41");
    for (i, label) in ["a", "b", "c"].iter().enumerate() {
        let x = 72.0 + 160.0 * i as f32;
        page += &run("R2", 8.7, x, 706.0, label);
        for (r, tick) in ["0.8", "0.6", "0.4", "0.2"].iter().enumerate() {
            page += &run("R1", 7.0, x + 10.0, 680.0 - 18.0 * r as f32, tick);
        }
        for (k, tick) in ["10", "20", "30"].iter().enumerate() {
            page += &run("R1", 7.0, x + 40.0 + 40.0 * k as f32, 600.0, tick);
        }
        page += &format!("re\t{}\t610\t120\t80\n", x + 30.0);
    }
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        assert!(
            before(&out, "Pond Life Volume 3", "0 8"),
            "{surface}: the running head is read first:\n{out}"
        );
    }
}

#[test]
fn test_a_centred_address_line_touching_across_the_gutter_reads_whole() {
    let mut page = run("B0", 16.0, 200.0, 740.0, "Notes on the Old Canal");
    // The address line is drawn in two runs that touch at the right
    // column's left edge.
    let first = "{tom, anna";
    let x = 320.0 - first.len() as f32 * 6.0;
    page += &run("R2", 10.0, x, 715.0, first);
    page += &run("R2", 10.0, 320.0, 715.0, "}@canal.example");
    page += &two_columns(680.0);
    let text = read(&page, "text");
    assert!(
        folded(&text).contains("{tom, anna}@canal.example"),
        "the address line reads whole:\n{text}"
    );
    let md = read(&page, "md");
    assert!(reads(&md, "tom anna canal example"), "markdown keeps it whole:\n{md}");
}

#[test]
fn test_an_author_line_broken_by_an_icon_stays_one_line() {
    let mut page = run("B0", 16.0, 72.0, 740.0, "Birds of the Marsh");
    // First author line: a name, a raised number, an icon's width of space,
    // then a run opening with a comma.
    page += &run("R0", 11.0, 150.0, 712.0, "Mary Stone");
    page += &run("R0", 7.0, 150.0 + width("Mary Stone", 11.0) + 1.0, 717.0, "1");
    let icon = 150.0 + width("Mary Stone", 11.0) + 1.0 + width("1", 7.0) + 1.0;
    page += &format!("img\t{icon}\t710\t8\t8\n");
    let rest = icon + 10.0;
    page += &run("R0", 11.0, rest, 712.0, ", Tom Reed");
    page += &run("R0", 7.0, rest + width(", Tom Reed", 11.0) + 1.0, 717.0, "2");
    page += &run("R0", 11.0, 150.0, 697.0, "Anna Field");
    page += &run("R0", 7.0, 150.0 + width("Anna Field", 11.0) + 1.0, 702.0, "3");
    page += &two_columns(660.0);
    let text = read(&page, "text");
    assert!(
        before(&text, "Mary", "Tom") && before(&text, "Tom", "Anna"),
        "the line's second part is read before the next line:\n{text}"
    );
}

#[test]
fn test_an_author_list_wrapped_past_a_lone_comma_reads_both_lines_alike() {
    // A 12 pt bold author list over 9 pt body text, wrapped onto a second
    // line, with a comma drawn as a run of its own after the first name.
    let mut page = run("B0", 12.0, 72.0, 720.0, "Mary Stone");
    page += &run("B0", 12.0, 72.0 + width("Mary Stone", 12.0), 720.0, ",");
    page += &run("B0", 12.0, 72.0 + width("Mary Stone, ", 12.0), 720.0, "Tom Reed, Anna Field,");
    page += &run("B0", 12.0, 72.0, 705.0, "Paul Brook and Jane Hill");
    for (i, l) in [
        "This short report looks at the birds seen in the marsh over",
        "three winters, counted on the first Sunday of every month.",
    ]
    .iter()
    .enumerate()
    {
        page += &run("R0", 9.0, 72.0, 680.0 - 11.0 * i as f32, l);
    }
    let md = read(&page, "md");
    let first = md.lines().find(|l| l.contains("Mary")).unwrap_or_default();
    let second = md
        .lines()
        .find(|l| l.contains("Jane Hill"))
        .unwrap_or_default();
    assert!(first.contains("Tom Reed"), "the first line reads whole:\n{md}");
    assert_eq!(
        first.trim_start().starts_with('#'),
        second.trim_start().starts_with('#'),
        "the author lines are read alike:\n{md}"
    );
}

#[test]
fn test_a_byline_wrapped_under_a_headline_is_one_line() {
    // A kicker, a large bold italic headline, a small byline in the same
    // face wrapped onto two lines, then body text.
    let mut page = run("R0", 13.0, 72.0, 740.0, "Weekend walks");
    page += &run("B3", 34.0, 72.0, 700.0, "The Long Way Home");
    page += &run("B3", 9.5, 72.0, 676.0, "Words by Mary Stone and pictures");
    page += &run("B3", 9.5, 72.0, 665.0, "by Tom Reed");
    for (i, l) in [
        "We set out from the station just after nine,",
        "with a map, a flask of tea and no plan at all,",
        "and walked along the river until the bridge.",
    ]
    .iter()
    .enumerate()
    {
        page += &run("R0", 9.2, 72.0, 640.0 - 11.0 * i as f32, l);
    }
    for surface in ["md", "html"] {
        let out = read(&page, surface);
        let line = out
            .lines()
            .find(|l| l.contains("Words by"))
            .unwrap_or_default();
        assert!(line.contains("Tom Reed"), "{surface}: the byline's two lines are one:\n{out}");
    }
}

#[test]
fn test_a_drop_cap_three_lines_tall_is_not_glued_to_its_baselines_word() {
    // The cap's baseline is the third line's; it opens the first line's word.
    let mut page = run("R1", 40.0, 72.0, 674.0, "W");
    let lines = [
        "hen the snow came the farm",
        "was cut off for a week, and the",
        "lambs were kept in the barn",
        "until the lane was clear again.",
    ];
    for (i, l) in lines.iter().enumerate() {
        let x = if i < 3 { 112.0 } else { 72.0 };
        page += &run("R1", 10.0, x, 700.0 - 13.0 * i as f32, l);
    }
    let text = read(&page, "text");
    assert!(
        !words(&text).iter().any(|w| w == "Wlambs"),
        "the cap is glued to the third line:\n{text}"
    );
    assert!(
        reads(&text, "lambs were kept in the barn until the lane"),
        "the third line reads in its place:\n{text}"
    );
    assert!(before(&text, "snow came", "lambs were"), "the lines keep their order:\n{text}");
}
