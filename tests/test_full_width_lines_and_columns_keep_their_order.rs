//! Full-measure lines above, between and across columns stay whole, and the
//! columns under them read one after the other, on every surface.

mod layout_support;

use layout_support::{bold, in_order, page, prose_line, run, Run};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// The surfaces that read a page's columns one after the other. The
/// plain-text converter is left out: it sets out the lines of a table's
/// groups as rows, and only keeps columns where the page is confirmed prose.
fn surfaces(pdf: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = ConversionOptions::default();
    vec![
        ("extract_text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

/// Line `n` of the column `col`: running text filling a 222 pt measure.
fn line(col: usize, n: usize) -> String {
    prose_line(col, n, 10.0, 222.0)
}

/// `count` lines of the column at `x`, the first at `top`.
fn column(runs: &mut Vec<Run>, col: usize, x: f32, top: f32, count: usize) {
    for n in 0..count {
        runs.push(run(x, top - 13.0 * (n + n / (5 + col)) as f32, 10.0, &line(col, n)));
    }
}

fn check(pdf: Vec<u8>, needles: &[&str]) {
    let failed: Vec<&str> = surfaces(pdf)
        .iter()
        .filter(|(_, out)| in_order(out, needles).is_err())
        .map(|(what, _)| *what)
        .collect();
    assert!(failed.is_empty(), "these surfaces read the columns out of order: {failed:?}");
}

#[test]
fn test_full_width_lines_over_two_columns_are_not_cut_at_the_gutter() {
    let mut runs = vec![
        bold(110.0, 740.0, 18.0, "Annual Report Of The Working Group"),
        run(
            72.0,
            712.0,
            10.0,
            "Full measure lead line that runs across the whole width of the page body text",
        ),
        run(
            72.0,
            699.0,
            10.0,
            "Second full measure line that also runs across the whole width of the page body",
        ),
    ];
    column(&mut runs, 1, 72.0, 670.0, 20);
    column(&mut runs, 2, 330.0, 670.0, 21);
    check(
        page(&runs),
        &[
            "Annual Report Of The Working Group",
            "Full measure lead line that runs across the whole width of the page body text",
            "Second full measure line that also runs across the whole width of the page body",
            &line(1, 0),
            &line(1, 19),
            &line(2, 0),
            &line(2, 20),
        ],
    );
}

#[test]
fn test_a_plain_two_column_page_reads_down_each_column() {
    let mut runs = Vec::new();
    column(&mut runs, 1, 72.0, 700.0, 25);
    column(&mut runs, 2, 330.0, 700.0, 26);
    check(page(&runs), &[&line(1, 0), &line(1, 24), &line(2, 0), &line(2, 25)]);
}

#[test]
fn test_one_centred_heading_over_a_single_column_is_untouched() {
    let mut runs = vec![bold(200.0, 740.0, 16.0, "Centred Heading Words")];
    for n in 0..20 {
        runs.push(run(
            72.0,
            700.0 - 13.0 * n as f32,
            10.0,
            &format!(
                "S{n:02} {}",
                "one column of ordinary body prose that spans most of the measure"
            ),
        ));
    }
    check(page(&runs), &["Centred Heading Words", "S00 ", "S19 "]);
}

#[test]
fn test_a_banner_headline_over_three_columns_keeps_them_apart() {
    let mut runs = vec![bold(
        72.0,
        740.0,
        24.0,
        "Banner Headline Across All Of The Columns",
    )];
    for (c, x) in [(1usize, 72.0f32), (2, 232.0), (3, 392.0)] {
        for n in 0..22 {
            runs.push(run(
                x,
                700.0 - 12.0 * (n + n / 6) as f32,
                9.0,
                &prose_line(c, n, 9.0, 140.0),
            ));
        }
    }
    check(
        page(&runs),
        &[
            "Banner Headline Across All Of The Columns",
            &prose_line(1, 0, 9.0, 140.0),
            &prose_line(1, 21, 9.0, 140.0),
            &prose_line(2, 0, 9.0, 140.0),
            &prose_line(2, 21, 9.0, 140.0),
            &prose_line(3, 0, 9.0, 140.0),
            &prose_line(3, 21, 9.0, 140.0),
        ],
    );
}

#[test]
fn test_three_dense_columns_read_down_each_column() {
    // Columns whose line pitches differ, so some baselines fall within a
    // fraction of a point of each other.
    let mut runs = Vec::new();
    for (c, (x, pitch)) in [
        (1usize, (54.0f32, 9.6f32)),
        (2, (222.0, 9.9)),
        (3, (390.0, 9.3)),
    ] {
        for n in 0..50 {
            runs.push(run(
                x,
                740.0 - pitch * (n + n / 8) as f32,
                8.0,
                &prose_line(c, n, 8.0, 160.0),
            ));
        }
    }
    check(
        page(&runs),
        &[
            &prose_line(1, 0, 8.0, 160.0),
            &prose_line(1, 49, 8.0, 160.0),
            &prose_line(2, 0, 8.0, 160.0),
            &prose_line(2, 49, 8.0, 160.0),
            &prose_line(3, 0, 8.0, 160.0),
            &prose_line(3, 49, 8.0, 160.0),
        ],
    );
}

#[test]
fn test_an_equation_number_stays_on_the_line_of_its_equation() {
    let runs = vec![
        run(72.0, 700.0, 10.0, "Text before the first display equation ends here."),
        run(200.0, 670.0, 10.0, "x + y = z"),
        run(500.0, 670.0, 10.0, "(1)"),
        run(200.0, 640.0, 10.0, "a = b"),
        run(500.0, 640.0, 10.0, "(2)"),
        run(72.0, 610.0, 10.0, "Text after the equations continues here."),
    ];
    check(
        page(&runs),
        &[
            "x + y = z",
            "(1)",
            "a = b",
            "(2)",
            "Text after the equations",
        ],
    );
}

#[test]
fn test_reference_labels_stay_with_their_entries() {
    let mut runs = Vec::new();
    for n in 0..8 {
        let y = 700.0 - 30.0 * n as f32;
        runs.push(run(72.0, y, 9.0, &format!("[AB{n:02}]")));
        runs.push(run(110.0, y, 9.0, &format!("Author {n} and Other, Title of work number {n},")));
        runs.push(run(110.0, y - 11.0, 9.0, &format!("Journal Name {n}, 20{n:02}.")));
    }
    check(
        page(&runs),
        &[
            "[AB00] Author 0",
            "Journal Name 0",
            "[AB01] Author 1",
            "[AB07] Author 7",
        ],
    );
}
