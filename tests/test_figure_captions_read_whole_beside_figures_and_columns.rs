//! A figure's caption reads whole: a caption line drawn as runs that meet
//! end to end under a figure of labels, two captions under figures set side
//! by side, and a caption beside a text column each read line after line,
//! with no figure label, other caption or column line read into them; and a
//! prose line cut by a colour change under a figure opens no column gutter.
//!
//! Every page is built by hand: plain sentences at round places.

mod common;

use common::run_page::{before, folded, read, reads};
use common::text_pages::width;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn run(face: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("{face}\t{size}\t100\t{x}\t{y}\t{text}\n")
}

/// Runs that meet end to end on one baseline, each in its own face.
fn abutting(x: f32, y: f32, size: f32, parts: &[(&str, &str)]) -> String {
    let mut out = String::new();
    let mut pen = x;
    for (face, text) in parts {
        out += &run(face, size, pen, y, text);
        pen += width(text, size);
    }
    out
}

#[test]
fn test_a_caption_line_of_abutting_runs_under_a_figure_of_labels_reads_whole() {
    // A figure of boxed labels and small sums over its caption, whose first
    // line is a regular label, a bold title and the regular rest abutting.
    let mut page = String::new();
    for (i, (label, sum)) in [("Rain", "a + b"), ("Sun", "c + d"), ("Wind", "e + f")]
        .iter()
        .enumerate()
    {
        let x = 100.0 + 150.0 * i as f32;
        page += &format!("re\t{x}\t600\t100\t40\n");
        page += &run("R0", 10.0, x + 10.0, 625.0, label);
        page += &run("R0", 8.0, x + 10.0, 610.0, sum);
    }
    page += &abutting(
        72.0,
        580.0,
        10.0,
        &[
            ("R0", "Figure 3. "),
            ("B0", "Weather boxes. "),
            ("R0", "Each box holds one kind of weather and its sum."),
        ],
    );
    page += &run("R0", 10.0, 72.0, 567.0, "The sums are read from left to right.");
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        assert!(
            reads(&out, "Figure 3 Weather boxes Each box holds one kind of weather and its sum"),
            "{surface}: the caption line reads whole:\n{out}"
        );
    }
}

#[test]
fn test_a_caption_line_under_two_framed_panels_of_formulas_reads_whole() {
    let mut page = String::new();
    page += "re\t72\t560\t220\t120\n";
    page += "re\t320\t560\t220\t120\n";
    for (i, f) in ["x = a + b", "y = 2 x", "z = x - y"].iter().enumerate() {
        page += &run("R0", 10.0, 120.0, 650.0 - 25.0 * i as f32, f);
        page += &run("R0", 10.0, 370.0, 650.0 - 25.0 * i as f32, f);
    }
    page += &abutting(
        72.0,
        540.0,
        10.0,
        &[
            ("R0", "Figure 2. "),
            ("B0", "Two panels. "),
            ("R0", "Each panel shows the same three sums."),
        ],
    );
    let out = read(&page, "text");
    assert!(
        reads(&out, "Figure 2 Two panels Each panel shows the same three sums"),
        "the caption line reads whole:\n{out}"
    );
    assert!(before(&out, "z x y", "Figure 2"), "the panels come before the caption:\n{out}");
}

#[test]
fn test_a_caption_under_a_figure_with_labels_drawn_over_it_reads_whole() {
    let mut page = String::new();
    page += "img\t100\t520\t400\t180\n";
    for (x, y, l) in [
        (120.0, 680.0, "A"),
        (300.0, 600.0, "B"),
        (460.0, 540.0, "C"),
        (250.0, 530.0, "D"),
    ] {
        page += &run("B0", 12.0, x, y, l);
    }
    page += &run(
        "R0",
        10.0,
        100.0,
        500.0,
        "Figure 1. A map of the four farms along the river valley,",
    );
    page += &run("R0", 10.0, 100.0, 487.0, "each marked with a letter near its main barn.");
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        assert!(
            reads(&out, "Figure 1 A map of the four farms along the river valley each marked"),
            "{surface}: the caption reads whole:\n{out}"
        );
    }
}

/// Two figures side by side between full-width lines, each with a caption
/// of three lines in a smaller type; the left caption's second line ends in
/// a broken word.
fn two_captioned_figures() -> String {
    let mut page = run(
        "R0",
        10.0,
        72.0,
        720.0,
        "The two pictures below were taken on the same morning by the lake.",
    );
    page += "img\t72\t560\t220\t140\n";
    page += "img\t320\t560\t220\t140\n";
    let left = [
        "Figure 4. Ducks on the water just",
        "after sunrise, when the mist is still",
        "low over the reeds.",
    ];
    let right = [
        "Figure 5. The old boathouse with",
        "its green doors open and two rowing",
        "boats tied up at the jetty.",
    ];
    for (i, (l, r)) in left.iter().zip(right.iter()).enumerate() {
        let y = 545.0 - 10.0 * i as f32;
        page += &run("R0", 8.0, 72.0, y, l);
        page += &run("R0", 8.0, 320.0, y, r);
    }
    page += &run(
        "R0",
        10.0,
        72.0,
        500.0,
        "Both were printed for the village hall and hung beside the door.",
    );
    page
}

#[test]
fn test_captions_of_two_figures_side_by_side_read_one_after_the_other() {
    let page = two_captioned_figures();
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        let left = "Figure 4 Ducks on the water just after sunrise when the mist is still low over the reeds";
        let right =
            "Figure 5 The old boathouse with its green doors open and two rowing boats tied up";
        assert!(reads(&out, left), "{surface}: the left caption reads whole:\n{out}");
        assert!(reads(&out, right), "{surface}: the right caption reads whole:\n{out}");
        assert!(before(&out, "low over the reeds", "Figure 5"), "{surface}: left first:\n{out}");
    }
    let text = read(&page, "text");
    assert!(
        !text
            .lines()
            .any(|l| l.contains("Ducks") && l.contains("boathouse")),
        "no line holds lines of both captions:\n{text}"
    );
}

#[test]
fn test_a_text_column_beside_a_smaller_caption_keeps_each_broken_word_whole() {
    // A full-width line over a narrow text column and, beside it, a figure's
    // caption in a smaller type; a word broken at a line end in each.
    let mut page = run(
        "R0",
        10.0,
        72.0,
        720.0,
        "The orchard was planted by the first owners of the farm long ago.",
    );
    let column = [
        "The apple trees grow in",
        "long rows down to the brook,",
        "where the soil stays dam-",
        "p even in the dry months.",
    ];
    let caption = [
        "Figure 6. The orchard seen from the hill",
        "in early autumn, the trees heavy with fr-",
        "uit and the grass cut short between rows.",
    ];
    for (i, l) in column.iter().enumerate() {
        page += &run("R0", 10.0, 72.0, 700.0 - 13.0 * i as f32, l);
    }
    page += "img\t260\t560\t280\t120\n";
    for (i, l) in caption.iter().enumerate() {
        page += &run("R0", 8.0, 260.0, 700.0 - 10.0 * i as f32, l);
    }
    page += &run(
        "R0",
        10.0,
        72.0,
        520.0,
        "Each year the harvest is shared with the neighbours on the lane.",
    );
    let flat = folded(&read(&page, "text"));
    assert!(
        flat.contains("damp even") || flat.contains("dam- p even"),
        "the column's word goes on on its own next line:\n{flat}"
    );
    assert!(
        flat.contains("fruit and") || flat.contains("fr- uit and"),
        "the caption's word goes on on its own next line:\n{flat}"
    );
}

/// A Helvetica page drawn by `content`, read as text and as HTML.
fn stream_reads(content: &str) -> (String, String) {
    let doc = PdfDocument::from_bytes(common::one_page(content)).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    (doc.extract_text(0).expect("text"), html)
}

#[test]
fn test_a_column_beside_a_caption_under_prose_with_coloured_citations_keeps_its_words() {
    // Prose across the measure with its citations in blue, then a text
    // column beside a figure's caption.
    let mut c = String::new();
    c += "BT /F1 10 Tf 72 720 Td (The river floods each spring, as the old records show ) Tj ET\n";
    let after = |t: &str| 72.0 + width(t, 10.0);
    c += &format!(
        "BT 0 0 1 rg /F1 10 Tf {:.2} 720 Td ([3]) Tj ET\n",
        after("The river floods each spring, as the old records show ")
    );
    c += "BT /F1 10 Tf 72 707 Td (and the farmers move their sheep to the higher fields ) Tj ET\n";
    c += &format!(
        "BT 0 0 1 rg /F1 10 Tf {:.2} 707 Td ([4, 5]) Tj ET\n",
        after("and the farmers move their sheep to the higher fields ")
    );
    for (i, l) in [
        "The water rises slowly",
        "over a week and falls",
        "again just as slowly.",
    ]
    .iter()
    .enumerate()
    {
        c += &format!("BT /F1 10 Tf 72 {} Td ({l}) Tj ET\n", 680 - 13 * i);
    }
    c += "q 300 0 0 100 300 600 cm 0.5 g 0 0 1 1 re f Q\n";
    for (i, l) in [
        "Figure 7. Flood marks on the",
        "wall of the old mill house.",
    ]
    .iter()
    .enumerate()
    {
        c += &format!("BT /F1 8 Tf 300 {} Td ({l}) Tj ET\n", 680 - 10 * i);
    }
    let (text, html) = stream_reads(&c);
    for (surface, out) in [("text", &text), ("html", &html)] {
        assert!(
            reads(out, "The water rises slowly over a week and falls again just as slowly"),
            "{surface}: the column reads whole:\n{out}"
        );
        assert!(
            reads(out, "Figure 7 Flood marks on the wall of the old mill house"),
            "{surface}: the caption reads whole:\n{out}"
        );
    }
}

#[test]
fn test_a_prose_line_cut_by_colour_under_a_figure_opens_no_gutter() {
    // A figure with a small table at its left and a chart's labels at its
    // right, over prose across the measure; one prose line drawn in two
    // runs of two colours that meet at a word space.
    let mut c = String::new();
    for (i, (a, b)) in [("Oats", "14"), ("Barley", "22"), ("Wheat", "31")]
        .iter()
        .enumerate()
    {
        let y = 700 - 14 * i;
        c += &format!("BT /F1 9 Tf 80 {y} Td ({a}) Tj ET\nBT /F1 9 Tf 150 {y} Td ({b}) Tj ET\n");
    }
    c += "0.5 w 340 640 m 540 640 l S 340 640 m 340 720 l S\n";
    for (i, l) in ["Low", "High"].iter().enumerate() {
        c += &format!("BT /F1 8 Tf 310 {} Td ({l}) Tj ET\n", 640 + 70 * i);
    }
    for (i, l) in ["May", "June", "July"].iter().enumerate() {
        c += &format!("BT /F1 8 Tf {} 628 Td ({l}) Tj ET\n", 360 + 70 * i);
    }
    let prose = [
        "The table gives the yield of each crop and the chart the rain that fell over",
        "the three months of the growing season on the farms beside the long river.",
        "Wet months gave the best barley, while the wheat liked a drier summer.",
    ];
    c += &format!("BT /F1 10 Tf 72 600 Td ({}) Tj ET\n", prose[0]);
    c += "BT /F1 10 Tf 72 587 Td (the three months of the growing season ) Tj ET\n";
    c += &format!(
        "BT 0.6 0 0 rg /F1 10 Tf {:.2} 587 Td (on the farms beside the long river.) Tj ET\n",
        72.0 + width("the three months of the growing season ", 10.0)
    );
    c += &format!("BT /F1 10 Tf 72 574 Td ({}) Tj ET\n", prose[2]);
    let (text, html) = stream_reads(&c);
    for (surface, out) in [("text", &text), ("html", &html)] {
        for l in prose {
            assert!(reads(out, l), "{surface}: the prose line reads whole: {l}\n{out}");
        }
        assert!(reads(out, "Oats 14"), "{surface}: the table's row reads as it stands:\n{out}");
    }
}
