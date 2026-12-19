//! Line structure survives conversion: a slide's bullets are read with
//! their items, upright or on a turned page; a numbered sub-item inside a
//! list item is no heading; a code line keeps its comment set in another
//! face; a wrap hyphen is closed by the next line's first word; an indented
//! first line is read before the second; and a bold heading that goes on
//! past a hyphen is not cut there as a run-in label.
//!
//! Every page is built by hand: plain words at round places.

mod common;

use common::run_page::{before, folded, read, reads};
use common::text_pages::width;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn run(face: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("{face}\t{size}\t100\t{x}\t{y}\t{text}\n")
}

/// The slide's runs as displayed: (x, baseline, size, text, is a marker).
const SLIDE: [(f32, f32, f32, &str, bool); 9] = [
    (60.0, 540.0, 32.0, "Planting a Hedge", false),
    (60.0, 470.0, 24.0, "\u{95}", true),
    (90.0, 470.0, 24.0, "Choose young plants", false),
    (100.0, 430.0, 20.0, "\u{96}", true),
    (130.0, 430.0, 20.0, "Hawthorn and hazel", false),
    (60.0, 390.0, 24.0, "\u{95}", true),
    (90.0, 390.0, 24.0, "Dig a deep trench", false),
    (60.0, 350.0, 24.0, "\u{95}", true),
    (90.0, 350.0, 24.0, "Water every week", false),
];

/// A landscape slide, upright, or drawn turned on a portrait page that is
/// displayed a quarter turn clockwise; the markers in a font of their own.
fn slide_pdf(turned: bool) -> Vec<u8> {
    let mut c = String::new();
    for (x, y, size, text, marker) in SLIDE {
        let font = if marker { "F2" } else { "F1" };
        let text = text.replace('\u{95}', "\\225").replace('\u{96}', "\\226");
        if turned {
            c += &format!("BT /{font} {size} Tf 0 1 -1 0 {} {x} Tm ({text}) Tj ET\n", 612.0 - y);
        } else {
            c += &format!("BT /{font} {size} Tf {x} {y} Td ({text}) Tj ET\n");
        }
    }
    let (media, rotate) = if turned {
        ("0 0 612 792", " /Rotate 90")
    } else {
        ("0 0 792 612", "")
    };
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 7];
    common::obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [{media}]{rotate} \
             /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
        ),
    );
    common::stream(&mut buf, &mut off, 4, c.as_bytes());
    common::obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    common::write_xref(&mut buf, &off);
    buf
}

fn assert_bullets_kept(turned: bool) {
    let doc = PdfDocument::from_bytes(slide_pdf(turned)).expect("open");
    let opts = ConversionOptions::default();
    let html = doc.to_html(0, &opts).expect("html");
    let md = doc.to_markdown(0, &opts).expect("md");
    let text = doc.extract_text(0).expect("text");
    for line in html.lines().filter(|l| l.starts_with("<h")) {
        assert!(
            !line.contains('\u{2022}') && !line.contains('\u{2013}'),
            "a heading holds a marker:\n{html}"
        );
    }
    for (_, _, _, item, marker) in SLIDE.iter().skip(1) {
        if *marker {
            continue;
        }
        let find = |out: &str| out.lines().find(|l| l.contains(item)).map(str::to_string);
        let marked = |l: &str| {
            let at = l.find(item).unwrap();
            l[..at].contains('\u{2022}') || l[..at].contains('\u{2013}')
        };
        let h = find(&html).unwrap_or_else(|| panic!("{item} lost in html:\n{html}"));
        assert!(
            h.trim_start().starts_with("<li>") || marked(&h),
            "html: {item} apart from its marker:\n{html}"
        );
        let m = find(&md).unwrap_or_else(|| panic!("{item} lost in md:\n{md}"));
        assert!(
            m.trim_start().starts_with("- ") || marked(&m),
            "md: {item} apart from its marker:\n{md}"
        );
        let t = find(&text).unwrap_or_else(|| panic!("{item} lost in text:\n{text}"));
        assert!(marked(&t), "text: {item} apart from its marker:\n{text}");
    }
}

#[test]
fn test_an_upright_slides_bullets_are_read_with_their_items() {
    assert_bullets_kept(false);
}

#[test]
fn test_a_turned_slides_bullets_are_read_with_their_items() {
    assert_bullets_kept(true);
}

#[test]
fn test_a_numbered_sub_item_inside_a_list_item_is_no_heading() {
    let mut page = run("B0", 14.0, 72.0, 740.0, "Looking after the allotment");
    // Each item's number hangs at the margin, its text at an indent; the
    // second item's text ends in a colon and its sub-item, numbered, opens
    // the next line at the item's indent, in the body type.
    for (i, l) in [
        "An allotment needs care all through the year, but the work is light",
        "if it is done a little at a time. These are the steps we follow on",
        "our own plot beside the railway line, from the first spring days.",
    ]
    .iter()
    .enumerate()
    {
        page += &run("R0", 10.0, 72.0, 715.0 - 12.0 * i as f32, l);
    }
    let rows: [(Option<&str>, f32, &str); 7] = [
        (Some("1."), 0.0, "Prepare the beds in early spring by digging in"),
        (None, 0.0, "plenty of compost and leaving them to settle."),
        (Some("2."), 0.0, "Sow the seeds in rows and water them well, and"),
        (None, 0.0, "then follow the steps for each kind of plant:"),
        (None, 2.0, "2.1 Thin the lettuce once it has two leaves and keep"),
        (None, 0.0, "the slugs away with a ring of grit round each one."),
        (Some("3."), 0.0, "Pick the crops as soon as they are ripe."),
    ];
    let mut y = 670.0;
    for (n, extra, l) in rows {
        y -= extra;
        if let Some(n) = n {
            page += &run("R0", 10.0, 72.0, y, n);
        }
        page += &run("R0", 10.0, 86.0, y, l);
        y -= 12.0;
    }
    for surface in ["md", "html"] {
        let out = read(&page, surface);
        let line = out
            .lines()
            .find(|o| o.contains("Thin the lettuce"))
            .unwrap_or_else(|| panic!("{surface}: the sub-item is read:\n{out}"));
        assert!(
            !line.trim_start().starts_with('#') && !line.contains("<h"),
            "{surface}: the sub-item is no heading:\n{out}"
        );
    }
}

#[test]
fn test_a_code_line_keeps_its_comment_set_in_another_face() {
    let code = [
        ("let total = rows * seeds;", "// seeds in the bed"),
        ("water(total);", "// once a day"),
        ("wait(days);", "// until they sprout"),
    ];
    let mut page = run("R0", 10.0, 72.0, 720.0, "The little program below plans the sowing:");
    for (i, (stmt, note)) in code.iter().enumerate() {
        let y = 700.0 - 12.0 * i as f32;
        page += &run("R2", 9.0, 90.0, y, stmt);
        page += &run("R5", 9.0, 90.0 + 5.4 * (stmt.len() + 2) as f32, y, note);
    }
    for surface in ["text", "md"] {
        let out = read(&page, surface);
        for (stmt, note) in code {
            let line = out
                .lines()
                .find(|l| l.contains(stmt))
                .unwrap_or_else(|| panic!("{surface}: {stmt}:\n{out}"));
            assert!(line.contains(note), "{surface}: the line reads with its comment:\n{out}");
        }
    }
}

#[test]
fn test_a_wrap_hyphen_is_closed_by_the_next_lines_first_word_not_by_a_margin_term() {
    let mut page =
        run("R0", 10.0, 72.0, 700.0, "The swallows return each year to the same nest un-");
    page += &run("R0", 10.0, 72.0, 687.0, "der the eaves of the old stone barn by the pond.");
    // A term in the margin beside the broken line, in a code face.
    page += &run("R2", 8.0, 380.0, 700.0, "nest_id");
    let md = read(&page, "md");
    let flat = folded(&md);
    assert!(
        flat.contains("under the eaves") || flat.contains("un- der the eaves"),
        "the next line's first word closes the hyphen:\n{md}"
    );
    assert!(!flat.contains("unnest") && !flat.contains("un-nest"), "{md}");
}

#[test]
fn test_an_indented_first_line_is_read_before_the_second() {
    let mut page = run("R0", 10.0, 90.0, 700.0, "The first frost came early that year and");
    page += &run("R0", 10.0, 72.0, 687.0, "the gardeners rushed to cover the beans.");
    page += &run("R0", 10.0, 72.0, 674.0, "By morning the lawn was white and stiff.");
    for surface in ["text", "md"] {
        let out = read(&page, surface);
        assert!(
            before(&out, "came early that year", "the gardeners rushed"),
            "{surface}:\n{out}"
        );
        assert!(before(&out, "cover the beans", "By morning"), "{surface}:\n{out}");
    }
}

#[test]
fn test_a_bold_heading_going_on_past_a_hyphen_is_not_cut_there() {
    // A large title, then bold front lines, one ending in a number broken at
    // a hyphen whose run goes on right after the hyphen.
    let mut page = run("B0", 24.0, 90.0, 720.0, "Guidance on Garden Ponds");
    let size = 14.0;
    let mut pen = 90.0;
    for part in ["Leaflet 1043", "-", "2, Keeping fish safe in", " winter"] {
        page += &run("B0", size, pen, 690.0, part);
        pen += width(part, size);
    }
    page += &run("B0", size, 90.0, 672.0, "and in the hot summer months");
    for (i, l) in [
        "This leaflet tells pond keepers how to look after their fish when the",
        "water freezes over or grows too warm in a long spell of dry weather.",
    ]
    .iter()
    .enumerate()
    {
        page += &run("R0", 11.0, 72.0, 640.0 - 14.0 * i as f32, l);
    }
    let html = read(&page, "html");
    let from = html.find("Leaflet").expect("the bold line");
    let to = from + html[from..].find("Keeping").expect("the rest of the line");
    assert!(
        !html[from..to].contains("</p>") && !html[from..to].contains("</h"),
        "the line is cut after the hyphenated number:\n{html}"
    );
    assert!(reads(&html, "Leaflet 1043 2 Keeping fish safe"), "{html}");
}
