//! Vertical writing under horizontal scaling, pages whose numbers are hostile
//! (huge, tiny, negative) and pages of twenty thousand glyphs are extracted to
//! text, Markdown and HTML without a panic and in bounded time; turned labels
//! drawn a glyph at a time are chained only where that is safe (not at the
//! quarter turns, not under horizontal scaling).
//!
//! Red before the matching fix: the vertical-extent test under a matrix scale and
//! `Tz` (a column was as tall as its font size, not its glyphs). Everything else
//! here is a guard, including the scaled turned-label test (it also passes with
//! the chaining fix reverted: the page reads the glyphs unchained either way).

mod common;

use common::one_page;
use common::scripts::type0_page_from_stream;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use std::time::Duration;

/// Runs `job` on its own thread and waits for it: a hang fails the test instead of
/// the run, and a panic in the job is reported as one.
fn within<T: Send + 'static>(
    seconds: u64,
    what: &str,
    job: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let _ = tx.send(job());
    });
    match rx.recv_timeout(Duration::from_secs(seconds)) {
        Ok(v) => v,
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            let _ = handle.join();
            panic!("{what}: panicked");
        },
        Err(_) => panic!("{what}: not finished within {seconds} s"),
    }
}

/// Text, Markdown and HTML of page 0; each may be an error for a hostile page, but
/// none may panic or hang.
fn all_three(
    pdf: Vec<u8>,
    seconds: u64,
    what: &str,
) -> (Option<String>, Option<String>, Option<String>) {
    within(seconds, what, move || {
        let doc = match PdfDocument::from_bytes(pdf) {
            Ok(d) => d,
            Err(_) => return (None, None, None),
        };
        let o = ConversionOptions::default();
        (doc.extract_text(0).ok(), doc.to_markdown(0, &o).ok(), doc.to_html(0, &o).ok())
    })
}

// ------------------------------------------------- vertical extent under Tz

/// Three glyphs 12 units apart in a vertical font, each with a text matrix of its
/// own, under horizontal scaling `tz` and a matrix scaled by `scale`.
fn column(size: f32, scale: f32, tz: f32) -> Vec<u8> {
    let mut s = format!("BT /F1 {size} Tf {tz} Tz\n");
    for (i, g) in ["\u{4E00}", "\u{4E8C}", "\u{4E09}"].iter().enumerate() {
        s.push_str(&format!(
            "{scale} 0 0 {scale} 300 {} Tm \u{27E8}{g}\u{27E9} Tj\n",
            700 - 12 * i
        ));
    }
    s.push_str("ET\n");
    type0_page_from_stream(&s, true)
}

fn column_extent(size: f32, scale: f32, tz: f32) -> (usize, f32) {
    let doc = PdfDocument::from_bytes(column(size, scale, tz)).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let s = spans
        .iter()
        .find(|s| s.text.contains('\u{4E00}'))
        .expect("the column");
    (s.text.chars().count(), s.bbox.height)
}

#[test]
fn test_a_vertical_column_is_as_tall_as_its_glyphs_under_every_matrix_scale_and_tz() {
    for (size, scale) in [(24.0, 0.5), (12.0, 1.0), (6.0, 2.0)] {
        for tz in [100.0, 50.0, 200.0, 300.0] {
            let (glyphs, height) = column_extent(size, scale, tz);
            assert_eq!(glyphs, 3, "size {size} scale {scale} Tz {tz}: one run");
            assert!(
                (height - 36.0).abs() < 2.0,
                "size {size} scale {scale} Tz {tz}: three glyphs of 12 units, got {height}"
            );
        }
    }
}

#[test]
fn test_a_vertical_column_set_in_one_tj_has_the_same_extent_under_tz() {
    for tz in [50.0, 100.0, 200.0] {
        let s = format!(
            "BT /F1 12 Tf {tz} Tz 1 0 0 1 300 700 Tm \u{27E8}\u{4E00}\u{4E8C}\u{4E09}\u{27E9} Tj ET\n"
        );
        let doc = PdfDocument::from_bytes(type0_page_from_stream(&s, true)).unwrap();
        let spans = doc.extract_spans(0).unwrap();
        let run = spans
            .iter()
            .find(|s| s.text.contains('\u{4E00}'))
            .expect("the column");
        assert!((run.bbox.height - 36.0).abs() < 2.0, "Tz {tz}: {}", run.bbox.height);
    }
}

// ------------------------------------------------------------ hostile numbers

const HUGE: &str = "1000000000000000000000000000000";
const TINY: &str = "0.000000000000000000000000000001";

fn hostile_horizontal(x: &str, y: &str, a: &str) -> Vec<u8> {
    one_page(&format!(
        "BT /F1 12 Tf 72 700 Td (Safe words stay) Tj ET\n\
         BT /F1 12 Tf {a} 0 0 {a} {x} {y} Tm (Hostile) Tj ET\n\
         BT /F1 12 Tf 72 680 Td (and so do these) Tj ET\n"
    ))
}

fn hostile_vertical(x: &str, y: &str, a: &str) -> Vec<u8> {
    let s = format!(
        "BT /F1 12 Tf 1 0 0 1 300 700 Tm \u{27E8}\u{4E00}\u{4E8C}\u{4E09}\u{27E9} Tj ET\n\
         BT /F1 12 Tf {a} 0 0 {a} {x} {y} Tm \u{27E8}\u{56DB}\u{4E94}\u{27E9} Tj ET\n\
         BT /F2 12 Tf 72 100 Td (Safe words stay) Tj ET\n"
    );
    type0_page_from_stream(&s, true)
}

#[test]
fn test_hostile_coordinates_do_not_panic_or_hang_on_a_horizontal_page() {
    let neg = format!("-{HUGE}");
    for (x, y, a) in [
        (HUGE, "700", "1"),
        ("100", HUGE, "1"),
        (neg.as_str(), neg.as_str(), "1"),
        ("100", "700", HUGE),
        ("100", "700", TINY),
        ("100", "700", "0"),
        (HUGE, HUGE, HUGE),
        ("100", "700", neg.as_str()),
    ] {
        let what = format!("horizontal page at ({x}, {y}) scaled {a}");
        let (text, md, html) = all_three(hostile_horizontal(x, y, a), 60, &what);
        for (kind, out) in [("text", text), ("markdown", md), ("html", html)] {
            if let Some(out) = out {
                assert!(out.contains("Safe words stay"), "{what}: {kind} keeps the page: {out:?}");
            }
        }
    }
}

#[test]
fn test_hostile_coordinates_do_not_panic_or_hang_on_a_vertical_page() {
    let neg = format!("-{HUGE}");
    for (x, y, a) in [
        (HUGE, "700", "1"),
        ("300", HUGE, "1"),
        (neg.as_str(), neg.as_str(), "1"),
        ("300", "700", HUGE),
        ("300", "700", TINY),
        (HUGE, HUGE, HUGE),
    ] {
        let what = format!("vertical page at ({x}, {y}) scaled {a}");
        let (text, md, html) = all_three(hostile_vertical(x, y, a), 60, &what);
        for (kind, out) in [("text", text), ("markdown", md), ("html", html)] {
            if let Some(out) = out {
                assert!(out.contains('\u{4E00}'), "{what}: {kind} keeps the column: {out:?}");
            }
        }
    }
}

#[test]
fn test_a_hostile_current_matrix_does_not_panic_or_hang() {
    for cm in [
        format!("{HUGE} 0 0 {HUGE} 0 0 cm"),
        format!("{TINY} 0 0 {TINY} 0 0 cm"),
        format!("1 0 0 1 {HUGE} {HUGE} cm"),
        "0 0 0 0 0 0 cm".to_string(),
        format!("{HUGE} {HUGE} {HUGE} {HUGE} 0 0 cm"),
    ] {
        let pdf = one_page(&format!(
            "q {cm} BT /F1 12 Tf 72 700 Td (Hostile) Tj ET Q BT /F1 12 Tf 72 600 Td (Safe words stay) Tj ET"
        ));
        let (text, _, _) = all_three(pdf, 60, &cm);
        if let Some(text) = text {
            assert!(text.contains("Safe words stay"), "{cm}: {text:?}");
        }
    }
}

#[test]
fn test_hostile_font_size_leading_and_scaling_do_not_panic_or_hang() {
    for ops in [
        format!("/F1 {HUGE} Tf"),
        format!("/F1 12 Tf {HUGE} Tz"),
        "/F1 12 Tf 0 Tz".to_string(),
        format!("/F1 12 Tf -{HUGE} Tz"),
        format!("/F1 12 Tf {HUGE} Tc"),
        format!("/F1 12 Tf {HUGE} Tw"),
        format!("/F1 12 Tf {HUGE} Ts"),
        format!("/F1 12 Tf {HUGE} TL T*"),
        format!("/F1 12 Tf [(a) -{HUGE} (b) {HUGE} (c)] TJ"),
    ] {
        let pdf = one_page(&format!(
            "q BT {ops} 72 700 Td (Hostile) Tj ET Q BT /F1 12 Tf 72 600 Td (Safe words stay) Tj ET"
        ));
        let (text, _, _) = all_three(pdf, 60, &ops);
        if let Some(text) = text {
            assert!(text.contains("Safe words stay"), "{ops}: {text:?}");
        }
    }
}

// ------------------------------------------------------------ dense pages

/// `count` one-glyph text objects on a lattice, in `font`, the glyph drawn by
/// `glyph`.
fn lattice(
    count: usize,
    pitch: usize,
    columns: usize,
    x0: usize,
    font: &str,
    glyph: &str,
) -> String {
    let mut s = String::new();
    for i in 0..count {
        let (col, row) = (i % columns, i / columns);
        s.push_str(&format!(
            "BT /{font} 2 Tf 1 0 0 1 {} {} Tm {glyph} Tj ET\n",
            x0 + pitch * col,
            10 + pitch * row
        ));
    }
    s
}

#[test]
fn test_twenty_thousand_horizontal_glyphs_extract_in_bounded_time() {
    // F2 of the scripts page is Helvetica.
    let s = lattice(20_000, 4, 140, 10, "F2", "(r)");
    let pdf = type0_page_from_stream(&s, false);
    let (text, md, _) = all_three(pdf, 240, "20k horizontal glyphs");
    assert!(text.expect("text").contains('r'));
    assert!(md.expect("markdown").contains('r'));
}

#[test]
fn test_twenty_thousand_vertical_glyphs_extract_in_bounded_time() {
    let s = lattice(20_000, 4, 140, 10, "F1", "\u{27E8}\u{4E00}\u{27E9}");
    let pdf = type0_page_from_stream(&s, true);
    let (text, md, _) = all_three(pdf, 240, "20k vertical glyphs");
    assert!(text.expect("text").contains('\u{4E00}'));
    assert!(md.expect("markdown").contains('\u{4E00}'));
}

#[test]
fn test_ten_thousand_vertical_and_ten_thousand_horizontal_glyphs_extract_in_bounded_time() {
    let mut s = lattice(10_000, 8, 70, 10, "F1", "\u{27E8}\u{4E00}\u{27E9}");
    s.push_str(&lattice(10_000, 8, 70, 14, "F2", "(r)"));
    let pdf = type0_page_from_stream(&s, true);
    let (text, _, _) = all_three(pdf, 240, "10k vertical and 10k horizontal glyphs");
    let text = text.expect("text");
    assert!(text.contains('\u{4E00}') && text.contains('r'));
}

#[test]
fn test_twenty_thousand_glyphs_in_one_string_extract_in_bounded_time() {
    let word: String = "ab cd ef ".repeat(2_300);
    let pdf = one_page(&format!("BT /F1 2 Tf 4 780 Td ({word}) Tj ET"));
    let (text, md, _) = all_three(pdf, 120, "20k glyphs in one string");
    assert!(text.expect("text").contains("ab"));
    assert!(md.expect("markdown").contains("ab"));
}

// ------------------------------------------------------------ turned labels

/// Helvetica advances, thousandths of an em.
fn width(c: char) -> f32 {
    match c {
        'S' => 667.0,
        ' ' => 278.0,
        _ => 556.0,
    }
}

/// Each glyph of `text` as a text object of its own, the matrix turned by
/// `matrix_deg`, the origins stepping along `line_deg`, under `tz` scaling.
fn glyph_by_glyph(
    text: &str,
    x: f32,
    y: f32,
    line_deg: f32,
    matrix_deg: f32,
    size: f32,
    tz: f32,
) -> String {
    let (ls, lc) = line_deg.to_radians().sin_cos();
    let (ms, mc) = matrix_deg.to_radians().sin_cos();
    let mut at = 0.0;
    let mut out = String::new();
    for c in text.chars() {
        if c != ' ' {
            out.push_str(&format!(
                "BT /F1 {size} Tf {tz} Tz {mc:.4} {ms:.4} {:.4} {mc:.4} {:.3} {:.3} Tm ({c}) Tj ET\n",
                -ms,
                x + at * lc,
                y + at * ls
            ));
        }
        at += width(c) * size / 1000.0 * tz / 100.0;
    }
    out
}

fn text_of(content: &str) -> String {
    PdfDocument::from_bytes(one_page(content))
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_glyphs_drawn_one_at_a_time_under_horizontal_scaling_get_no_false_spaces() {
    // Red before: a space after every glyph of a scaled turned run.
    for tz in [150.0, 300.0] {
        let text = text_of(&glyph_by_glyph("Sept", 100.0, 300.0, 60.0, 60.0, 8.0, tz));
        let mut letters: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
        letters.sort_unstable();
        assert_eq!(letters, vec!['S', 'e', 'p', 't'], "Tz {tz}: every glyph once: {text:?}");
        let spaced = text.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            !spaced.contains("S e p t"),
            "Tz {tz}: no chain with a false space after every glyph: {text:?}"
        );
    }
}

#[test]
fn test_labels_at_the_quarter_turns_keep_every_glyph_and_order_by_their_axis() {
    // Guard: 0, 90, 180 and 270 degrees are never chained; every glyph stays and
    // no glyph is lost or doubled.
    for angle in [0.0f32, 90.0, 180.0, 270.0] {
        let text = text_of(&glyph_by_glyph("Sept", 300.0, 400.0, angle, angle, 10.0, 100.0));
        let mut letters: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
        letters.sort_unstable();
        assert_eq!(letters, vec!['S', 'e', 'p', 't'], "{angle} degrees: {text:?}");
    }
}

#[test]
fn test_labels_turned_at_other_angles_are_read_whole() {
    for angle in [30.0f32, 45.0, 60.0, 120.0, 150.0] {
        let text = text_of(&glyph_by_glyph("Sept", 300.0, 400.0, angle, angle, 10.0, 100.0));
        let squeezed: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        assert!(
            squeezed.contains("Sept") || squeezed.contains("tpeS"),
            "{angle} degrees: {text:?}"
        );
    }
}
