//! Block-level layout features of the HTML to PDF pipeline: floats and
//! clearance (CSS 2.1 §9.5), multi-column layout (CSS Multi-column 1),
//! `z-index` stacking (CSS 2.1 §9.9 and Appendix E), the collapsing and
//! separated table border models (CSS 2.1 §17.6), `inline-block` boxes
//! (CSS 2.1 §10.3.9, §10.6.6, §10.8.1), sticky positioning (CSS Positioned
//! Layout 3 §3.4) and margin collapsing (CSS 2.1 §8.3.1).
//!
//! Before, each of these but margin collapsing raised a warning and was laid
//! out as if the property were not there.

use pdf_oxide::api::Pdf;
use pdf_oxide::extractors::warnings::drain_global_warnings;
use pdf_oxide::PdfDocument;

const FONT: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

/// Left margin of the default page, in points (20 mm).
const MARGIN_PT: f32 = 20.0 * 72.0 / 25.4;

/// Points per CSS px.
const PT: f32 = 0.75;

const LONG: &str = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi \
                    omicron pi rho sigma tau upsilon phi chi psi omega alpha beta gamma delta \
                    epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma";

fn convert(html: &str, css: &str) -> PdfDocument {
    let pdf = Pdf::from_html_css(html, css, FONT.to_vec()).expect("convert");
    PdfDocument::from_bytes(pdf.into_bytes()).expect("reopen")
}

/// `(bottom y, left x, right x, word)` of every word on the page: its
/// characters, split at spaces and at gaps between characters, so that the
/// pieces a line is painted in are told apart however the extractor merges
/// them into spans.
fn spans(doc: &PdfDocument) -> Vec<(f32, f32, f32, String)> {
    let mut words: Vec<(f32, f32, f32, String)> = Vec::new();
    let mut last: Option<(f32, f32)> = None;
    for c in doc.extract_chars(0).expect("chars") {
        let (x, y, w) = (c.bbox.x, c.bbox.y, c.bbox.width);
        if c.char.is_whitespace() {
            last = None;
            continue;
        }
        let joins =
            last.is_some_and(|(right, base)| (base - y).abs() < 0.5 && (x - right).abs() < 0.5);
        match words.last_mut() {
            Some(word) if joins => {
                word.2 = x + w;
                word.3.push(c.char);
            },
            _ => words.push((y, x, x + w, c.char.to_string())),
        }
        last = Some((x + w, y));
    }
    words
}

fn span_with<'a>(s: &'a [(f32, f32, f32, String)], needle: &str) -> &'a (f32, f32, f32, String) {
    s.iter()
        .find(|x| x.3.contains(needle))
        .unwrap_or_else(|| panic!("{needle:?} not on the page: {s:?}"))
}

/// The filled rectangles of the page in paint order: `(x, y, width, height,
/// [r, g, b])`, in points.
fn fills(doc: &PdfDocument) -> Vec<(f32, f32, f32, f32, [f32; 3])> {
    let content = String::from_utf8_lossy(&doc.get_page_content_data(0).unwrap()).to_string();
    let mut out = Vec::new();
    let mut stack: Vec<f32> = Vec::new();
    let mut fill = [0.0f32; 3];
    let mut pending: Vec<(f32, f32, f32, f32)> = Vec::new();
    for token in content.split_ascii_whitespace() {
        if let Ok(v) = token.parse::<f32>() {
            stack.push(v);
            continue;
        }
        let n = stack.len();
        match token {
            "rg" if n >= 3 => fill = [stack[n - 3], stack[n - 2], stack[n - 1]],
            "re" if n >= 4 => {
                pending.push((stack[n - 4], stack[n - 3], stack[n - 2], stack[n - 1]))
            },
            "f" | "f*" => {
                for r in pending.drain(..) {
                    out.push((r.0, r.1, r.2, r.3, fill));
                }
            },
            "S" | "n" | "B" | "b" => pending.clear(),
            _ => {},
        }
        stack.clear();
    }
    out
}

fn fills_of(doc: &PdfDocument, rgb: [f32; 3]) -> Vec<(f32, f32, f32, f32)> {
    fills(doc)
        .iter()
        .filter(|f| f.4.iter().zip(rgb).all(|(a, b)| (a - b).abs() < 0.01))
        .map(|f| (f.0, f.1, f.2, f.3))
        .collect()
}

fn no_layout_warning_about(what: &str) {
    let said = drain_global_warnings();
    assert!(
        !said.iter().any(|w| w.message.contains(what)),
        "{what} is laid out, not warned about: {said:?}"
    );
}

// ── floats ──────────────────────────────────────────────────────────────

#[test]
fn test_text_beside_a_left_float_wraps_around_it_and_returns_below_it() {
    let _ = drain_global_warnings();
    let doc = convert(
        &format!(
            "<div style='width: 400px'><div style='float: left; width: 100px; height: 60px; \
             background-color: #ff0000'></div><p>{LONG} {LONG}</p></div>"
        ),
        "",
    );
    no_layout_warning_about("float");
    let reds = fills_of(&doc, [1.0, 0.0, 0.0]);
    assert_eq!(reds.len(), 1, "{reds:?}");
    let (fx, fy, fw, fh) = reds[0];
    assert!((fx - MARGIN_PT).abs() < 0.5 && (fw - 100.0 * PT).abs() < 0.5, "{reds:?}");
    let s = spans(&doc);
    // A line whose box reaches the float's bottom is still beside it; one a
    // line height lower is below it.
    let beside: Vec<_> = s.iter().filter(|x| x.0 > fy + 1.0).collect();
    let below: Vec<_> = s.iter().filter(|x| x.0 < fy - 12.0).collect();
    assert!(!beside.is_empty() && !below.is_empty(), "{s:?} around {reds:?}");
    for b in &beside {
        assert!(b.1 >= fx + fw - 0.5, "a line beside the float starts after it: {b:?}");
    }
    assert!(
        below.iter().any(|b| (b.1 - MARGIN_PT).abs() < 1.0),
        "a line below the float starts at the left edge again: {below:?}"
    );
    let _ = fh;
}

#[test]
fn test_a_right_float_sits_at_the_right_edge_and_text_stops_short_of_it() {
    let doc = convert(
        &format!(
            "<div style='width: 400px'><div style='float: right; width: 100px; height: 60px; \
             background-color: #ff0000'></div><p>{LONG}</p></div>"
        ),
        "",
    );
    let reds = fills_of(&doc, [1.0, 0.0, 0.0]);
    let (fx, fy, fw, _) = reds[0];
    assert!((fx + fw - (MARGIN_PT + 400.0 * PT)).abs() < 0.5, "{reds:?}");
    for b in spans(&doc).iter().filter(|x| x.0 > fy + 1.0) {
        assert!(b.2 <= fx + 0.5, "a line beside the float ends before it: {b:?} {fx}");
    }
}

#[test]
fn test_clear_moves_a_block_below_the_float() {
    let doc = convert(
        "<div style='float: left; width: 100px; height: 80px; background-color: #ff0000'></div>\
         <div style='clear: left'>cleared</div>",
        "",
    );
    let (_, fy, _, _) = fills_of(&doc, [1.0, 0.0, 0.0])[0];
    let s = spans(&doc);
    let cleared = span_with(&s, "cleared");
    assert!(cleared.0 < fy, "the cleared block starts below the float: {cleared:?} {fy}");
    assert!((cleared.1 - MARGIN_PT).abs() < 1.0, "{cleared:?}");
}

#[test]
fn test_a_floated_image_at_the_start_of_a_paragraph_has_the_text_beside_it() {
    let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABQAAAAKCAIAAAA7N+mxAAAAFElEQVR4nGNgaPhPPhrVPKqZEAIAza8rSBhvBrcAAAAASUVORK5CYII=";
    let doc = convert(
        &format!(
            "<p style='width: 400px'><img src='{png}' style='float: left; width: 80px; \
             height: 40px'>{LONG}</p>"
        ),
        "",
    );
    let s = spans(&doc);
    let first = span_with(&s, "alpha");
    assert!(first.1 >= MARGIN_PT + 80.0 * PT - 0.5, "{first:?}");
}

// ── multi-column ────────────────────────────────────────────────────────

#[test]
fn test_column_count_sets_the_text_in_balanced_columns() {
    let _ = drain_global_warnings();
    // One column as wide as each of the two.
    let single = convert(&format!("<div style='width: 190px'>{LONG}</div><p>after</p>"), "");
    let doc = convert(
        &format!(
            "<div style='width: 400px; column-count: 2; column-gap: 20px'>{LONG}</div>\
             <p>after</p>"
        ),
        "",
    );
    no_layout_warning_about("multi-column");
    let s = spans(&doc);
    let second_column = MARGIN_PT + (190.0 + 20.0) * PT;
    let lefts: Vec<f32> = s
        .iter()
        .filter(|x| !x.3.contains("after"))
        .map(|x| x.1)
        .collect();
    assert!(lefts.iter().any(|&x| (x - MARGIN_PT).abs() < 1.0), "{s:?}");
    assert!(lefts.iter().any(|&x| (x - second_column).abs() < 1.0), "{s:?}");
    for (_, l, r, t) in s.iter().filter(|x| (x.1 - MARGIN_PT).abs() < 1.0) {
        assert!(*r <= MARGIN_PT + 190.0 * PT + 1.0, "{t:?} {l}..{r} stays in its column");
    }
    // Balanced: the block is about half as tall as the one column, so what
    // follows moves up.
    let after_single = span_with(&spans(&single), "after").0;
    let after_cols = span_with(&s, "after").0;
    let single_height = spans(&single).iter().map(|x| x.0).fold(0.0f32, f32::max) - after_single;
    assert!(
        after_cols > after_single + single_height * 0.3,
        "the columns are shorter than the one column: {after_cols} {after_single}"
    );
    let first_tops: Vec<f32> = s
        .iter()
        .filter(|x| (x.1 - MARGIN_PT).abs() < 1.0)
        .map(|x| x.0)
        .collect();
    let second_tops: Vec<f32> = s
        .iter()
        .filter(|x| (x.1 - second_column).abs() < 1.0)
        .map(|x| x.0)
        .collect();
    let top = |v: &[f32]| v.iter().copied().fold(0.0f32, f32::max);
    assert!((top(&first_tops) - top(&second_tops)).abs() < 0.5, "both start at the top");
}

#[test]
fn test_column_width_fits_as_many_columns_as_the_width_allows() {
    let doc = convert(
        &format!("<div style='width: 400px; column-width: 120px; column-gap: 10px'>{LONG}</div>"),
        "",
    );
    let s = spans(&doc);
    let mut lefts: Vec<i32> = s
        .iter()
        .map(|x| ((x.1 - MARGIN_PT) / PT).round() as i32)
        .collect();
    lefts.sort();
    lefts.dedup();
    // (400 + 10) / (120 + 10) = 3 columns of (410 / 3 - 10) px.
    let w = 410.0 / 3.0;
    for k in 0..3 {
        let at = (k as f32 * w).round() as i32;
        assert!(lefts.iter().any(|&l| (l - at).abs() <= 1), "column {k} at {at}: {lefts:?}");
    }
}

// ── z-index ─────────────────────────────────────────────────────────────

#[test]
fn test_a_higher_z_index_is_painted_over_a_lower_one_whatever_the_source_order() {
    let _ = drain_global_warnings();
    let doc = convert(
        "<div style='position: relative; height: 100px'>\
         <div style='position: absolute; z-index: 2; width: 50px; height: 50px; \
         background-color: #ff0000'></div>\
         <div style='position: absolute; z-index: 1; width: 50px; height: 50px; \
         background-color: #0000ff'></div></div>",
        "",
    );
    no_layout_warning_about("z-index");
    let order: Vec<[f32; 3]> = fills(&doc).iter().map(|f| f.4).collect();
    let at = |rgb: [f32; 3]| order.iter().position(|c| *c == rgb).expect("painted");
    assert!(at([0.0, 0.0, 1.0]) < at([1.0, 0.0, 0.0]), "blue first, red over it: {order:?}");
}

#[test]
fn test_a_negative_z_index_is_painted_under_the_flow() {
    let doc = convert(
        "<div style='background-color: #00ff00; height: 40px'>\
         <div style='position: absolute; z-index: -1; width: 50px; height: 50px; \
         background-color: #ff0000'></div></div>",
        "",
    );
    let order: Vec<[f32; 3]> = fills(&doc).iter().map(|f| f.4).collect();
    let at = |rgb: [f32; 3]| order.iter().position(|c| *c == rgb).expect("painted");
    assert!(at([1.0, 0.0, 0.0]) < at([0.0, 1.0, 0.0]), "{order:?}");
}

#[test]
fn test_z_index_on_a_box_that_is_not_positioned_changes_nothing() {
    let doc = convert(
        "<div style='z-index: 5; height: 20px; background-color: #ff0000'></div>\
         <div style='margin-top: -10px; height: 20px; background-color: #0000ff'></div>",
        "",
    );
    let order: Vec<[f32; 3]> = fills(&doc).iter().map(|f| f.4).collect();
    let at = |rgb: [f32; 3]| order.iter().position(|c| *c == rgb).expect("painted");
    assert!(at([1.0, 0.0, 0.0]) < at([0.0, 0.0, 1.0]), "{order:?}");
}

// ── table borders ───────────────────────────────────────────────────────

fn cell_gap(css: &str) -> f32 {
    let doc = convert("<table><tr><td>first</td><td>second</td></tr></table>", css);
    let s = spans(&doc);
    span_with(&s, "second").1 - span_with(&s, "first").2
}

#[test]
fn test_border_spacing_separates_the_cells() {
    let _ = drain_global_warnings();
    let none = cell_gap("table { border-spacing: 2px } td { padding: 0 }");
    let spaced = cell_gap("table { border-spacing: 12px } td { padding: 0 }");
    no_layout_warning_about("border-spacing");
    assert!((spaced - none - 10.0 * PT).abs() < 0.5, "{spaced} {none}");
}

#[test]
fn test_collapsed_borders_are_shared_between_neighbouring_cells() {
    let _ = drain_global_warnings();
    let separate =
        cell_gap("table { border-spacing: 0 } td { padding: 0; border: 4px solid #000 }");
    let collapsed =
        cell_gap("table { border-collapse: collapse } td { padding: 0; border: 4px solid #000 }");
    no_layout_warning_about("border-collapse");
    // Separate: both cells' borders lie between the texts; collapsed: one.
    assert!((separate - collapsed - 4.0 * PT).abs() < 0.5, "{separate} {collapsed}");
}

#[test]
fn test_the_wider_border_wins_where_collapsed_borders_meet() {
    let doc = convert(
        "<table><tr><td class=a>first</td><td class=b>second</td></tr></table>",
        "table { border-collapse: collapse } td { padding: 0 } \
         .a { border: 2px solid #ff0000 } .b { border: 6px solid #0000ff }",
    );
    let blues = fills_of(&doc, [0.0, 0.0, 1.0]);
    let s = spans(&doc);
    let (first, second) = (span_with(&s, "first"), span_with(&s, "second"));
    // The shared edge between the texts is blue and 6 px wide.
    assert!(
        blues.iter().any(|b| b.0 >= first.2 - 0.5
            && b.0 + b.2 <= second.1 + 0.5
            && (b.2 - 6.0 * PT).abs() < 0.3),
        "{blues:?} between {first:?} and {second:?}"
    );
    let reds = fills_of(&doc, [1.0, 0.0, 0.0]);
    assert!(
        !reds
            .iter()
            .any(|r| r.0 >= first.2 - 0.5 && r.0 + r.2 <= second.1 + 0.5 && r.3 > r.2),
        "no red edge between the cells: {reds:?}"
    );
}

// ── inline-block ────────────────────────────────────────────────────────

#[test]
fn test_an_inline_block_takes_its_width_and_height_in_the_line() {
    let _ = drain_global_warnings();
    let doc = convert(
        "<p>before <span style='display: inline-block; width: 100px; height: 50px; \
         background-color: #00ff00'>in</span> after</p>",
        "",
    );
    no_layout_warning_about("inline-block");
    let greens = fills_of(&doc, [0.0, 1.0, 0.0]);
    assert_eq!(greens.len(), 1, "{greens:?}");
    let (gx, gy, gw, gh) = greens[0];
    assert!((gw - 100.0 * PT).abs() < 0.3 && (gh - 50.0 * PT).abs() < 0.3, "{greens:?}");
    let s = spans(&doc);
    let (before, inside, after) =
        (span_with(&s, "before"), span_with(&s, "in"), span_with(&s, "after"));
    assert!(
        gx >= before.2 - 0.5 && after.1 >= gx + gw - 0.5,
        "{before:?} {greens:?} {after:?}"
    );
    assert!((inside.1 - gx).abs() < 1.0, "its text starts at its left edge: {inside:?}");
    // Its baseline is that of its last line, its only one, at its top: the
    // text inside and the text around it share one baseline, and the rest of
    // the box hangs below it.
    assert!((inside.0 - before.0).abs() < 0.5, "{inside:?} {before:?}");
    assert!(gy < before.0 - 30.0 * PT, "{greens:?} {before:?}");
}

#[test]
fn test_inline_blocks_without_a_width_shrink_to_their_content_and_sit_side_by_side() {
    let doc = convert(
        "<div><span class=b>one</span><span class=b>two</span></div>",
        ".b { display: inline-block; background-color: #00ff00 }",
    );
    let greens = fills_of(&doc, [0.0, 1.0, 0.0]);
    assert_eq!(greens.len(), 2, "{greens:?}");
    assert!((greens[0].1 - greens[1].1).abs() < 0.3, "one line: {greens:?}");
    assert!(greens[0].2 < 60.0 * PT, "shrunk to its text: {greens:?}");
    assert!((greens[1].0 - (greens[0].0 + greens[0].2)).abs() < 0.3, "{greens:?}");
}

// ── sticky ──────────────────────────────────────────────────────────────

/// The sticky box sits in a parent tall enough to let it move: it never
/// leaves its containing block.
#[test]
fn test_sticky_top_keeps_a_box_that_far_from_the_top_of_the_page() {
    let _ = drain_global_warnings();
    let plain = convert("<div style='height: 300px'><div>mark</div></div>", "");
    let sticky = convert(
        "<div style='height: 300px'><div style='position: sticky; top: 50px'>mark</div></div>",
        "",
    );
    no_layout_warning_about("sticky");
    let y = |d: &PdfDocument| span_with(&spans(d), "mark").0;
    assert!((y(&plain) - y(&sticky) - 50.0 * PT).abs() < 0.5, "{} {}", y(&plain), y(&sticky));
}

#[test]
fn test_sticky_does_not_move_a_box_already_far_enough_down() {
    let plain = convert("<div style='height: 200px'></div><div>mark</div>", "");
    let sticky = convert(
        "<div style='height: 200px'></div><div style='position: sticky; top: 50px'>mark</div>",
        "",
    );
    let y = |d: &PdfDocument| span_with(&spans(d), "mark").0;
    assert!((y(&plain) - y(&sticky)).abs() < 0.5);
}

#[test]
fn test_sticky_stays_inside_its_containing_block() {
    let doc = convert(
        "<div style='height: 60px'><div style='position: sticky; top: 500px; height: 20px'>\
         mark</div></div><div>next</div>",
        "",
    );
    let s = spans(&doc);
    let (mark, next) = (span_with(&s, "mark"), span_with(&s, "next"));
    // Moved down as far as its parent lets it: its bottom at the parent's.
    assert!(mark.0 > next.0, "{mark:?} {next:?}");
    let top_of_page = spans(&convert("<div>mark</div>", ""))[0].0;
    assert!((top_of_page - mark.0 - 40.0 * PT).abs() < 0.5, "{mark:?} {top_of_page}");
}

// ── margin collapsing ───────────────────────────────────────────────────

#[test]
fn test_the_margins_of_adjoining_siblings_collapse_to_the_larger() {
    let y = |html: &str| span_with(&spans(&convert(html, "")), "b").0;
    let both = y("<div style='margin-bottom: 30px'>a</div><div style='margin-top: 20px'>b</div>");
    let larger = y("<div style='margin-bottom: 30px'>a</div><div>b</div>");
    assert!((both - larger).abs() < 0.3, "30 and 20 collapse to 30: {both} {larger}");
}

#[test]
fn test_the_top_margin_of_a_first_child_collapses_with_its_parents() {
    let y = |html: &str| span_with(&spans(&convert(html, "")), "x").0;
    let nested = y("<div style='margin-top: 40px'><p style='margin-top: 30px'>x</p></div>");
    let outer = y("<div style='margin-top: 40px'><p>x</p></div>");
    assert!((nested - outer).abs() < 0.3, "40 and 30 collapse to 40: {nested} {outer}");
}

#[test]
fn test_a_border_keeps_a_parent_and_child_margin_apart() {
    let y = |html: &str| span_with(&spans(&convert(html, "")), "x").0;
    let bordered = y(
        "<div style='margin-top: 40px; border-top: 1px solid #000'><p style='margin-top: 30px'>x</p></div>",
    );
    let outer = y("<div style='margin-top: 40px'><p>x</p></div>");
    assert!((outer - bordered - 31.0 * PT).abs() < 0.3, "{bordered} {outer}");
}

#[test]
fn test_a_float_is_painted_over_the_background_of_a_block_after_it() {
    let doc = convert(
        "<div style='float: left; width: 100px; height: 100px; background-color: #ff0000'></div>\
         <p style='background-color: #ffff00'>text</p>",
        "",
    );
    let order: Vec<[f32; 3]> = fills(&doc).iter().map(|f| f.4).collect();
    let at = |rgb: [f32; 3]| order.iter().position(|c| *c == rgb).expect("painted");
    assert!(at([1.0, 1.0, 0.0]) < at([1.0, 0.0, 0.0]), "{order:?}");
}

#[test]
fn test_a_float_after_text_in_its_line_is_said_to_go_below_it() {
    let _ = drain_global_warnings();
    let _ = convert("<p>item <span style='float: right'>five</span></p>", "");
    let said = drain_global_warnings();
    assert!(said.iter().any(|w| w.message.contains("float after text")), "{said:?}");
}

#[test]
fn test_a_multi_column_box_taller_than_a_page_says_its_columns_are_not_filled_by_page() {
    let _ = drain_global_warnings();
    let text = vec![LONG; 60].join(" ");
    let _ = convert(&format!("<div style='column-count: 2'>{text}</div>"), "");
    let said = drain_global_warnings();
    assert!(
        said.iter()
            .any(|w| w.message.contains("taller than a page")),
        "{said:?}"
    );
}

#[test]
fn test_a_relatively_positioned_inline_block_is_moved_by_its_offsets() {
    let y = |css: &str| {
        let doc = convert(
            &format!("<p>a <span style='display: inline-block; {css}'>mark</span></p>"),
            "",
        );
        let s = spans(&doc);
        let m = span_with(&s, "mark");
        (m.0, m.1)
    };
    let (y0, x0) = y("");
    let (y1, x1) = y("position: relative; top: 10px; left: 20px");
    assert!(
        (y0 - y1 - 10.0 * PT).abs() < 0.5 && (x1 - x0 - 20.0 * PT).abs() < 0.5,
        "{y0},{x0} {y1},{x1}"
    );
}
