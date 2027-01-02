use super::*;
use crate::geometry::Rect;

fn glyph(text: &str, x: f32, y: f32, advance: f32, rotation: f32) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        bbox: Rect::new(x, y, advance, 8.0),
        font_size: 8.0,
        rotation_degrees: rotation,
        ..TextSpan::default()
    }
}

/// Glyphs of `text` placed along the direction `deg`, each its own run.
fn label(text: &str, x: f32, y: f32, deg: f32, rotation: f32) -> Vec<TextSpan> {
    let (sin, cos) = deg.to_radians().sin_cos();
    let mut at = 0.0;
    text.chars()
        .map(|c| {
            let g = glyph(&c.to_string(), x + at * cos, y + at * sin, 4.0, rotation);
            at += 4.0;
            g
        })
        .collect()
}

fn texts(spans: &[TextSpan]) -> Vec<&str> {
    spans.iter().map(|s| s.text.as_str()).collect()
}

#[test]
fn test_glyphs_along_a_turned_line_join_into_one_run() {
    let mut spans = label("Sep10", 100.0, 100.0, 60.0, 60.0);
    join_rotated_glyph_chains(&mut spans);
    assert_eq!(texts(&spans), ["Sep10"]);
}

#[test]
fn test_glyphs_stacked_down_a_line_join_whatever_the_matrix_angle() {
    // Upright glyphs (a small matrix angle) stepping straight down.
    let mut spans = label("320", 100.0, 100.0, -90.0, 6.5);
    join_rotated_glyph_chains(&mut spans);
    assert_eq!(texts(&spans), ["320"]);
}

#[test]
fn test_a_word_gap_keeps_its_space_and_a_far_label_stays_apart() {
    let mut first = label("Sep", 100.0, 100.0, 60.0, 60.0);
    // The next word starts a quarter em past the advance of the last glyph.
    let (sin, cos) = 60f32.to_radians().sin_cos();
    let at = 3.0 * 4.0 + 2.0;
    first.extend(label("Oct", 100.0 + at * cos, 100.0 + at * sin, 60.0, 60.0));
    // Another label elsewhere on the page.
    first.extend(label("Nov", 300.0, 100.0, 60.0, 60.0));
    join_rotated_glyph_chains(&mut first);
    assert_eq!(texts(&first), ["Sep Oct", "Nov"]);
}

#[test]
fn test_glyphs_under_horizontal_scaling_are_left_alone() {
    // Stretched to 300 %, a 4 pt glyph advances 12 pt, wider than the 8 pt
    // font is tall: the smaller side of the box is then the font size, not
    // the advance, and a chain read from it would put a space after
    // every glyph.
    let (sin, cos) = 60f32.to_radians().sin_cos();
    let mut spans: Vec<TextSpan> = (0..3)
        .map(|i| {
            let at = 12.0 * i as f32;
            let mut g = glyph("a", 100.0 + at * cos, 100.0 + at * sin, 12.0, 60.0);
            g.horizontal_scaling = 300.0;
            g
        })
        .collect();
    join_rotated_glyph_chains(&mut spans);
    assert_eq!(texts(&spans), ["a", "a", "a"]);
}

#[test]
fn test_upright_glyphs_are_left_alone() {
    let mut spans = label("abc", 100.0, 100.0, 0.0, 0.0);
    join_rotated_glyph_chains(&mut spans);
    assert_eq!(texts(&spans), ["a", "b", "c"]);
}

#[test]
fn test_glyphs_that_leave_the_line_start_another_run() {
    let mut spans = label("ab", 100.0, 100.0, 60.0, 60.0);
    // The third glyph continues at right angles.
    spans.push(glyph("c", 98.54, 105.46, 4.0, 60.0));
    join_rotated_glyph_chains(&mut spans);
    assert_eq!(texts(&spans), ["ab", "c"]);
}

/// A glyph the pen went back over after it was drawn keeps its box in the run it joins.
#[test]
fn test_the_boxes_past_the_pen_of_joined_glyphs_are_kept() {
    let mut spans = label("345", 100.0, 100.0, 30.0, 30.0);
    let past = Rect::new(106.9, 104.0, 4.0, 8.0);
    spans[2].past_pen = vec![past];
    join_rotated_glyph_chains(&mut spans);
    assert_eq!(texts(&spans), ["345"]);
    assert_eq!(spans[0].past_pen, [past]);
}
