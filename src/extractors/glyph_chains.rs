//! Turned text drawn a glyph at a time, joined into the runs it spells.
//!
//! A chart axis, a survey bearing or a diagram label is often written by a
//! producer that gives every glyph its own text object, each placed at the
//! next glyph's origin along a line that is not the page's horizontal: the
//! labels of an axis turned 60 degrees, a bearing stacked down the page. Every
//! glyph is then a run of its own, and a reading order that sorts runs by row
//! shatters the label into its letters (`p ay n u g …` for `Sep 10`).
//!
//! The glyphs are joined here, in content-stream order and before any row or
//! reading-order decision, when each one stands where the previous glyph's
//! advance ends: the step from one origin to the next is about the advance of
//! the glyph before it, and along the line the first step set (ISO 32000-1
//! §9.4.4: a glyph's origin is the previous origin moved by its advance).
//! The geometry decides, not the angle: the line may be the text matrix's
//! direction or any other. A step well past the advance is a gap between two
//! words and keeps its space; a step that leaves the line, or is far beyond
//! a word gap, ends the run.

use crate::model::TextSpan;

/// A step may be this fraction of the previous glyph's advance short of it
/// (kerning and rounding) before the glyphs overlap rather than follow.
const MIN_STEP_OF_ADVANCE: f32 = 0.5;
/// The most the step may exceed the advance, in ems: past it the next glyph
/// belongs to another label.
const MAX_GAP_EM: f32 = 0.6;
/// A step that exceeds the advance by this many ems carries a word space.
const WORD_GAP_EM: f32 = 0.15;
/// The most a step may turn from the line the run's first step set.
const MAX_TURN_COS: f32 = 0.966; // cos 15 degrees

/// The advance of a turned run's box, whichever way its convention box lies:
/// the smaller side (an advance is under an em for the glyphs that stack in
/// a label; a full-width glyph's sides agree).
fn advance(s: &TextSpan) -> f32 {
    s.bbox.width.abs().min(s.bbox.height.abs())
}

/// Whether `span` can be part of a chain: one glyph (a leading space of a
/// word gap aside), shown at an angle that is no quarter turn, inked, not
/// mirrored, in horizontal writing mode.
///
/// A run of several glyphs already holds the producer's own word boundaries,
/// and a quarter turn has its own line assembly; only the single glyphs a
/// producer placed one by one at a free angle have neither.
fn is_candidate(s: &TextSpan) -> bool {
    let quarter = (s.rotation_degrees / 90.0 - (s.rotation_degrees / 90.0).round()).abs() < 0.006;
    s.text.chars().filter(|c| !c.is_whitespace()).count() == 1
        && s.text.chars().count() <= 2
        && !quarter
        // A glyph's box is read for its advance by its smaller side, which
        // holds while the advance is under an em; horizontal scaling (Tz,
        // §9.3.4) widens advances past it, so a scaled run is left alone.
        && (s.horizontal_scaling - 100.0).abs() < 0.5
        && !s.mirrored
        && s.wmode == 0
        && s.render_mode != 3
        && s.render_mode != 7
        && s.font_size > 0.0
        && s.font_size.is_finite()
        && s.bbox.x.is_finite()
        && s.bbox.y.is_finite()
        && advance(s) > 0.0
        && !s.text.is_empty()
}

/// Whether `n` continues the chain whose last run is `p`; the step and the
/// line direction the chain has set (`None` for a chain of one run).
fn follows(p: &TextSpan, n: &TextSpan, line: Option<(f32, f32)>) -> Option<(f32, f32, f32)> {
    if p.font_name != n.font_name
        || (p.font_size - n.font_size).abs() > 0.01 * p.font_size
        || p.mcid != n.mcid
        || p.artifact_type != n.artifact_type
        || (p.rotation_degrees - n.rotation_degrees).abs() > 0.01
    {
        return None;
    }
    let (dx, dy) = (n.bbox.x - p.bbox.x, n.bbox.y - p.bbox.y);
    let step = dx.hypot(dy);
    let adv = advance(p);
    if !step.is_finite() || step < MIN_STEP_OF_ADVANCE * adv {
        return None;
    }
    if step > adv + MAX_GAP_EM * p.font_size {
        return None;
    }
    let dir = (dx / step, dy / step);
    if let Some((lx, ly)) = line {
        if dir.0 * lx + dir.1 * ly < MAX_TURN_COS {
            return None;
        }
    }
    Some((dir.0, dir.1, step - adv))
}

/// Join the glyph-at-a-time turned runs of `spans`, which are in
/// content-stream order, into the runs they spell. Spans that are no part of
/// a chain, and the order of everything else, are left as they are.
pub(crate) fn join_rotated_glyph_chains(spans: &mut Vec<TextSpan>) {
    if !spans.iter().any(is_candidate) {
        return;
    }
    let mut out: Vec<TextSpan> = Vec::with_capacity(spans.len());
    // Index in `out` of the chain being built, its line, and the origin of
    // its last glyph (the run it started from advances by the sum of its
    // glyphs, so the last glyph's own box is kept for the next test).
    let mut open: Option<(usize, Option<(f32, f32)>, TextSpan)> = None;
    for s in std::mem::take(spans) {
        if !is_candidate(&s) {
            out.push(s);
            continue;
        }
        if let Some((at, line, last)) = open.as_mut() {
            if let Some((dx, dy, gap)) = follows(last, &s, *line) {
                let target = &mut out[*at];
                // The chain's glyph origins: the space, where one is put in,
                // stands where the chain ended, and the run's glyphs where
                // they were drawn. A side with none leaves the chain none.
                let chain_end = target.bbox.x + target.bbox.width;
                let target_placed = target.char_x_offsets.len() == target.text.chars().count();
                if gap > WORD_GAP_EM * target.font_size
                    && !target.text.ends_with(char::is_whitespace)
                    && !s.text.starts_with(char::is_whitespace)
                {
                    target.text.push(' ');
                    if !target.char_widths.is_empty() {
                        target.char_widths.push(gap);
                    }
                    if target_placed {
                        target.char_x_offsets.push(chain_end);
                    }
                }
                if target_placed && s.char_x_offsets.len() == s.text.chars().count() {
                    target.char_x_offsets.extend_from_slice(&s.char_x_offsets);
                } else {
                    target.char_x_offsets.clear();
                }
                // No drawn parts: the chains join before any reading pass
                // moves a run, so the chain's box is where it is drawn.
                target.text.push_str(&s.text);
                if target.char_widths.is_empty() || s.char_widths.is_empty() {
                    target.char_widths.clear();
                } else {
                    target.char_widths.extend_from_slice(&s.char_widths);
                }
                let right = (target.bbox.x + target.bbox.width).max(s.bbox.x + s.bbox.width);
                let top = (target.bbox.y + target.bbox.height).max(s.bbox.y + s.bbox.height);
                target.bbox.x = target.bbox.x.min(s.bbox.x);
                target.bbox.y = target.bbox.y.min(s.bbox.y);
                target.bbox.width = right - target.bbox.x;
                target.bbox.height = top - target.bbox.y;
                *line = Some((dx, dy));
                *last = s;
                continue;
            }
        }
        out.push(s.clone());
        open = Some((out.len() - 1, None, s));
    }
    *spans = out;
}

#[cfg(test)]
mod tests {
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
}
