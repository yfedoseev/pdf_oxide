//! The spacing after a run's last glyph.
//!
//! Character spacing (`Tc`, ISO 32000-1:2008 §9.3.2) is added to the advance
//! of every glyph (§9.4.4), the last one too: it moves the pen, and is no part
//! of what the run draws. A run placed at the pen continues the text after
//! that spacing; one placed back inside it stands beside the last glyph, and
//! the gap between the two is measured from the glyph. Two boxes keep their
//! spacing: that of a leader, which fills the line up to its number, and that
//! of a run whose spacing is too narrow to place anything in.

use crate::layout::TextSpan;
use crate::pipeline::converters::toc_detector::{is_leader_glyph, LEADER_GLYPHS};

/// How far a run may stand from the pen, in ems of its size, and still be
/// drawn at it. Spacing no wider has no room for a run to be set back into.
const AT_THE_PEN_EM: f32 = 0.05;

/// The spacing after the last glyph of a run, in the units of its advances.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct TrailingSpacing {
    /// The spacing after the last glyph; 0 where the run ends in none.
    pub(super) after_last: f32,
    /// The spacing after the glyph before it, on a run of two or more.
    before_last: Option<f32>,
}

impl TrailingSpacing {
    /// The spacing at the end of a run of `text` at the font size `em`, whose
    /// characters are followed by `extras`. A run that ends in white space
    /// ends in a gap already.
    pub(super) fn of(text: &str, extras: &[f32], em: f32) -> Self {
        let Some((&after_last, before)) = extras.split_last() else {
            return Self::default();
        };
        let ends_in_a_glyph = text.chars().next_back().is_some_and(|c| !c.is_whitespace());
        let holds_a_run = after_last.is_finite() && after_last > AT_THE_PEN_EM * em.abs();
        if !ends_in_a_glyph || !holds_a_run {
            return Self::default();
        }
        Self {
            after_last,
            before_last: before.last().copied(),
        }
    }

    pub(super) fn is_none(self) -> bool {
        self.after_last == 0.0
    }

    /// The distance from the last glyph to a run that starts `gap` past the
    /// pen, or `None` where that run continues the text after the spacing: it
    /// starts at the pen or beyond it, or stands no further from the last
    /// glyph than the spacing keeps the run's own glyphs apart.
    pub(super) fn gap_from_the_glyph(self, gap: f32, em: f32) -> Option<f32> {
        if self.is_none() || gap >= -AT_THE_PEN_EM * em.abs() {
            return None;
        }
        let from_glyph = gap + self.after_last;
        let within_tracking = self
            .before_last
            .is_some_and(|spacing| from_glyph <= spacing);
        (!within_tracking).then_some(from_glyph)
    }

    /// Whether a run that starts `gap` past the pen starts at it.
    pub(super) fn is_at_the_pen(gap: f32, em: f32) -> bool {
        gap.abs() <= AT_THE_PEN_EM * em.abs()
    }

    /// End the box of a finished run at its last glyph, unless the run ends in
    /// a leader. A leader fills the line up to what it leads to, and the
    /// spacing after its last dot is part of the filling, as the spacing
    /// between the others is. This is a layout heuristic: the specification
    /// has no leaders.
    pub(super) fn trim_finished(self, span: &mut TextSpan) {
        if !self.is_none() && !ends_in_a_leader(&span.text) {
            self.trim(span);
        }
    }

    /// End `span`'s box, and the width of its last character, at its last
    /// glyph.
    pub(super) fn trim(self, span: &mut TextSpan) {
        if self.is_none() {
            return;
        }
        if let Some(last) = span.char_widths.last_mut() {
            *last -= self.after_last;
            span.bbox.width -= self.after_last;
        }
    }
}

/// Whether `text` ends in [`LEADER_GLYPHS`] dots or more, white space between
/// them or not. Bullets are not counted: five of them are a rating.
fn ends_in_a_leader(text: &str) -> bool {
    text.chars()
        .rev()
        .filter(|c| !c.is_whitespace())
        .take_while(|&c| is_leader_glyph(c) && c != '•')
        .take(LEADER_GLYPHS)
        .count()
        == LEADER_GLYPHS
}

#[cfg(test)]
#[path = "_tests/trailing_spacing__tests.rs"]
mod tests;
