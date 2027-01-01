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

/// How far back from the pen, in ems, a kern sets a part of a tracked word.
const KERNED_BACK_EM: f32 = 0.125;

/// A gap, in ems, wider than the word space of a text font, a quarter to a
/// third of an em. This and [`KERNED_BACK_EM`] are a layout heuristic: the
/// specification moves the pen (§9.4.4) and does not say what a word is.
///
/// A word tracked wider than this, with a part set back into its spacing by
/// more than a kern, is read as two: a sign placed after two brackets has the
/// same geometry.
const WIDE_GAP_EM: f32 = 0.4;

/// The spacing after the last glyph of a run, in the units of its advances.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct TrailingSpacing {
    /// The spacing after the last glyph; 0 where the run ends in none.
    pub(super) after_last: f32,
    /// The spacing after the glyph before it, on a run of two or more.
    before_last: Option<f32>,
    /// Whether the run ends in dots, as a leader or a piece of one does.
    dotted: bool,
    /// Whether the run is the last piece of one that was cut.
    last_piece: bool,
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
            dotted: ends_in_dots(text),
            last_piece: false,
        }
    }

    pub(super) fn is_none(self) -> bool {
        self.after_last == 0.0
    }

    /// The distance from the last glyph to a run that starts `gap` past the
    /// pen, or `None` where that run continues the text after the spacing: it
    /// starts at the pen or beyond it, or stands no further from the last
    /// glyph than the spacing keeps the run's own glyphs apart. Glyphs spread
    /// wider than words are do not make a word of a run placed among them: one
    /// set back by more than a kern, to a gap wider than a word space, has that
    /// gap, but for what follows the dots of a leader.
    pub(super) fn gap_from_the_glyph(self, gap: f32, em: f32) -> Option<f32> {
        if self.is_none() || gap >= -AT_THE_PEN_EM * em.abs() {
            return None;
        }
        let from_glyph = gap + self.after_last;
        let placed_apart =
            !self.dotted && gap < -KERNED_BACK_EM * em.abs() && from_glyph > WIDE_GAP_EM * em.abs();
        let within_tracking = !placed_apart
            && self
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
    /// has no leaders. The last piece of a cut run keeps its extent too, where
    /// no gap was measured from its glyph.
    pub(super) fn trim_finished(self, span: &mut TextSpan) {
        if !self.is_none() && !self.last_piece && !ends_in_a_leader(&span.text) {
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

/// The spacing noted for the run of a sequence number, or for the last piece
/// of one that was cut.
#[derive(Debug, Clone, Copy)]
pub(super) struct NotedSpacing {
    /// The characters of the span the note is of.
    chars: usize,
    /// The left edge of a last piece, which tells it from the other pieces:
    /// they have its sequence number, and may have as many characters.
    left: Option<f32>,
    spacing: TrailingSpacing,
}

impl NotedSpacing {
    pub(super) fn of_a_run(chars: usize, spacing: TrailingSpacing) -> Self {
        Self {
            chars,
            left: None,
            spacing,
        }
    }

    pub(super) fn of_a_last_piece(piece: &TextSpan, spacing: TrailingSpacing) -> Self {
        Self {
            chars: piece.char_widths.len(),
            left: Some(piece.bbox.x),
            spacing: TrailingSpacing {
                last_piece: true,
                ..spacing
            },
        }
    }

    /// The spacing after the last glyph of `span`, a span of the sequence
    /// noted: none where the note is of other characters.
    pub(super) fn after(&self, span: &TextSpan) -> TrailingSpacing {
        let noted = self.chars == span.char_widths.len()
            && self.left.is_none_or(|left| left == span.bbox.x);
        if noted {
            self.spacing
        } else {
            TrailingSpacing::default()
        }
    }
}

/// Whether the last two glyphs of `text` are leader dots, little white space
/// between them or none. It is asked of a run still growing, at each `Tm`, so
/// it looks at a fixed number of characters.
fn ends_in_dots(text: &str) -> bool {
    const LOOKED_AT: usize = 16;
    let mut glyphs = text
        .chars()
        .rev()
        .take(LOOKED_AT)
        .filter(|c| !c.is_whitespace());
    let mut dot = || {
        glyphs
            .next()
            .is_some_and(|c| is_leader_glyph(c) && c != '•')
    };
    dot() && dot()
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
