//! Where the glyphs are that a replacement text stands for.

use crate::geometry::Rect;

/// More pieces of one sequence than it has lines, columns or words set apart: past them its
/// last piece takes in what follows.
const MOST_RUNS: usize = 1024;

/// A run of glyphs drawn in a sequence that has an `/ActualText` (ISO 32000-1:2008 §14.9.4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ReplacedRun {
    /// The box of the run, measured along it, in the page's user space.
    pub(crate) bbox: Rect,
    /// The angle of its baseline, in degrees.
    pub(crate) rotation_degrees: f32,
    pub(crate) mirrored: bool,
    /// Whether it goes back from its start, and whether its glyphs hang from its baseline.
    pub(crate) goes_back: bool,
    pub(crate) hangs: bool,
}

impl ReplacedRun {
    /// Whether `next` goes on with this run on its line, with no more than a letter's room
    /// between them.
    fn goes_on_with(&self, next: &Self) -> bool {
        let (this, that) = (&self.bbox, &next.bbox);
        let room = this.height.min(that.height);
        self.rotation_degrees == 0.0
            && next.rotation_degrees == 0.0
            && self.mirrored == next.mirrored
            && (self.goes_back, self.hangs) == (next.goes_back, next.hangs)
            && this.y == that.y
            && this.height == that.height
            && that.x <= this.x + this.width + room
            && this.x <= that.x + that.width + room
    }
}

/// The glyphs that one `/ActualText` stands for, as they are drawn. A sequence may move to
/// other lines and change its font, and its text is read at the first of its runs.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ReplacedText {
    /// Where its text is read: the pen at the first of its strings, whether that draws
    /// anything or not. A run without an extent.
    pub(crate) opened: Option<ReplacedRun>,
    pub(crate) runs: Vec<ReplacedRun>,
    /// Whether it has more than [`MOST_RUNS`], and the last one reaches around others.
    pub(crate) is_cut: bool,
}

impl ReplacedText {
    pub(crate) fn add(&mut self, run: ReplacedRun) {
        let is_full = self.runs.len() == MOST_RUNS;
        match self.runs.last_mut() {
            Some(last) if last.goes_on_with(&run) => last.bbox = last.bbox.union(&run.bbox),
            Some(last) if is_full => {
                self.is_cut = true;
                let upright = |run: &ReplacedRun| {
                    let region = crate::editor::SourceRun::drawn_at(run).areas(&run.bbox);
                    let boxes = region.iter().map(|region| region.rect());
                    boxes.reduce(|all, one| all.union(&one))
                };
                let both = [upright(last), upright(&run)].into_iter().flatten();
                *last = ReplacedRun {
                    bbox: both.reduce(|all, one| all.union(&one)).unwrap_or(last.bbox),
                    rotation_degrees: 0.0,
                    mirrored: false,
                    goes_back: false,
                    hangs: false,
                };
            },
            _ => self.runs.push(run),
        }
    }
}

#[cfg(test)]
#[path = "_tests/replaced_text__tests.rs"]
mod tests;
