//! Text painted over text already on the line.
//!
//! A filled form draws its labels and dot leaders first and the values over
//! them later, on the same baseline. Where a glyph stands says nothing of
//! which of the two it belongs to; the order of painting does: objects are
//! stacked in the order they are specified, the bottommost first (ISO 32000-1
//! §8.2). So a line is told apart into the runs it was painted in, and a run
//! painted over an earlier one is read whole, after the run it covers.

use crate::geometry::Rect;
use crate::model::text::DrawnPart;
use crate::pipeline::converters::toc_detector;

/// One piece of text of a page or a line. One without a width (a turned run,
/// whose box does not lie along the line) stands over nothing.
#[derive(Clone, Copy)]
pub(crate) struct Piece<'a> {
    pub(crate) bbox: Rect,
    /// Where it was painted in the content stream.
    pub(crate) sequence: usize,
    pub(crate) size: f32,
    pub(crate) text: &'a str,
    /// Where its parts were painted, if on several baselines (a base joined
    /// with its subscript); empty for a piece on one.
    pub(crate) parts: &'a [DrawnPart],
}

impl Piece<'_> {
    fn right(&self) -> f32 {
        self.bbox.x + self.bbox.width
    }

    /// The parts it was painted in: none for a piece on one baseline, nor for
    /// one of more parts than a base and its scripts have.
    fn few_parts(&self) -> &[DrawnPart] {
        if self.parts.len() > MAX_PARTS {
            return &[];
        }
        self.parts
    }

    /// The boxes it was painted in, each with its size, within its own box:
    /// that leaves out the spaces at its ends.
    fn drawn(&self) -> impl Iterator<Item = (Rect, f32)> + '_ {
        let parts = self.few_parts();
        let whole = parts.is_empty().then_some((self.bbox, self.size));
        let parts = parts.iter().map(|p| {
            let left = p.rect.x.max(self.bbox.x);
            let right = (p.rect.x + p.rect.width).min(self.right());
            let width = (right - left).max(0.0);
            (Rect::new(left, p.rect.y, width, p.rect.height), p.font_size)
        });
        whole.into_iter().chain(parts)
    }

    /// The width the two share on one line: where their baselines are nearer
    /// than those of a superscript and a subscript, in type of like size. A
    /// watermark across the page is on no line of its text.
    fn shared(&self, other: &Piece) -> f32 {
        let mut width = 0.0;
        for (a, a_size) in self.drawn() {
            for (b, b_size) in other.drawn() {
                let (small, large) = (a_size.min(b_size), a_size.max(b_size));
                if (a.y - b.y).abs() <= BASELINES_EM * small && large <= ONE_LINE_SIZES * small {
                    let right = (a.x + a.width).min(b.x + b.width);
                    width += (right - a.x.max(b.x)).max(0.0);
                }
            }
        }
        width
    }

    /// Whether one of the two stands over the other: they share more than
    /// kerning and the rounding of widths do of the narrower one.
    fn covers(&self, other: &Piece) -> bool {
        self.shared(other) > 0.3 * self.bbox.width.min(other.bbox.width)
    }

    fn written(&self) -> bool {
        self.text.chars().any(char::is_alphanumeric)
    }
}

/// Pieces painted one after the other are one run while no wider gap than
/// this, in sizes, parts them: a word space, or the pitch of a leader's dots.
const PAINTED_RUN_GAP_EM: f32 = 1.5;
/// How far apart, in sizes, the baselines of two texts of one line can be:
/// less than those of a superscript and the subscript under it.
const BASELINES_EM: f32 = 0.35;
/// The most parts of one piece that are looked at one by one.
const MAX_PARTS: usize = 32;
/// How many times larger than another a text of its line is at the most.
const ONE_LINE_SIZES: f32 = 2.5;
/// How much of a leader, in sizes, a run painted over it covers: more than an
/// accent set on its letter, or a full stop under a letter's edge.
const COVERED_EM: f32 = 0.4;
/// How much two runs of words share, in sizes and of the narrower one, where
/// one is written over the other. Words run a little into each other for
/// other reasons: a glyph of a formula kerned back, a cell too long.
const WORDS_COVERED_EM: f32 = 1.5;
const WORDS_COVERED: f32 = 0.5;
/// The most pieces of one line that are compared with each other. A line of
/// more keeps the order of its places, as every line without an overlap does.
const MAX_PIECES: usize = 600;

/// The runs text was painted in, where one covers another.
pub(crate) struct Layers {
    /// The run of each piece.
    run: Vec<usize>,
    /// For each run painted over an earlier one, the piece it is read after:
    /// the last of the leader it stands over, or of the whole earlier run.
    over: Vec<Option<usize>>,
    /// For each run, whether it is a stamp: painted across words and the
    /// leader after them, it is no value of the leader and no word of the line.
    stamp: Vec<bool>,
}

impl Layers {
    /// Whether one of pieces `a` and `b` is of a run painted over another and
    /// the other piece is not of that run.
    pub(crate) fn part(&self, a: usize, b: usize) -> bool {
        let (a, b) = (self.run[a], self.run[b]);
        a != b && (self.over[a].is_some() || self.over[b].is_some())
    }

    /// Whether piece `k` is of a stamp, which stands on a line of its own.
    pub(crate) fn stamped(&self, k: usize) -> bool {
        self.stamp[self.run[k]]
    }

    /// The pieces in the order given, but each run painted over an earlier
    /// one after what it covers of that one.
    pub(crate) fn order(&self) -> Vec<usize> {
        let mut pieces: Vec<Vec<usize>> = vec![Vec::new(); self.over.len()];
        for (k, &r) in self.run.iter().enumerate() {
            if self.over[r].is_some() {
                pieces[r].push(k);
            }
        }
        let mut above: Vec<Vec<usize>> = vec![Vec::new(); self.run.len()];
        for (r, after) in self.over.iter().enumerate() {
            if let Some(after) = after {
                above[*after].push(r);
            }
        }
        // Of several values over one leader, the one given first is read first.
        for runs in &mut above {
            runs.sort_by_key(|&r| pieces[r].first().copied());
        }
        let mut order = Vec::with_capacity(self.run.len());
        let mut next: Vec<usize> = Vec::new();
        for (k, &r) in self.run.iter().enumerate() {
            if self.over[r].is_some() {
                continue;
            }
            next.push(k);
            while let Some(k) = next.pop() {
                order.push(k);
                for &r in above[k].iter().rev() {
                    next.extend(pieces[r].iter().rev());
                }
            }
        }
        order
    }
}

/// The layers of `line`, in any order of its pieces, or `None` where no run
/// covers another (nearly every line), and for a right-to-left line, whose
/// runs may be painted in either direction.
pub(crate) fn of_line(line: &[Piece]) -> Option<Layers> {
    if line.len() < 2 || line.len() > MAX_PIECES {
        return None;
    }
    // Most lines are settled here: no piece stands over its neighbours.
    let mut order: Vec<usize> = (0..line.len()).collect();
    order.sort_by(|&a, &b| line[a].bbox.x.total_cmp(&line[b].bbox.x));
    let mut reach = f32::NEG_INFINITY;
    let overlap = order.iter().any(|&k| {
        let within = line[k].bbox.x < reach;
        reach = reach.max(line[k].right());
        within
    });
    // A right-to-left line is painted in either direction (§14.8.2.3.3).
    if !overlap || line.iter().any(|p| crate::text::bidi::looks_rtl(p.text)) {
        return None;
    }
    // The runs, in the order they were painted.
    order.sort_by_key(|&k| line[k].sequence);
    let mut run = vec![0usize; line.len()];
    let mut runs: Vec<Vec<usize>> = Vec::new();
    for &k in &order {
        let goes_on = runs.last().and_then(|r| r.last()).is_some_and(|&last| {
            let (last, next) = (&line[last], &line[k]);
            let em = last.size.max(next.size).max(1.0);
            // What starts after the last piece does and near its end follows
            // it: kerned back into its last glyph, or that piece's box
            // reaches past the glyph, as a box measured with another font's
            // widths does.
            next.bbox.x > last.bbox.x
                && next.bbox.x >= last.right() - 0.5 * em
                && next.bbox.x - last.right() <= PAINTED_RUN_GAP_EM * em
        });
        if !goes_on {
            runs.push(Vec::new());
        }
        run[k] = runs.len() - 1;
        if let Some(r) = runs.last_mut() {
            r.push(k);
        }
    }
    // What is written over: letters and figures, or a leader, whose fills are
    // one line of them however they were shown. An accent or a stroke drawn
    // under or over a letter is part of that letter.
    let fills = |c: char| c == '_' || c != '•' && toc_detector::is_leader_glyph(c);
    // Words are written over by what starts on them; what starts before them
    // and runs into them (a table's cell too long for its column) is not.
    let filled = |k: usize| line[k].text.chars().filter(|c| fills(*c)).count();
    struct Target<'a> {
        piece: Piece<'a>,
        /// The piece what is written over it is read after.
        after: usize,
        /// A leader, or a label with one: made to be written over.
        blank: bool,
    }
    let targets: Vec<Vec<Target>> = runs
        .iter()
        .map(|run| {
            let last = |pieces: &[usize]| pieces.iter().copied().max().unwrap_or(0);
            // A leader that leads to the number its line ends in is no blank
            // to fill in: what is painted over it is read after the line. A
            // rule of underscores is one, whatever follows it (`____ 2024`).
            let number = run
                .iter()
                .rev()
                .take_while(|&&k| {
                    line[k]
                        .text
                        .chars()
                        .all(|c| c.is_ascii_digit() || c.is_whitespace())
                })
                .count();
            let leads_to_a_number = |after: usize| {
                number > 0
                    && !line[after].text.contains('_')
                    && run[run.len() - number..].iter().any(|&k| line[k].written())
                    && run.iter().position(|&k| k == after) == Some(run.len() - number - 1)
            };
            let read_after = |k: usize| if leads_to_a_number(k) { last(run) } else { k };
            let mut targets = Vec::new();
            for part in run.chunk_by(|&a, &b| line[a].written() == line[b].written()) {
                if line[part[0]].written() {
                    // A label and its leader can be one piece.
                    targets.extend(part.iter().map(|&k| {
                        let blank = filled(k) >= 3;
                        Target {
                            piece: line[k],
                            after: if blank { read_after(k) } else { last(run) },
                            blank,
                        }
                    }));
                    continue;
                }
                if part.iter().map(|&k| filled(k)).sum::<usize>() >= 3 {
                    let mut leader = line[part[0]];
                    leader.parts = &[];
                    leader.bbox = part
                        .iter()
                        .fold(leader.bbox, |b, &k| b.union(&line[k].bbox));
                    targets.push(Target {
                        piece: leader,
                        after: read_after(part[part.len() - 1]),
                        blank: true,
                    });
                }
            }
            targets
        })
        .collect();
    // Where the line of the run `earlier` ends, for the run `later` painted
    // over it: at its last piece, or past that at the end of a leader that
    // follows and of what the leader leads to.
    let mut along: Vec<usize> = (0..line.len()).collect();
    along.sort_by(|&a, &b| line[a].bbox.x.total_cmp(&line[b].bbox.x));
    let end_of_line = |earlier: usize, later: usize| {
        let last = runs[earlier].last().copied().unwrap_or(0);
        let mut end = runs[earlier].iter().copied().max().unwrap_or(last);
        let mut after_leader = filled(last) >= 3;
        let past = along.iter().copied().skip_while(|&k| k != last).skip(1);
        for k in past.filter(|&k| run[k] < later) {
            let leader = filled(k) >= 3;
            if !leader && !after_leader {
                break;
            }
            end = end.max(k);
            after_leader = leader;
        }
        end
    };
    let width = |r: usize| runs[r].iter().map(|&k| line[k].bbox.width).sum::<f32>();
    let over: Vec<Option<(usize, bool)>> = (0..runs.len())
        .map(|later| {
            if !runs[later].iter().any(|&k| line[k].written()) {
                return None;
            }
            let first = &line[runs[later][0]];
            (0..later).rev().find_map(|earlier| {
                let targets = &targets[earlier];
                let starts_on = targets.iter().any(|t| {
                    !t.piece.written() || t.piece.bbox.x <= first.bbox.x + 0.1 * first.size
                });
                if !starts_on {
                    return None;
                }
                let (mut on_blanks, mut on_words, mut all) = (0.0, 0.0, 0.0);
                let mut widest: Option<(f32, usize)> = None;
                for &a in &runs[later] {
                    let mut covered: Option<(f32, &Target)> = None;
                    // The most of one text's words under it, though it covers
                    // more of the leader after them.
                    let mut words = 0.0f32;
                    for t in targets {
                        // The same text twice is one text struck double.
                        if !line[a].covers(&t.piece) || line[a].text.trim() == t.piece.text.trim() {
                            continue;
                        }
                        let shared = line[a].shared(&t.piece);
                        if !t.blank {
                            words = words.max(shared);
                        }
                        if covered.is_none_or(|(most, _)| shared >= most) {
                            covered = Some((shared, t));
                        }
                    }
                    let Some((shared, target)) = covered else {
                        continue;
                    };
                    on_words += words;
                    all += shared;
                    // An accent over a dot of a formula is no value on a blank.
                    if target.blank && line[a].written() {
                        on_blanks += shared;
                    }
                    if widest.is_none_or(|(w, _)| shared > w) {
                        widest = Some((shared, target.after));
                    }
                }
                let over_words = all > WORDS_COVERED_EM * first.size
                    && all >= WORDS_COVERED * width(later).min(width(earlier));
                // A stamp across the words and the leader after them is no
                // value of the leader: it is read after the whole line.
                let across = on_words > WORDS_COVERED_EM * first.size;
                widest
                    .filter(|_| on_blanks > COVERED_EM * first.size || over_words)
                    .map(|(_, after)| {
                        if across {
                            let stamp = on_blanks > COVERED_EM * first.size;
                            (end_of_line(earlier, later), stamp)
                        } else {
                            (after, false)
                        }
                    })
            })
        })
        .collect();
    over.iter().any(Option::is_some).then(|| Layers {
        run,
        stamp: over.iter().map(|o| o.is_some_and(|(_, s)| s)).collect(),
        over: over
            .into_iter()
            .map(|o| o.map(|(after, _)| after))
            .collect(),
    })
}

/// The layers of the lines of a page, or `None` where nothing on it is
/// painted over.
pub(crate) fn of_page(pieces: &[Piece]) -> Option<Layers> {
    let mut order: Vec<usize> = (0..pieces.len())
        .filter(|&k| {
            let b = &pieces[k].bbox;
            b.x.is_finite() && b.y.is_finite() && b.width.is_finite() && b.width > 0.0
        })
        .collect();
    order.sort_by(|&a, &b| pieces[b].bbox.y.total_cmp(&pieces[a].bbox.y));
    let mut page: Option<Layers> = None;
    // One line, as far as a text over another of it may stand off its
    // baseline ([`Piece::shared`]).
    let one_line = |a: &usize, b: &usize| {
        let (a, b) = (&pieces[*a], &pieces[*b]);
        (a.bbox.y - b.bbox.y).abs() <= BASELINES_EM * a.size.min(b.size)
    };
    for line in order.chunk_by(one_line) {
        if line.len() < 2 {
            continue;
        }
        // In the page's order, which is the one a run is read after a piece
        // in: the pieces of one line can differ in their baselines' last bits.
        let mut line = line.to_vec();
        line.sort_unstable();
        let given: Vec<Piece> = line.iter().map(|&k| pieces[k]).collect();
        let Some(layers) = of_line(&given) else {
            continue;
        };
        let page = page.get_or_insert_with(|| Layers {
            run: vec![0; pieces.len()],
            over: vec![None],
            stamp: vec![false],
        });
        let first = page.over.len();
        for (&k, r) in line.iter().zip(&layers.run) {
            page.run[k] = first + r;
        }
        page.over
            .extend(layers.over.into_iter().map(|o| o.map(|k| line[k])));
        page.stamp.extend(layers.stamp);
    }
    page
}

#[cfg(test)]
#[path = "_tests/overdrawn__tests.rs"]
mod tests;
