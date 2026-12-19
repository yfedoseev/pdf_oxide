//! The empty space of a page: maximal empty rectangles among text boxes.
//!
//! A page's columns, sidebars and tables are the regions its whitespace
//! separates. Finding that whitespace directly — the rectangles no text box
//! reaches into — answers "is there a gutter here, and how far does it run"
//! from the page itself, the same way in every script and writing direction,
//! where counting the words or characters on either side answers it only for
//! the languages the count was tuned on.
//!
//! The search is a branch and bound over rectangles. Start from the region to
//! cover; take the best candidate (by a caller-given quality, highest first);
//! if no obstacle lies inside it, it is a maximal empty rectangle for that
//! quality and is reported; otherwise split it into the four rectangles left
//! of, right of, below and above one obstacle inside it (the one nearest its
//! centre), each of which excludes that obstacle, and continue. Each
//! rectangle reported is then an obstacle to the rest, so the cover does not
//! report the same space twice. This is the classic formulation of layout
//! analysis by whitespace (Baird; Breuel); the code here is this crate's own.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// An axis-aligned box, `x0 <= x1`, `y0 <= y1`, in page space (y up).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bx {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl Bx {
    pub fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Bx {
            x0: x0.min(x1),
            y0: y0.min(y1),
            x1: x0.max(x1),
            y1: y0.max(y1),
        }
    }

    pub fn width(&self) -> f32 {
        self.x1 - self.x0
    }

    pub fn height(&self) -> f32 {
        self.y1 - self.y0
    }

    /// Do the interiors of the two boxes overlap? Boxes that only touch do
    /// not: a gutter may run along a column's edge.
    pub fn overlaps(&self, other: &Bx) -> bool {
        self.x0 < other.x1 && other.x0 < self.x1 && self.y0 < other.y1 && other.y0 < self.y1
    }

    fn centre_distance(&self, other: &Bx) -> f32 {
        let (cx, cy) = ((self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5);
        let (ox, oy) = ((other.x0 + other.x1) * 0.5, (other.y0 + other.y1) * 0.5);
        (cx - ox).abs() + (cy - oy).abs()
    }
}

/// A candidate in the search: its box, its quality, and the obstacles that
/// may lie inside it (a subset of its parent's), a range of the search's one
/// list of them.
struct Candidate {
    quality: f32,
    bx: Bx,
    obstacles: std::ops::Range<usize>,
    /// How many obstacles there were when it was made: the rectangles found
    /// since are added to its list when it is examined, if they overlap it.
    seen: usize,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.quality == other.quality
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.quality.total_cmp(&other.quality)
    }
}

/// How many candidates a search may examine before it stops with what it
/// has: a bound on the work of a page built to make every split a new
/// candidate. A page of several hundred lines needs a few thousand.
const MAX_CANDIDATES: usize = 200_000;

/// How many obstacle references the candidates may hold between them. Each
/// candidate keeps the obstacles that may lie inside it, so memory is
/// candidates times obstacles; this bounds it whatever the page holds, and
/// the search stops with what it has found when the budget is spent.
const MAX_OBSTACLE_REFS: usize = 4_000_000;

#[cfg(test)]
thread_local! {
    /// How many times this thread's searches have read an obstacle of a
    /// candidate.
    static OBSTACLE_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// How many obstacles the candidates this thread's searches examined
    /// held between them.
    static CANDIDATE_OBSTACLES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many obstacles this thread's searches have read, and how many the
/// candidates they examined held.
#[cfg(test)]
pub(crate) fn obstacle_reads_and_held() -> (usize, usize) {
    (OBSTACLE_READS.with(|n| n.get()), CANDIDATE_OBSTACLES.with(|n| n.get()))
}

#[inline]
fn count_candidate_obstacles(n: usize) {
    #[cfg(test)]
    CANDIDATE_OBSTACLES.with(|c| c.set(c.get() + n));
    let _ = n;
}

#[inline]
fn count_obstacle_read() {
    #[cfg(test)]
    OBSTACLE_READS.with(|n| n.set(n.get() + 1));
    crate::work::add(crate::work::Work::CoverObstacleReads, 1);
}

/// [`maximal_empty_rectangles`] by scanning each candidate's list of the
/// obstacles that may lie inside it: the search as it was, kept for pages
/// whose boxes the index cannot measure (a centre that is not a finite
/// number) and as the reference the indexed search is tested against. Gives
/// the rectangles found, the candidates examined and the obstacle
/// references the candidates held, under the budgets `(max_candidates,
/// max_refs)`.
fn search_by_scan(
    bound: Bx,
    obstacles: &[Bx],
    quality: &dyn Fn(&Bx) -> f32,
    max_results: usize,
    min_quality: f32,
    (max_candidates, max_refs): (usize, usize),
) -> (Vec<Bx>, usize, usize) {
    let mut obs: Vec<Bx> = obstacles
        .iter()
        .copied()
        .filter(|o| {
            o.x0.is_finite()
                && o.x1.is_finite()
                && o.y0.is_finite()
                && o.y1.is_finite()
                && o.width() > 0.0
                && o.height() > 0.0
                && o.overlaps(&bound)
        })
        .collect();
    let mut found: Vec<Bx> = Vec::new();
    let mut heap = BinaryHeap::new();
    // Every candidate's obstacles, one after another. A candidate's list is
    // never read again once it is examined, and none is written after it is
    // made: a list of its own for each of a page's thousands of candidates
    // was most of the search's allocation.
    let mut lists: Vec<u32> = (0..obs.len() as u32).collect();
    let mut inside: Vec<u32> = Vec::new();
    let q = quality(&bound);
    if q > 0.0 && q >= min_quality {
        heap.push(Candidate {
            quality: q,
            bx: bound,
            obstacles: 0..lists.len(),
            seen: obs.len(),
        });
    }
    let mut examined = 0;
    let mut refs = obs.len();
    // The four pieces' lists, made in one pass over the candidate's
    // obstacles, then appended to `lists` one after another.
    let mut pieces_inside: [Vec<u32>; 4] = Default::default();
    while let Some(c) = heap.pop() {
        if found.len() >= max_results || examined >= max_candidates || refs > max_refs {
            break;
        }
        examined += 1;
        crate::work::add(crate::work::Work::CoverCandidates, 1);
        let Candidate {
            bx: b,
            obstacles,
            seen,
            ..
        } = c;
        // A candidate's list holds only obstacles that overlap it: each list
        // is cut down to its piece when the piece is made. The rectangles
        // found since this candidate was made are obstacles to it as they are
        // to any later one (obstacles from `seen` on are all found
        // rectangles), in the order they were found, after the list.
        inside.clear();
        inside.extend(
            (seen..obs.len())
                .filter(|&id| obs[id].overlaps(&b))
                .map(|id| id as u32),
        );
        count_candidate_obstacles(obstacles.len() + inside.len());
        // Pivot on the obstacle nearest the centre: splitting around it
        // makes the four pieces as even as the obstacles allow. The first of
        // equally near ones wins.
        let mut pivot: Option<(u32, f32)> = None;
        for &i in lists[obstacles.clone()].iter().chain(inside.iter()) {
            count_obstacle_read();
            let d = obs[i as usize].centre_distance(&b);
            if pivot.is_none_or(|(_, best)| d.total_cmp(&best) == Ordering::Less) {
                pivot = Some((i, d));
            }
        }
        let Some((pivot, _)) = pivot else {
            // Nothing inside: a maximal empty rectangle. It becomes an
            // obstacle to every later candidate; they take it up when they are
            // examined.
            found.push(b);
            obs.push(b);
            continue;
        };
        let p = obs[pivot as usize];
        let pieces = [
            Bx::new(b.x0, b.y0, p.x0.max(b.x0), b.y1),
            Bx::new(p.x1.min(b.x1), b.y0, b.x1, b.y1),
            Bx::new(b.x0, b.y0, b.x1, p.y0.max(b.y0)),
            Bx::new(b.x0, p.y1.min(b.y1), b.x1, b.y1),
        ];
        let kept: [Option<f32>; 4] = pieces.map(|piece| {
            if piece.width() <= 0.0 || piece.height() <= 0.0 {
                return None;
            }
            let q = quality(&piece);
            (q > 0.0 && q >= min_quality).then_some(q)
        });
        if kept.iter().all(Option::is_none) {
            continue;
        }
        // Every obstacle here overlaps `b`, and each piece shares three of
        // `b`'s sides: an obstacle overlaps a piece exactly when it reaches
        // past the piece's fourth side, the one the pivot cut.
        for v in &mut pieces_inside {
            v.clear();
        }
        let [left, right, below, above] = &mut pieces_inside;
        let (cut_x0, cut_x1, cut_y0, cut_y1) =
            (pieces[0].x1, pieces[1].x0, pieces[2].y1, pieces[3].y0);
        for &i in lists[obstacles].iter().chain(inside.iter()) {
            count_obstacle_read();
            let o = &obs[i as usize];
            if kept[0].is_some() && o.x0 < cut_x0 {
                left.push(i);
            }
            if kept[1].is_some() && cut_x1 < o.x1 {
                right.push(i);
            }
            if kept[2].is_some() && o.y0 < cut_y0 {
                below.push(i);
            }
            if kept[3].is_some() && cut_y1 < o.y1 {
                above.push(i);
            }
        }
        for ((piece, q), piece_inside) in pieces.into_iter().zip(kept).zip(&pieces_inside) {
            let Some(q) = q else { continue };
            let start = lists.len();
            lists.extend_from_slice(piece_inside);
            refs += piece_inside.len();
            heap.push(Candidate {
                quality: q,
                bx: piece,
                obstacles: start..lists.len(),
                seen: obs.len(),
            });
        }
    }
    (found, examined, refs)
}

/// The maximal empty rectangles of `bound` among `obstacles`, best first by
/// `quality`, at most `max_results` of them and none whose quality is below
/// `min_quality` (a quality of zero or less is never reported). Obstacles are
/// clipped to nothing outside `bound`; a degenerate obstacle is ignored.
pub fn maximal_empty_rectangles(
    bound: Bx,
    obstacles: &[Bx],
    quality: impl Fn(&Bx) -> f32,
    max_results: usize,
    min_quality: f32,
) -> Vec<Bx> {
    let budgets = (MAX_CANDIDATES, MAX_OBSTACLE_REFS);
    if measurable(bound, obstacles) {
        search_indexed(bound, obstacles, &quality, max_results, min_quality, budgets).0
    } else {
        search_by_scan(bound, obstacles, &quality, max_results, min_quality, budgets).0
    }
}

/// Whether every centre and every sum the indexed search takes is a finite
/// number: the bound's, and each obstacle's the search keeps.
fn measurable(bound: Bx, obstacles: &[Bx]) -> bool {
    let finite = |b: &Bx| {
        [b.x0, b.y0, b.x1, b.y1, b.x0 + b.x1, b.y0 + b.y1]
            .iter()
            .all(|v| v.is_finite())
    };
    finite(&bound) && obstacles.iter().filter(|o| kept(o, &bound)).all(finite)
}

/// Whether the search keeps `o` as an obstacle of `bound`.
fn kept(o: &Bx, bound: &Bx) -> bool {
    o.x0.is_finite()
        && o.x1.is_finite()
        && o.y0.is_finite()
        && o.y1.is_finite()
        && o.width() > 0.0
        && o.height() > 0.0
        && o.overlaps(bound)
}

/// A candidate's obstacles held as a list once they are few, as the scan
/// holds them: the obstacles overlapping its box among those there were when
/// its parent was examined, in ascending order.
const LISTED_AT_MOST: usize = 64;

/// A candidate of the indexed search: its box, its quality, and its
/// obstacles as a list when they are few ([`LISTED_AT_MOST`]), else none
/// (found through the index when it is examined).
struct IndexedCandidate {
    quality: f32,
    bx: Bx,
    listed: Option<Vec<u32>>,
}

impl PartialEq for IndexedCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.quality == other.quality
    }
}

impl Eq for IndexedCandidate {}

impl PartialOrd for IndexedCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for IndexedCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.quality.total_cmp(&other.quality)
    }
}

/// [`search_by_scan`] with the obstacles of a large candidate found through
/// an index of the page's obstacles, not a list of them.
///
/// The scan's list for a candidate is exactly the obstacles overlapping its
/// box among those there were when it is examined, in ascending order (the
/// page's, then the rectangles found since): the bound's list holds them all,
/// and a piece shares three sides with its parent, so the cut test that fills
/// its list is the overlap test. The index answers the same questions: the
/// obstacle nearest the box's centre (first of equals in that order) through
/// a tree of the obstacles' centres, and how many obstacles a piece holds
/// (its share of the budget) by counting the obstacles wholly to one side of
/// it. A piece holding few is given its list, and from then on is searched
/// as the scan searches it. The candidates, their order, the rectangles found
/// and the budgets spent are the scan's.
fn search_indexed(
    bound: Bx,
    obstacles: &[Bx],
    quality: &dyn Fn(&Bx) -> f32,
    max_results: usize,
    min_quality: f32,
    (max_candidates, max_refs): (usize, usize),
) -> (Vec<Bx>, usize, usize) {
    let obs: Vec<Bx> = obstacles
        .iter()
        .copied()
        .filter(|o| kept(o, &bound))
        .collect();
    let n = obs.len();
    // Built only for a bound holding more than a list's worth: a smaller one
    // is searched by lists from the start.
    let index = (n > LISTED_AT_MOST).then(|| ObstacleIndex::new(&obs));
    let mut found: Vec<Bx> = Vec::new();
    let mut heap = BinaryHeap::new();
    let q = quality(&bound);
    if q > 0.0 && q >= min_quality {
        let listed = (n <= LISTED_AT_MOST).then(|| (0..n as u32).collect());
        heap.push(IndexedCandidate {
            quality: q,
            bx: bound,
            listed,
        });
    }
    let mut examined = 0;
    let mut refs = n;
    let at = |i: u32, found: &[Bx]| -> Bx {
        let i = i as usize;
        if i < n {
            obs[i]
        } else {
            found[i - n]
        }
    };
    while let Some(c) = heap.pop() {
        if found.len() >= max_results || examined >= max_candidates || refs > max_refs {
            break;
        }
        examined += 1;
        crate::work::add(crate::work::Work::CoverCandidates, 1);
        let b = c.bx;
        // The candidate's obstacles: its list, with the rectangles found
        // since its parent was examined that overlap it; or, unlisted, every
        // obstacle overlapping it.
        let listed: Option<Vec<u32>> = c.listed.map(|mut list| {
            let from = list
                .iter()
                .rev()
                .find(|&&i| i as usize >= n)
                .map_or(n, |&i| i as usize + 1);
            for k in from.max(n)..n + found.len() {
                if found[k - n].overlaps(&b) {
                    list.push(k as u32);
                }
            }
            list
        });
        let pivot: Option<u32> = match &listed {
            Some(list) => {
                count_candidate_obstacles(list.len());
                let mut pivot: Option<(u32, f32)> = None;
                for &i in list {
                    count_obstacle_read();
                    let d = at(i, &found).centre_distance(&b);
                    if pivot.is_none_or(|(_, best)| d.total_cmp(&best) == Ordering::Less) {
                        pivot = Some((i, d));
                    }
                }
                pivot.map(|(i, _)| i)
            },
            None => {
                let index = index.as_ref().expect("an unlisted candidate has an index");
                #[cfg(test)]
                count_candidate_obstacles(
                    index.count_overlapping(&b) + found.iter().filter(|f| f.overlaps(&b)).count(),
                );
                let mut pivot = index.nearest_overlapping(&obs, &b);
                for (k, f) in found.iter().enumerate() {
                    if f.overlaps(&b) {
                        count_obstacle_read();
                        let d = f.centre_distance(&b);
                        if pivot.is_none_or(|(_, best)| d.total_cmp(&best) == Ordering::Less) {
                            pivot = Some(((n + k) as u32, d));
                        }
                    }
                }
                pivot.map(|(i, _)| i)
            },
        };
        let Some(pivot) = pivot else {
            found.push(b);
            continue;
        };
        let p = at(pivot, &found);
        let pieces = [
            Bx::new(b.x0, b.y0, p.x0.max(b.x0), b.y1),
            Bx::new(p.x1.min(b.x1), b.y0, b.x1, b.y1),
            Bx::new(b.x0, b.y0, b.x1, p.y0.max(b.y0)),
            Bx::new(b.x0, p.y1.min(b.y1), b.x1, b.y1),
        ];
        let kept_q: [Option<f32>; 4] = pieces.map(|piece| {
            if piece.width() <= 0.0 || piece.height() <= 0.0 {
                return None;
            }
            let q = quality(&piece);
            (q > 0.0 && q >= min_quality).then_some(q)
        });
        if kept_q.iter().all(Option::is_none) {
            continue;
        }
        // A listed candidate's pieces take their lists in one pass over its
        // list, as the scan splits it: every obstacle here overlaps `b`, and
        // each piece shares three of `b`'s sides, so an obstacle overlaps a
        // piece exactly when it reaches past the side the pivot cut.
        let mut piece_lists: [Vec<u32>; 4] = Default::default();
        if let Some(list) = &listed {
            let (cut_x0, cut_x1, cut_y0, cut_y1) =
                (pieces[0].x1, pieces[1].x0, pieces[2].y1, pieces[3].y0);
            let [left, right, below, above] = &mut piece_lists;
            for &i in list {
                count_obstacle_read();
                let o = at(i, &found);
                if kept_q[0].is_some() && o.x0 < cut_x0 {
                    left.push(i);
                }
                if kept_q[1].is_some() && cut_x1 < o.x1 {
                    right.push(i);
                }
                if kept_q[2].is_some() && o.y0 < cut_y0 {
                    below.push(i);
                }
                if kept_q[3].is_some() && cut_y1 < o.y1 {
                    above.push(i);
                }
            }
        }
        for (k, (piece, q)) in pieces.into_iter().zip(kept_q).enumerate() {
            let Some(q) = q else { continue };
            let child: Option<Vec<u32>> = match &listed {
                Some(_) => Some(std::mem::take(&mut piece_lists[k])),
                None => {
                    let index = index.as_ref().expect("an unlisted candidate has an index");
                    let held = index.count_overlapping(&piece)
                        + found.iter().filter(|f| f.overlaps(&piece)).count();
                    if held <= LISTED_AT_MOST {
                        let mut list = index.overlapping(&obs, &piece);
                        list.extend(
                            (0..found.len())
                                .filter(|&k| found[k].overlaps(&piece))
                                .map(|k| (n + k) as u32),
                        );
                        Some(list)
                    } else {
                        refs += held;
                        None
                    }
                },
            };
            if let Some(list) = &child {
                refs += list.len();
            }
            heap.push(IndexedCandidate {
                quality: q,
                bx: piece,
                listed: child,
            });
        }
    }
    (found, examined, refs)
}

/// The page's obstacles indexed for [`search_indexed`]: a tree of their
/// centres for the nearest one overlapping a box, and their sides sorted
/// for how many overlap it.
struct ObstacleIndex {
    /// Obstacle ids, ordered so each node of `nodes` holds a range of them.
    order: Vec<u32>,
    nodes: Vec<CentreNode>,
    x0: Vec<f32>,
    x1: Vec<f32>,
    y0: Vec<f32>,
    y1: Vec<f32>,
    /// (x0, y0), (x0, y1), (x1, y0) and (x1, y1) pairs, for the obstacles
    /// wholly to one side of a box on two axes.
    x0_y0: Dominance,
    x0_y1: Dominance,
    x1_y0: Dominance,
    x1_y1: Dominance,
}

/// A node of the centre tree: a range of `order`, its centres' bounds, its
/// obstacles' union box and its least id.
struct CentreNode {
    range: std::ops::Range<usize>,
    children: Option<(usize, usize)>,
    cx: (f32, f32),
    cy: (f32, f32),
    union: Bx,
    min_id: u32,
}

/// A leaf of the centre tree holds at most this many obstacles.
const CENTRE_LEAF: usize = 8;

impl ObstacleIndex {
    fn new(obs: &[Bx]) -> Self {
        let centres: Vec<(f32, f32)> = obs
            .iter()
            .map(|o| ((o.x0 + o.x1) * 0.5, (o.y0 + o.y1) * 0.5))
            .collect();
        let mut order: Vec<u32> = (0..obs.len() as u32).collect();
        let mut nodes = Vec::new();
        if !obs.is_empty() {
            Self::build(&mut nodes, &mut order, 0..obs.len(), obs, &centres, 0);
        }
        let sorted = |f: &dyn Fn(&Bx) -> f32| {
            let mut v: Vec<f32> = obs.iter().map(f).collect();
            v.sort_by(f32::total_cmp);
            v
        };
        Self {
            x0: sorted(&|o| o.x0),
            x1: sorted(&|o| o.x1),
            y0: sorted(&|o| o.y0),
            y1: sorted(&|o| o.y1),
            x0_y0: Dominance::new(obs.iter().map(|o| (o.x0, o.y0))),
            x0_y1: Dominance::new(obs.iter().map(|o| (o.x0, o.y1))),
            x1_y0: Dominance::new(obs.iter().map(|o| (o.x1, o.y0))),
            x1_y1: Dominance::new(obs.iter().map(|o| (o.x1, o.y1))),
            order,
            nodes,
        }
    }

    fn build(
        nodes: &mut Vec<CentreNode>,
        order: &mut [u32],
        range: std::ops::Range<usize>,
        obs: &[Bx],
        centres: &[(f32, f32)],
        depth: usize,
    ) -> usize {
        let ids = &order[range.clone()];
        let fold = |f: &dyn Fn(u32) -> f32| {
            ids.iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &i| {
                    let v = f(i);
                    (lo.min(v), hi.max(v))
                })
        };
        let cx = fold(&|i| centres[i as usize].0);
        let cy = fold(&|i| centres[i as usize].1);
        let union = ids.iter().fold(
            Bx {
                x0: f32::INFINITY,
                y0: f32::INFINITY,
                x1: f32::NEG_INFINITY,
                y1: f32::NEG_INFINITY,
            },
            |u, &i| {
                let o = obs[i as usize];
                Bx {
                    x0: u.x0.min(o.x0),
                    y0: u.y0.min(o.y0),
                    x1: u.x1.max(o.x1),
                    y1: u.y1.max(o.y1),
                }
            },
        );
        let min_id = ids.iter().copied().min().unwrap_or(u32::MAX);
        let at = nodes.len();
        nodes.push(CentreNode {
            range: range.clone(),
            children: None,
            cx,
            cy,
            union,
            min_id,
        });
        if range.len() > CENTRE_LEAF {
            let by_x = depth.is_multiple_of(2);
            let key = |i: &u32| {
                let c = centres[*i as usize];
                if by_x {
                    c.0
                } else {
                    c.1
                }
            };
            order[range.clone()].sort_by(|a, b| key(a).total_cmp(&key(b)).then(a.cmp(b)));
            let mid = range.start + range.len() / 2;
            let left = Self::build(nodes, order, range.start..mid, obs, centres, depth + 1);
            let right = Self::build(nodes, order, mid..range.end, obs, centres, depth + 1);
            nodes[at].children = Some((left, right));
        }
        at
    }

    /// The obstacle overlapping `b` whose centre is nearest `b`'s, by the
    /// distance [`Bx::centre_distance`] takes, the least id of equals: the
    /// pivot a scan of the obstacles in ascending order picks. With its
    /// distance.
    fn nearest_overlapping(&self, obs: &[Bx], b: &Bx) -> Option<(u32, f32)> {
        if self.nodes.is_empty() {
            return None;
        }
        let (bx, by) = ((b.x0 + b.x1) * 0.5, (b.y0 + b.y1) * 0.5);
        // No centre in a node is nearer than this: each term is the gap to
        // the node's range of centres, and rounding keeps the order of the
        // differences it rounds.
        let bound_of = |n: &CentreNode| {
            let gap = |v: f32, (lo, hi): (f32, f32)| {
                if v < lo {
                    lo - v
                } else if v > hi {
                    v - hi
                } else {
                    0.0
                }
            };
            gap(bx, n.cx) + gap(by, n.cy)
        };
        let mut best: Option<(u32, f32)> = None;
        let better = |d: f32, i: u32, best: Option<(u32, f32)>| {
            best.is_none_or(|(bi, bd)| match d.total_cmp(&bd) {
                Ordering::Less => true,
                Ordering::Equal => i < bi,
                Ordering::Greater => false,
            })
        };
        let mut stack = vec![0usize];
        while let Some(at) = stack.pop() {
            let node = &self.nodes[at];
            if !node.union.overlaps(b) {
                continue;
            }
            let lb = bound_of(node);
            if let Some((bi, bd)) = best {
                if lb.total_cmp(&bd) == Ordering::Greater
                    || (lb.total_cmp(&bd) == Ordering::Equal && node.min_id > bi)
                {
                    continue;
                }
            }
            match node.children {
                Some((l, r)) => {
                    // The nearer child last, so it is searched first.
                    let (dl, dr) = (bound_of(&self.nodes[l]), bound_of(&self.nodes[r]));
                    if dl.total_cmp(&dr) == Ordering::Greater {
                        stack.push(l);
                        stack.push(r);
                    } else {
                        stack.push(r);
                        stack.push(l);
                    }
                },
                None => {
                    for &i in &self.order[node.range.clone()] {
                        count_obstacle_read();
                        let o = &obs[i as usize];
                        if o.overlaps(b) {
                            let d = o.centre_distance(b);
                            if better(d, i, best) {
                                best = Some((i, d));
                            }
                        }
                    }
                },
            }
        }
        best
    }

    /// How many obstacles overlap `q`, a box of positive width and height:
    /// all, less those wholly to one side of it. An obstacle wholly left of
    /// it is not wholly right of it (both have width), nor above and below.
    fn count_overlapping(&self, q: &Bx) -> usize {
        let n = self.x0.len();
        let at_least = |v: &[f32], t: f32| v.len() - v.partition_point(|&x| x < t);
        let at_most = |v: &[f32], t: f32| v.partition_point(|&x| x <= t);
        let right = at_least(&self.x0, q.x1);
        let left = at_most(&self.x1, q.x0);
        let above = at_least(&self.y0, q.y1);
        let below = at_most(&self.y1, q.y0);
        let right_above = self.x0_y0.count(q.x1, true, q.y1, true);
        let right_below = self.x0_y1.count(q.x1, true, q.y0, false);
        let left_above = self.x1_y0.count(q.x0, false, q.y1, true);
        let left_below = self.x1_y1.count(q.x0, false, q.y0, false);
        crate::work::add(crate::work::Work::CoverObstacleReads, 1);
        n - (right + left + above + below - right_above - right_below - left_above - left_below)
    }

    /// The obstacles overlapping `q`, in ascending order.
    fn overlapping(&self, obs: &[Bx], q: &Bx) -> Vec<u32> {
        let mut out = Vec::new();
        if self.nodes.is_empty() {
            return out;
        }
        let mut stack = vec![0usize];
        while let Some(at) = stack.pop() {
            let node = &self.nodes[at];
            if !node.union.overlaps(q) {
                continue;
            }
            match node.children {
                Some((l, r)) => {
                    stack.push(l);
                    stack.push(r);
                },
                None => {
                    for &i in &self.order[node.range.clone()] {
                        count_obstacle_read();
                        if obs[i as usize].overlaps(q) {
                            out.push(i);
                        }
                    }
                },
            }
        }
        out.sort_unstable();
        out
    }
}

/// Points sorted by their first coordinate, each run of a segment tree over
/// them holding its points' second coordinates sorted: how many points have
/// a first coordinate at least (or at most) one value and a second at least
/// (or at most) another, in O(log² n).
struct Dominance {
    first: Vec<f32>,
    /// `tree[k]`: the second coordinates under node `k`, sorted; node 1 is
    /// the root, node `k`'s children `2k` and `2k + 1`, leaves from `size`.
    tree: Vec<Vec<f32>>,
    size: usize,
}

impl Dominance {
    fn new(points: impl Iterator<Item = (f32, f32)>) -> Self {
        let mut pts: Vec<(f32, f32)> = points.collect();
        pts.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let size = pts.len().next_power_of_two().max(1);
        let mut tree = vec![Vec::new(); 2 * size];
        for (k, p) in pts.iter().enumerate() {
            tree[size + k].push(p.1);
        }
        for k in (1..size).rev() {
            let mut merged: Vec<f32> = tree[2 * k]
                .iter()
                .chain(&tree[2 * k + 1])
                .copied()
                .collect();
            merged.sort_by(f32::total_cmp);
            tree[k] = merged;
        }
        Self {
            first: pts.into_iter().map(|p| p.0).collect(),
            tree,
            size,
        }
    }

    /// The points whose first coordinate is at least `a` (`a_ge`) or at most
    /// `a`, and whose second is at least `b` (`b_ge`) or at most `b`.
    fn count(&self, a: f32, a_ge: bool, b: f32, b_ge: bool) -> usize {
        let (lo, hi) = if a_ge {
            (self.first.partition_point(|&x| x < a), self.first.len())
        } else {
            (0, self.first.partition_point(|&x| x <= a))
        };
        let in_node = |v: &Vec<f32>| {
            if b_ge {
                v.len() - v.partition_point(|&y| y < b)
            } else {
                v.partition_point(|&y| y <= b)
            }
        };
        let (mut l, mut r, mut n) = (lo + self.size, hi + self.size, 0);
        while l < r {
            if l & 1 == 1 {
                n += in_node(&self.tree[l]);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                n += in_node(&self.tree[r]);
            }
            l /= 2;
            r /= 2;
        }
        n
    }
}

/// How wide, in em of the page's text, an empty rectangle must be to
/// separate columns: wider than any word space a justified line stretches
/// to.
pub(crate) const SEPARATOR_MIN_EM: f32 = 1.0;

/// How many line pitches tall an empty rectangle must be to separate
/// columns: taller than a river of word spaces that happen to line up in a
/// few lines of justified text.
pub(crate) const SEPARATOR_MIN_LINES: f32 = 4.0;

/// How many separators a page is searched for: more than the gutters of any
/// page of columns and tables.
const MAX_SEPARATORS: usize = 64;

/// How many text boxes a page may hold for its separators to be searched:
/// a dense page of small type sets a few thousand runs.
const MAX_SEPARATOR_BOXES: usize = 6_000;

/// How many drawn rules and figures bound the separators: more than any
/// page of sections and figures draws; a page that draws a hatching of
/// thousands is bounded by its first.
pub(crate) const MAX_DRAWN_OBSTACLES: usize = 1_000;

/// Whether [`column_separators`] could find anything among these boxes,
/// whatever is drawn. `false` is exact: it finds nothing, so what the page
/// paints need not be worked out. `true` says only that it must look.
///
/// A separator is empty of text, at least the minimum wide and tall, with a
/// box ending to its left and one starting to its right alongside it, and
/// what is drawn only cuts the empty space smaller. So on a grid of half the
/// minimum width by a quarter of the minimum height, a separator covers a
/// whole column of cells over at least three whole rows, none of them touched
/// by text; and the boxes that stand beside it end left of that column and
/// start right of it, in those rows or next to them.
pub(crate) fn could_have_separators(boxes: &[(Bx, f32)]) -> bool {
    // Coordinates where a hundredth of a point is still far above the float
    // rounding of the arithmetic below; the search decides any others.
    const MEASURABLE: f32 = 20_000.0;
    // A slack larger than that rounding, and smaller than anything that
    // matters: boxes meeting a cell's edge do not touch the cell.
    const SLACK: f32 = 0.01;
    const MAX_COVER_CELLS: usize = 4_000_000;
    // The cells marked for all boxes together: boxes may overlap, so this is
    // not bounded by the grid. Past it, the bounded search decides.
    const MAX_CELL_WRITES: usize = 16_000_000;
    let text: Vec<(Bx, f32)> = boxes
        .iter()
        .copied()
        .filter(|(b, size)| b.width() > 0.0 && b.height() > 0.0 && size.is_finite() && *size > 0.0)
        .collect();
    if text.len() < 8 || text.len() > MAX_SEPARATOR_BOXES {
        return false;
    }
    let measurable = |v: f32| v.abs() < MEASURABLE;
    if !text
        .iter()
        .all(|(b, _)| measurable(b.x0) && measurable(b.x1) && measurable(b.y0) && measurable(b.y1))
    {
        return true;
    }
    let mut sizes: Vec<f32> = text.iter().map(|(_, s)| *s).collect();
    sizes.sort_by(f32::total_cmp);
    let em = sizes[sizes.len() / 2];
    let (min_w, min_h) = (SEPARATOR_MIN_EM * em, SEPARATOR_MIN_LINES * em * 1.2);
    let (cell_w, cell_h) = (min_w * 0.5, min_h * 0.25);
    let bound = text.iter().fold(text[0].0, |a, (b, _)| Bx {
        x0: a.x0.min(b.x0),
        y0: a.y0.min(b.y0),
        x1: a.x1.max(b.x1),
        y1: a.y1.max(b.y1),
    });
    let columns = ((bound.width() / cell_w).ceil() as usize).saturating_add(1);
    let rows = ((bound.height() / cell_h).ceil() as usize).saturating_add(1);
    if columns.saturating_mul(rows) > MAX_COVER_CELLS {
        return true;
    }
    let column_of = |x: f32| (((x - bound.x0) / cell_w).max(0.0) as usize).min(columns - 1);
    let row_of = |y: f32| (((y - bound.y0) / cell_h).max(0.0) as usize).min(rows - 1);
    let mut touched = vec![false; columns * rows];
    // Per row, the furthest left any box there ends, and the furthest right
    // any box there starts.
    let mut first_end = vec![f32::INFINITY; rows];
    let mut last_start = vec![f32::NEG_INFINITY; rows];
    let mut writes = 0usize;
    for (b, _) in &text {
        writes = writes.saturating_add(row_of(b.y1 + SLACK) - row_of(b.y0 - SLACK) + 1);
        if writes > MAX_CELL_WRITES {
            return true;
        }
        for row in row_of(b.y0 - SLACK)..=row_of(b.y1 + SLACK) {
            first_end[row] = first_end[row].min(b.x1);
            last_start[row] = last_start[row].max(b.x0);
        }
        if b.width() > 2.0 * SLACK && b.height() > 2.0 * SLACK {
            let across = column_of(b.x1 - SLACK) - column_of(b.x0 + SLACK) + 1;
            let down = row_of(b.y1 - SLACK) - row_of(b.y0 + SLACK) + 1;
            writes = writes.saturating_add(across.saturating_mul(down));
            if writes > MAX_CELL_WRITES {
                return true;
            }
            for row in row_of(b.y0 + SLACK)..=row_of(b.y1 - SLACK) {
                let cells = row * columns;
                touched[cells + column_of(b.x0 + SLACK)..=cells + column_of(b.x1 - SLACK)]
                    .fill(true);
            }
        }
    }
    for column in 0..columns {
        let left = bound.x0 + column as f32 * cell_w + 2.0 * SLACK;
        let right = bound.x0 + (column + 1) as f32 * cell_w - 2.0 * SLACK;
        let mut row = 0;
        while row < rows {
            if touched[row * columns + column] {
                row += 1;
                continue;
            }
            let start = row;
            while row < rows && !touched[row * columns + column] {
                row += 1;
            }
            if row - start >= 3 {
                let beside = start.saturating_sub(2)..(row + 2).min(rows);
                if first_end[beside.clone()].iter().any(|&end| end <= left)
                    && last_start[beside].iter().any(|&start| start >= right)
                {
                    return true;
                }
            }
        }
    }
    false
}

/// The separators of a page of text boxes (`(box, font size)`): maximal empty
/// rectangles at least [`SEPARATOR_MIN_EM`] wide and [`SEPARATOR_MIN_LINES`]
/// line pitches tall, with text on both sides along their height — the
/// space between two columns, a sidebar and its body, or two columns of a
/// table, wherever on the page it runs. Measured in the em of the page's
/// text, the same in every script. A page of horizontal text only: vertical
/// runs are passed over.
///
/// `drawn` are what else the page paints that whitespace cannot run through:
/// its rules across the measure and its figures. A rule drawn between two
/// sections of a page closes the gutter that runs past it, as the text does.
/// They bound the separators, but text alone must stand beside one.
pub(crate) fn column_separators(boxes: &[(Bx, f32)], drawn: &[Bx]) -> Vec<Bx> {
    let text: Vec<(Bx, f32)> = boxes
        .iter()
        .copied()
        .filter(|(b, size)| b.width() > 0.0 && b.height() > 0.0 && size.is_finite() && *size > 0.0)
        .collect();
    // A page of more boxes than any page of text sets is searched for none:
    // the page-wide corridors still separate its columns, and the cover's
    // work stays bounded.
    if text.len() < 8 || text.len() > MAX_SEPARATOR_BOXES {
        return Vec::new();
    }
    let mut sizes: Vec<f32> = text.iter().map(|(_, s)| *s).collect();
    sizes.sort_by(f32::total_cmp);
    let em = sizes[sizes.len() / 2];
    // A line pitch: text set solid plus the usual leading.
    let pitch = em * 1.2;
    let bound = text.iter().fold(text[0].0, |a, (b, _)| Bx {
        x0: a.x0.min(b.x0),
        y0: a.y0.min(b.y0),
        x1: a.x1.max(b.x1),
        y1: a.y1.max(b.y1),
    });
    let obstacles: Vec<Bx> = text.iter().map(|(b, _)| *b).collect();
    // A rule is a line: a point of thickness keeps it an obstacle.
    let painted: Vec<Bx> = obstacles
        .iter()
        .copied()
        .chain(
            drawn
                .iter()
                .take(MAX_DRAWN_OBSTACLES)
                .map(|d| Bx::new(d.x0, d.y0.min(d.y1 - 1.0), d.x1, d.y1.max(d.y0 + 1.0))),
        )
        .collect();
    let (min_w, min_h) = (SEPARATOR_MIN_EM * em, SEPARATOR_MIN_LINES * pitch);
    let tall = |b: &Bx| if b.width() >= min_w { b.height() } else { 0.0 };
    let found = maximal_empty_rectangles(bound, &painted, tall, MAX_SEPARATORS, min_h);
    // Text on both sides: a box ending within an em and a half of the
    // separator's left edge and one starting as near its right edge, both
    // alongside it.
    let reach = 1.5 * em;
    let alongside = |b: &Bx, s: &Bx| b.y0 < s.y1 && s.y0 < b.y1;
    found
        .into_iter()
        .filter(|s| {
            obstacles
                .iter()
                .any(|b| alongside(b, s) && b.x1 <= s.x0 + 0.01 && b.x1 >= s.x0 - reach)
                && obstacles
                    .iter()
                    .any(|b| alongside(b, s) && b.x0 >= s.x1 - 0.01 && b.x0 <= s.x1 + reach)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The indexed search finds what the scan finds, examines as many
    /// candidates and spends as much of the budget: random pages of boxes on
    /// a grid of whole points (so distances tie), from a few to hundreds of
    /// boxes, with budgets small enough that each cut-off is reached.
    #[test]
    fn test_the_indexed_search_is_the_scan() {
        let mut state = 41u64;
        let mut r = |m: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % m
        };
        let area = |b: &Bx| b.width() * b.height();
        let tall = |b: &Bx| if b.width() >= 4.0 { b.height() } else { 0.0 };
        for page in 0..300 {
            let count = match r(3) {
                0 => 1 + r(40),
                1 => 60 + r(80),
                _ => 150 + r(400),
            } as usize;
            let bound = Bx::new(0.0, 0.0, 200.0 + r(400) as f32, 200.0 + r(600) as f32);
            let obstacles: Vec<Bx> = (0..count)
                .map(|_| {
                    let (x, y) = (r(600) as f32 - 50.0, r(800) as f32 - 50.0);
                    Bx::new(x, y, x + 1.0 + r(40) as f32, y + 1.0 + r(12) as f32)
                })
                .collect();
            let budgets = (20 + r(3_000) as usize, 50 + r(40_000) as usize);
            let results = 1 + r(64) as usize;
            let qualities: [(&str, &dyn Fn(&Bx) -> f32); 2] = [("area", &area), ("tall", &tall)];
            for (name, q) in qualities {
                let scan = search_by_scan(bound, &obstacles, q, results, 0.0, budgets);
                let indexed = search_indexed(bound, &obstacles, q, results, 0.0, budgets);
                assert_eq!(
                    indexed, scan,
                    "page {page} ({name}, {count} boxes, budgets {budgets:?})"
                );
            }
        }
    }

    /// A small repeatable random sequence for the property below.
    fn next(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 40) as f32) / ((1u64 << 24) as f32)
    }

    /// What the text alone rules out, nothing drawn can bring back: whenever
    /// the cheap test says no separator can stand, the full search finds none,
    /// whatever else the page draws. Pages of lines, of columns and of scattered
    /// boxes, in several sizes of type.
    #[test]
    fn test_a_page_ruled_out_by_its_text_has_no_separators_whatever_is_drawn() {
        let mut state = 7u64;
        let (mut ruled_out, mut found) = (0, 0);
        for page in 0..3000 {
            let em = 6.0 + next(&mut state) * 10.0;
            let lines = 8 + (next(&mut state) * 50.0) as usize;
            let mut boxes = Vec::new();
            for line in 0..lines {
                let y = 700.0 - line as f32 * em * 1.2;
                let pieces: &[(f32, f32)] = match page % 4 {
                    0 => &[(72.0, 540.0)],
                    1 => &[(72.0, 290.0), (310.0, 540.0)],
                    2 => &[(72.0, 150.0), (170.0, 540.0)],
                    _ => &[(72.0, 72.0 + 468.0 * 0.5)],
                };
                for &(x0, x1) in pieces {
                    let jitter = next(&mut state);
                    let right = if page % 4 == 3 {
                        x0 + (x1 - x0) * jitter.max(0.1)
                    } else {
                        x1 - jitter * 40.0
                    };
                    boxes.push((Bx::new(x0, y, right, y + em), em));
                }
            }
            // Some boxes on the grid's own lines, below the origin and thin.
            if page % 5 == 0 {
                let (w, h) = (em * 0.5, em * 1.2);
                let offset = -300.0 * next(&mut state);
                for b in &mut boxes {
                    let x0 = (b.0.x0 / w).round() * w + offset;
                    let y0 = (b.0.y0 / h).round() * h + offset;
                    let thin = if next(&mut state) < 0.1 {
                        0.015
                    } else {
                        b.0.width()
                    };
                    b.0 = Bx::new(x0, y0, x0 + thin, y0 + b.0.height());
                }
            }
            let drawn: Vec<Bx> = (0..(next(&mut state) * 6.0) as usize)
                .map(|_| {
                    let (x, y) = (next(&mut state) * 500.0, next(&mut state) * 700.0);
                    Bx::new(x, y, x + next(&mut state) * 300.0, y + next(&mut state) * 40.0)
                })
                .collect();
            let separators = column_separators(&boxes, &drawn);
            if !could_have_separators(&boxes) {
                ruled_out += 1;
                assert!(separators.is_empty(), "page {page} ruled out, found {separators:?}");
            }
            found += usize::from(!separators.is_empty());
        }
        assert!(ruled_out > 500, "the test ruled out only {ruled_out} pages");
        assert!(found > 500, "the search found separators on only {found} pages");
    }

    /// Lines of one column have no separator, and that takes no search.
    #[test]
    fn test_lines_of_one_column_are_ruled_out_by_their_text() {
        let boxes: Vec<(Bx, f32)> = (0..30)
            .map(|i| (Bx::new(72.0, 700.0 - i as f32 * 12.0, 500.0, 710.0 - i as f32 * 12.0), 10.0))
            .collect();
        assert!(!could_have_separators(&boxes));
    }

    /// Thousands of boxes over one another would mark the same cells again and
    /// again: past a bound, the test leaves it to the search, whose own work is
    /// bounded. Every cell is touched, so a test that ran on would say no.
    #[test]
    fn test_many_large_overlapping_boxes_are_left_to_the_search() {
        let boxes = vec![(Bx::new(0.0, 0.0, 1_000.0, 1_000.0), 10.0); 6_000];
        assert!(could_have_separators(&boxes));
    }

    /// So are boxes too thin to mark a cell, which still take work per row.
    #[test]
    fn test_many_tall_thin_boxes_are_left_to_the_search() {
        let boxes = vec![(Bx::new(100.0, -15_000.0, 100.01, 15_000.0), 0.02); 6_000];
        assert!(could_have_separators(&boxes));
    }

    /// Positions too large to measure to a hundredth of a point are left to
    /// the search too.
    #[test]
    fn test_boxes_too_far_out_to_measure_are_left_to_the_search() {
        let boxes: Vec<(Bx, f32)> = (0..30)
            .map(|i| {
                let y = 700.0 - i as f32 * 12.0;
                (Bx::new(50_000.0, y, 50_400.0, y + 10.0), 10.0)
            })
            .collect();
        assert!(could_have_separators(&boxes));
    }

    /// Two columns can have one.
    #[test]
    fn test_two_columns_are_not_ruled_out_by_their_text() {
        let boxes: Vec<(Bx, f32)> = (0..60)
            .map(|i| {
                let x = if i % 2 == 0 { 72.0 } else { 320.0 };
                let y = 700.0 - (i / 2) as f32 * 12.0;
                (Bx::new(x, y, x + 200.0, y + 10.0), 10.0)
            })
            .collect();
        assert!(could_have_separators(&boxes));
        assert!(!column_separators(&boxes, &[]).is_empty());
    }

    /// A candidate of the reference search, holding its own list of obstacles.
    struct Open {
        quality: f32,
        bx: Bx,
        obstacles: Vec<usize>,
        seen: usize,
    }

    impl PartialEq for Open {
        fn eq(&self, other: &Self) -> bool {
            self.quality == other.quality
        }
    }

    impl Eq for Open {}

    impl PartialOrd for Open {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    impl Ord for Open {
        fn cmp(&self, other: &Self) -> Ordering {
            self.quality.total_cmp(&other.quality)
        }
    }

    /// The search as it was written before its lists were cut down in place:
    /// the reference the faster one must agree with exactly.
    fn maximal_empty_rectangles_by_draining(
        bound: Bx,
        obstacles: &[Bx],
        quality: impl Fn(&Bx) -> f32,
        max_results: usize,
        min_quality: f32,
    ) -> Vec<Bx> {
        let mut obs: Vec<Bx> = obstacles
            .iter()
            .copied()
            .filter(|o| {
                o.x0.is_finite()
                    && o.x1.is_finite()
                    && o.y0.is_finite()
                    && o.y1.is_finite()
                    && o.width() > 0.0
                    && o.height() > 0.0
                    && o.overlaps(&bound)
            })
            .collect();
        let mut found: Vec<Bx> = Vec::new();
        let mut heap = BinaryHeap::new();
        let q = quality(&bound);
        if q > 0.0 && q >= min_quality {
            heap.push(Open {
                quality: q,
                bx: bound,
                obstacles: (0..obs.len()).collect(),
                seen: 0,
            });
        }
        let mut examined = 0;
        let mut refs = obs.len();
        while let Some(c) = heap.pop() {
            if found.len() >= max_results || examined >= MAX_CANDIDATES || refs > MAX_OBSTACLE_REFS
            {
                break;
            }
            examined += 1;
            // Pivot on the obstacle nearest the centre: splitting around it
            // makes the four pieces as even as the obstacles allow.
            let inside: Vec<usize> = c
                .obstacles
                .iter()
                .copied()
                .filter(|&i| obs[i].overlaps(&c.bx))
                .collect();
            let Some(&pivot) = inside.iter().min_by(|&&a, &&b| {
                obs[a]
                    .centre_distance(&c.bx)
                    .total_cmp(&obs[b].centre_distance(&c.bx))
            }) else {
                // Nothing inside: a maximal empty rectangle. It becomes an
                // obstacle to every later candidate.
                found.push(c.bx);
                obs.push(c.bx);
                let id = obs.len() - 1;
                let rest: Vec<Open> = heap.drain().collect();
                for mut r in rest {
                    if r.bx.overlaps(&c.bx) {
                        r.obstacles.push(id);
                    }
                    heap.push(r);
                }
                continue;
            };
            let p = obs[pivot];
            let b = c.bx;
            for piece in [
                Bx::new(b.x0, b.y0, p.x0.max(b.x0), b.y1),
                Bx::new(p.x1.min(b.x1), b.y0, b.x1, b.y1),
                Bx::new(b.x0, b.y0, b.x1, p.y0.max(b.y0)),
                Bx::new(b.x0, p.y1.min(b.y1), b.x1, b.y1),
            ] {
                if piece.width() <= 0.0 || piece.height() <= 0.0 {
                    continue;
                }
                let q = quality(&piece);
                if q <= 0.0 || q < min_quality {
                    continue;
                }
                let obstacles: Vec<usize> = inside
                    .iter()
                    .copied()
                    .filter(|&i| obs[i].overlaps(&piece))
                    .collect();
                refs += obstacles.len();
                heap.push(Open {
                    quality: q,
                    bx: piece,
                    obstacles,
                    seen: 0,
                });
            }
        }
        found
    }

    #[test]
    fn test_the_search_finds_what_the_draining_search_finds() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for round in 0..2000 {
            // Integer coordinates, so that qualities and distances tie.
            let n = 1 + next(40) as usize;
            let obstacles: Vec<Bx> = (0..n)
                .map(|_| {
                    let (x, y) = (next(30) as f32 * 10.0, next(30) as f32 * 10.0);
                    Bx::new(x, y, x + 5.0 + next(8) as f32 * 10.0, y + 5.0 + next(4) as f32 * 10.0)
                })
                .collect();
            let bound = Bx::new(0.0, 0.0, 300.0, 300.0);
            let min_w = 10.0 + next(3) as f32 * 10.0;
            let tall = move |b: &Bx| if b.width() >= min_w { b.height() } else { 0.0 };
            let max_results = 1 + next(12) as usize;
            let min_quality = next(4) as f32 * 20.0;
            assert_eq!(
                maximal_empty_rectangles(bound, &obstacles, tall, max_results, min_quality),
                maximal_empty_rectangles_by_draining(
                    bound,
                    &obstacles,
                    tall,
                    max_results,
                    min_quality
                ),
                "round {round}"
            );
        }
    }

    /// The search reads each obstacle of a candidate twice: once to pick
    /// the pivot, once to give it to the pieces that it reaches into. A page
    /// of three columns of lines.
    #[test]
    fn test_the_search_reads_a_candidates_obstacles_twice() {
        let mut obstacles = Vec::new();
        for k in 0..60 {
            let y = 700.0 - 12.0 * k as f32;
            for x in [72.0, 230.0, 388.0] {
                obstacles.push(Bx::new(x, y, x + 140.0, y + 10.0));
            }
        }
        let bound = Bx::new(72.0, 0.0, 528.0, 710.0);
        let tall = |b: &Bx| if b.width() >= 10.0 { b.height() } else { 0.0 };
        OBSTACLE_READS.with(|n| n.set(0));
        CANDIDATE_OBSTACLES.with(|n| n.set(0));
        let found = maximal_empty_rectangles(bound, &obstacles, tall, 64, 48.0);
        assert!(found.len() >= 2, "{found:?}");
        let (reads, held) =
            (OBSTACLE_READS.with(|n| n.get()), CANDIDATE_OBSTACLES.with(|n| n.get()));
        assert!(held > 0);
        assert!(reads <= 2 * held, "{reads} reads of {held} obstacles held");
    }

    /// Two columns of lines with a gutter between them: the tallest empty
    /// rectangle at least a gutter wide is the gutter, running the height of
    /// the columns.
    #[test]
    fn test_the_gutter_of_two_columns_is_found() {
        let mut obstacles = Vec::new();
        for k in 0..20 {
            let y = 700.0 - 12.0 * k as f32;
            obstacles.push(Bx::new(72.0, y, 290.0, y + 10.0));
            obstacles.push(Bx::new(310.0, y, 530.0, y + 10.0));
        }
        let bound = Bx::new(72.0, 472.0, 530.0, 710.0);
        let tall = |b: &Bx| if b.width() >= 12.0 { b.height() } else { 0.0 };
        let found = maximal_empty_rectangles(bound, &obstacles, tall, 1, 0.0);
        assert_eq!(found.len(), 1);
        let g = found[0];
        assert!((g.x0 - 290.0).abs() < 0.01 && (g.x1 - 310.0).abs() < 0.01, "{g:?}");
        assert!(g.height() > 230.0, "{g:?}");
    }

    /// A rule drawn across a gutter closes it: the separators beside two
    /// sections stop at the rule, where without it one runs past.
    #[test]
    fn test_a_rule_across_the_gutter_ends_its_separators() {
        let mut boxes = Vec::new();
        for k in 0..20 {
            let y = 700.0 - 12.0 * k as f32;
            boxes.push((Bx::new(72.0, y, 290.0, y + 10.0), 10.0));
            boxes.push((Bx::new(310.0, y, 530.0, y + 10.0), 10.0));
        }
        let rule = Bx::new(72.0, 586.0, 530.0, 586.0);
        let open = column_separators(&boxes, &[]);
        assert!(open.iter().any(|g| g.y0 < 586.0 && g.y1 > 586.0), "{open:?}");
        let closed = column_separators(&boxes, &[rule]);
        assert!(
            !closed.is_empty() && closed.iter().all(|g| g.y0 >= 586.0 || g.y1 <= 586.0),
            "{closed:?}"
        );
    }

    /// No rectangle reported overlaps an obstacle or another reported
    /// rectangle.
    #[test]
    fn test_no_found_rectangle_overlaps_text_or_another() {
        let mut obstacles = Vec::new();
        for k in 0..30 {
            let x = 50.0 + (k * 37 % 400) as f32;
            let y = 100.0 + (k * 53 % 500) as f32;
            obstacles.push(Bx::new(x, y, x + 40.0, y + 10.0));
        }
        let bound = Bx::new(0.0, 0.0, 600.0, 700.0);
        let area = |b: &Bx| b.width() * b.height();
        let found = maximal_empty_rectangles(bound, &obstacles, area, 25, 0.0);
        assert!(!found.is_empty());
        for (i, a) in found.iter().enumerate() {
            assert!(obstacles.iter().all(|o| !a.overlaps(o)), "{a:?} covers text");
            for b in &found[i + 1..] {
                assert!(!a.overlaps(b), "{a:?} and {b:?} overlap");
            }
        }
        // Best first.
        assert!(found.windows(2).all(|w| area(&w[0]) >= area(&w[1])));
    }

    /// A page built to make every split a new candidate — a grid of tiny
    /// boxes — returns in bounded time with what the budget allowed, and no
    /// result overlaps a box.
    #[test]
    fn test_a_shattered_page_stays_bounded() {
        let mut obstacles = Vec::new();
        for i in 0..120 {
            for j in 0..120 {
                let (x, y) = (i as f32 * 5.0, j as f32 * 5.0);
                obstacles.push(Bx::new(x, y, x + 2.0, y + 2.0));
            }
        }
        let bound = Bx::new(0.0, 0.0, 600.0, 600.0);
        let start = crate::test_clock::thread_cpu();
        let found =
            maximal_empty_rectangles(bound, &obstacles, |b| b.width() * b.height(), 64, 0.0);
        assert!(
            crate::test_clock::thread_cpu().saturating_sub(start)
                < std::time::Duration::from_secs(20),
            "bounded"
        );
        for f in &found {
            assert!(obstacles.iter().all(|o| !f.overlaps(o)));
        }
        let boxes: Vec<(Bx, f32)> = obstacles.iter().map(|b| (*b, 2.0)).collect();
        assert!(column_separators(&boxes, &[]).is_empty(), "past the box cap no search runs");
    }

    /// A page with no text is one empty rectangle; degenerate and
    /// non-finite boxes are not obstacles.
    #[test]
    fn test_an_empty_page_is_one_rectangle() {
        let bound = Bx::new(0.0, 0.0, 100.0, 100.0);
        let junk = [
            Bx::new(10.0, 10.0, 10.0, 50.0),
            Bx::new(f32::NAN, 0.0, 5.0, 5.0),
        ];
        let area = |b: &Bx| b.width() * b.height();
        assert_eq!(maximal_empty_rectangles(bound, &junk, area, 5, 0.0), vec![bound]);
    }
}
