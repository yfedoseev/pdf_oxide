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

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::num::NonZeroU32;
use std::ops::Range;
use std::rc::Rc;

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

/// A box's obstacles are held as a list once there are this few of them, as
/// the scan holds them; the obstacles of a box with more are found through
/// the index when it is examined.
const LISTED_AT_MOST: usize = 64;

/// A candidate of the indexed search: its quality and its box's place among
/// the search's boxes.
struct IndexedCandidate {
    quality: f32,
    region: u32,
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

/// A box the indexed search has come to, once for all the candidates that
/// have it: cutting off the left and then the top of a box leaves the same
/// piece as cutting off the top and then the left, so on a page of many small
/// boxes most candidates are a box seen before.
///
/// A hostile page makes hundreds of thousands of them, all kept until the
/// search ends, so places and counts are 32 bits wide.
struct Region {
    bx: Bx,
    quality: f32,
    /// Its obstacles among those there were when it was first made, as a
    /// range of the search's lists; `None` where there were too many to list.
    listed: Option<Range<u32>>,
    /// How many rectangles had been found when it was first made.
    seen: u32,
    split: Option<Split>,
}

/// What examining a box gave. It holds until a rectangle is found that
/// overlaps the box: the box and the obstacles overlapping it decide it.
#[derive(Clone, Copy)]
struct Split {
    /// The pieces worth searching, in the order they become candidates. The
    /// first region is the whole bound, which is no piece.
    pieces: [Option<NonZeroU32>; 4],
    /// How many obstacles the pieces hold between them.
    held: u32,
    /// How many rectangles had been found.
    seen: u32,
}

/// Why there is an index to ask about a box with no list.
const WHY_INDEXED: &str = "a box is unlisted only where the bound held too many obstacles to list";

/// The state of an indexed search.
struct IndexedSearch<'q> {
    quality: &'q dyn Fn(&Bx) -> f32,
    min_quality: f32,
    /// The page's obstacles; a rectangle found is the obstacle after them.
    obstacles: Vec<Bx>,
    /// Built only for a bound holding more than a list's worth: a smaller one
    /// is searched by lists from the start.
    index: Option<ObstacleIndex>,
    found: Vec<Bx>,
    regions: Vec<Region>,
    /// The place in `regions` of each box, by its sides.
    places: HashMap<[u32; 4], u32>,
    /// The obstacles of every listed box, one list after another.
    lists: Vec<u32>,
    /// The obstacles of the box being examined, and of its pieces.
    inside: Vec<u32>,
    reached: [Vec<u32>; 4],
}

impl<'q> IndexedSearch<'q> {
    fn new(obstacles: Vec<Bx>, quality: &'q dyn Fn(&Bx) -> f32, min_quality: f32) -> Self {
        let index = (obstacles.len() > LISTED_AT_MOST).then(|| ObstacleIndex::new(&obstacles));
        Self {
            quality,
            min_quality,
            obstacles,
            index,
            found: Vec::new(),
            regions: Vec::new(),
            places: HashMap::new(),
            lists: Vec::new(),
            inside: Vec::new(),
            reached: Default::default(),
        }
    }

    /// The quality of `b`, where it is worth searching.
    fn worth(&self, b: &Bx) -> Option<f32> {
        let quality = (self.quality)(b);
        (quality > 0.0 && quality >= self.min_quality).then_some(quality)
    }

    fn obstacle(&self, id: u32) -> Bx {
        let id = id as usize;
        self.obstacles
            .get(id)
            .copied()
            .unwrap_or_else(|| self.found[id - self.obstacles.len()])
    }

    /// The rectangles found after the first `seen` that overlap `b`, as
    /// obstacles.
    fn found_since(&self, seen: u32, b: Bx) -> impl Iterator<Item = u32> + '_ {
        let first = self.obstacles.len();
        (seen as usize..self.found.len())
            .filter(move |&k| self.found[k].overlaps(&b))
            .map(move |k| (first + k) as u32)
    }

    /// The candidate of the whole bound, where it is worth searching.
    fn start(&mut self, bound: Bx) -> Option<u32> {
        let quality = self.worth(&bound)?;
        let count = self.obstacles.len() as u32;
        let listed = (self.obstacles.len() <= LISTED_AT_MOST).then(|| {
            self.lists.extend(0..count);
            0..count
        });
        Some(self.add_region(bound, quality, listed))
    }

    fn add_region(&mut self, bx: Bx, quality: f32, listed: Option<Range<u32>>) -> u32 {
        let region = self.regions.len() as u32;
        self.places.insert(sides(&bx), region);
        self.regions.push(Region {
            bx,
            quality,
            listed,
            seen: self.found.len() as u32,
            split: None,
        });
        region
    }

    fn region(&self, region: u32) -> &Region {
        &self.regions[region as usize]
    }

    /// Examine the box `region`: report it where no obstacle overlaps it,
    /// else split it around the obstacle nearest its centre.
    fn examine(&mut self, region: u32) -> Split {
        let bx = self.region(region).bx;
        if let Some(split) = self.region(region).split {
            if self.found_since(split.seen, bx).next().is_none() {
                return split;
            }
        }
        crate::work::add(crate::work::Work::CoverCandidates, 1);
        let (pieces, held) = match self.pivot(region) {
            Some(pivot) => self.split(region, self.obstacle(pivot)),
            None => {
                self.found.push(bx);
                ([None; 4], 0)
            },
        };
        let split = Split {
            pieces,
            held,
            seen: self.found.len() as u32,
        };
        self.regions[region as usize].split = Some(split);
        split
    }

    /// The obstacle nearest the centre of the box `region`, the first of
    /// equals. A listed box's obstacles are left in `inside`.
    fn pivot(&mut self, region: u32) -> Option<u32> {
        let Region {
            bx,
            ref listed,
            seen,
            ..
        } = self.regions[region as usize];
        let mut nearest: Option<(u32, f32)> = None;
        let mut nearer = |id: u32, distance: f32| {
            count_obstacle_read();
            if nearest.is_none_or(|(_, least)| distance.total_cmp(&least).is_lt()) {
                nearest = Some((id, distance));
            }
        };
        if let Some(listed) = listed {
            let mut inside = std::mem::take(&mut self.inside);
            inside.clear();
            inside.extend_from_slice(&self.lists[listed.start as usize..listed.end as usize]);
            inside.extend(self.found_since(seen, bx));
            count_candidate_obstacles(inside.len());
            for &id in &inside {
                nearer(id, self.obstacle(id).centre_distance(&bx));
            }
            self.inside = inside;
        } else {
            let index = self.index.as_ref().expect(WHY_INDEXED);
            #[cfg(test)]
            count_candidate_obstacles(
                index.count_overlapping(&bx) + self.found_since(0, bx).count(),
            );
            if let Some((id, distance)) = index.nearest_overlapping(&self.obstacles, &bx) {
                nearer(id, distance);
            }
            for id in self.found_since(0, bx) {
                nearer(id, self.obstacle(id).centre_distance(&bx));
            }
        }
        nearest.map(|(id, _)| id)
    }

    /// The pieces of the box `region` left of, right of, below and above
    /// `pivot` that are worth searching, and how many obstacles they hold.
    fn split(&mut self, region: u32, pivot: Bx) -> ([Option<NonZeroU32>; 4], u32) {
        let b = self.region(region).bx;
        let pieces = [
            Bx::new(b.x0, b.y0, pivot.x0.max(b.x0), b.y1),
            Bx::new(pivot.x1.min(b.x1), b.y0, b.x1, b.y1),
            Bx::new(b.x0, b.y0, b.x1, pivot.y0.max(b.y0)),
            Bx::new(b.x0, pivot.y1.min(b.y1), b.x1, b.y1),
        ];
        let worth = pieces.map(|piece| {
            (piece.width() > 0.0 && piece.height() > 0.0)
                .then(|| self.worth(&piece))
                .flatten()
        });
        let mut places = [None; 4];
        if worth.iter().all(Option::is_none) {
            return (places, 0);
        }
        let is_listed = self.region(region).listed.is_some();
        if is_listed {
            self.share_out(&pieces, &worth);
        }
        let mut held_by_all = 0;
        for (k, (piece, quality)) in pieces.into_iter().zip(worth).enumerate() {
            let Some(quality) = quality else { continue };
            let held = if is_listed {
                self.reached[k].len()
            } else {
                self.count_overlapping(piece)
            };
            held_by_all += held as u32;
            places[k] = NonZeroU32::new(match self.places.get(&sides(&piece)) {
                Some(&known) => known,
                None => {
                    if !is_listed && held <= LISTED_AT_MOST {
                        self.reached[k] = self.overlapping(piece);
                    }
                    let listed = (is_listed || held <= LISTED_AT_MOST).then(|| {
                        let start = self.lists.len() as u32;
                        self.lists.extend_from_slice(&self.reached[k]);
                        start..self.lists.len() as u32
                    });
                    self.add_region(piece, quality, listed)
                },
            });
        }
        (places, held_by_all)
    }

    /// Give each piece worth searching the obstacles `inside` its parent that
    /// overlap it, in one pass. Every one of them overlaps the parent, and a
    /// piece shares three of the parent's sides, so an obstacle overlaps a
    /// piece exactly when it reaches past the side the pivot cut.
    fn share_out(&mut self, pieces: &[Bx; 4], worth: &[Option<f32>; 4]) {
        let mut reached = std::mem::take(&mut self.reached);
        reached.iter_mut().for_each(Vec::clear);
        let [left, right, below, above] = &mut reached;
        for &id in &self.inside {
            count_obstacle_read();
            let o = self.obstacle(id);
            if worth[0].is_some() && o.x0 < pieces[0].x1 {
                left.push(id);
            }
            if worth[1].is_some() && pieces[1].x0 < o.x1 {
                right.push(id);
            }
            if worth[2].is_some() && o.y0 < pieces[2].y1 {
                below.push(id);
            }
            if worth[3].is_some() && pieces[3].y0 < o.y1 {
                above.push(id);
            }
        }
        self.reached = reached;
    }

    fn count_overlapping(&self, b: Bx) -> usize {
        let index = self.index.as_ref().expect(WHY_INDEXED);
        index.count_overlapping(&b) + self.found_since(0, b).count()
    }

    fn overlapping(&self, b: Bx) -> Vec<u32> {
        let index = self.index.as_ref().expect(WHY_INDEXED);
        let mut ids = index.overlapping(&self.obstacles, &b);
        ids.extend(self.found_since(0, b));
        ids
    }
}

/// The sides of `b`, to look it up by.
fn sides(b: &Bx) -> [u32; 4] {
    [b.x0, b.y0, b.x1, b.y1].map(f32::to_bits)
}

/// [`search_by_scan`] with each box examined once, and the obstacles of a
/// large one found through an index of the page's obstacles, not a list.
///
/// The scan's list for a candidate is exactly the obstacles overlapping its
/// box among those there were when it is examined, in ascending order (the
/// page's, then the rectangles found since): the bound's list holds them all,
/// and a piece shares three sides with its parent, so the cut test that fills
/// its list is the overlap test. So a box and what overlaps it decide what
/// examining it gives, and a candidate whose box was examined before, with no
/// rectangle found in it since, is given that answer ([`Split`]). The index
/// answers the same questions as a list: the obstacle nearest the box's
/// centre (first of equals in that order) through a tree of the obstacles'
/// centres, and how many obstacles a piece holds (its share of the budget) by
/// counting the obstacles wholly to one side of it. The candidates, their
/// order, the rectangles found and the budgets spent are the scan's.
fn search_indexed(
    bound: Bx,
    obstacles: &[Bx],
    quality: &dyn Fn(&Bx) -> f32,
    max_results: usize,
    min_quality: f32,
    (max_candidates, max_refs): (usize, usize),
) -> (Vec<Bx>, usize, usize) {
    let obstacles: Vec<Bx> = obstacles
        .iter()
        .copied()
        .filter(|o| kept(o, &bound))
        .collect();
    let mut refs = obstacles.len();
    let mut examined = 0;
    let mut search = IndexedSearch::new(obstacles, quality, min_quality);
    let mut heap = BinaryHeap::new();
    if let Some(region) = search.start(bound) {
        heap.push(IndexedCandidate {
            quality: search.region(region).quality,
            region,
        });
    }
    while let Some(candidate) = heap.pop() {
        if search.found.len() >= max_results || examined >= max_candidates || refs > max_refs {
            break;
        }
        examined += 1;
        let split = search.examine(candidate.region);
        refs += split.held as usize;
        // One at a time, as the scan adds them: `extend` may rebuild the heap,
        // which orders candidates of one quality otherwise.
        for region in split.pieces.into_iter().flatten().map(NonZeroU32::get) {
            heap.push(IndexedCandidate {
                quality: search.region(region).quality,
                region,
            });
        }
    }
    (search.found, examined, refs)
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

/// What a page draws that bounds its regions, and its separators as last
/// found: a page's order is asked about more than once, often of the same
/// boxes, and the search is most of the work of an answer.
pub(crate) struct PageObstacles<'f, 'd> {
    drawn: &'f dyn Fn() -> &'d [Bx],
    separators: RefCell<Option<FoundSeparators>>,
}

/// The separators of the text boxes they were found for.
struct FoundSeparators {
    boxes: Vec<(Bx, f32)>,
    separators: Rc<[Bx]>,
}

impl<'f, 'd> PageObstacles<'f, 'd> {
    /// `drawn` gives the page's rules and figures. It is asked for them only
    /// once a page's text is found to be worth ordering by regions.
    pub(crate) fn new(drawn: &'f dyn Fn() -> &'d [Bx]) -> Self {
        Self {
            drawn,
            separators: RefCell::new(None),
        }
    }

    /// The page's rules and figures.
    pub(crate) fn drawn(&self) -> &'d [Bx] {
        (self.drawn)()
    }

    /// The separators of `boxes` ([`column_separators`]) on this page.
    pub(crate) fn separators_of(&self, boxes: Vec<(Bx, f32)>) -> Rc<[Bx]> {
        let known = self.separators.borrow();
        if let Some(last) = known.as_ref().filter(|last| last.boxes == boxes) {
            return Rc::clone(&last.separators);
        }
        drop(known);
        if !could_have_separators(&boxes) {
            return Rc::from([]);
        }
        crate::work::add(crate::work::Work::SeparatorSearches, 1);
        let separators: Rc<[Bx]> = column_separators(&boxes, self.drawn()).into();
        *self.separators.borrow_mut() = Some(FoundSeparators {
            boxes,
            separators: Rc::clone(&separators),
        });
        separators
    }
}

#[cfg(test)]
#[path = "_tests/whitespace_cover__tests.rs"]
mod tests;
