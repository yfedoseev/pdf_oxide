//! Which of a list of boxes holds each of a list of points, found for all the
//! points together: a page states both lists, each as long as it likes, so a look
//! at every box for every point is not done.

use crate::geometry::Rect;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// The sides of a box, all of them part of it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sides {
    pub(crate) left: f32,
    pub(crate) right: f32,
    pub(crate) bottom: f32,
    pub(crate) top: f32,
}

impl Sides {
    pub(crate) fn of(rect: &Rect) -> Self {
        Self {
            left: rect.x,
            right: rect.x + rect.width,
            bottom: rect.y,
            top: rect.y + rect.height,
        }
    }

    fn holds(&self, (x, y): (f32, f32)) -> bool {
        x >= self.left && x <= self.right && y >= self.bottom && y <= self.top
    }
}

/// Up to this many looks at a box are quicker than an index.
const FEW_LOOKS: usize = 4096;

/// For each of `points`, the place in `boxes` of the first that holds it.
pub(crate) fn first_box_at(points: &[(f32, f32)], boxes: &[Sides]) -> Vec<Option<usize>> {
    if points.len().saturating_mul(boxes.len()) <= FEW_LOOKS {
        return points
            .iter()
            .map(|&point| boxes.iter().position(|sides| sides.holds(point)))
            .collect();
    }
    let mut found = vec![None; points.len()];
    // A point that is not a number is in no box.
    let set = |&p: &usize| !points[p].0.is_nan() && !points[p].1.is_nan();
    let mut by_x: Vec<usize> = (0..points.len()).filter(set).collect();
    by_x.sort_by(|&a, &b| points[a].0.total_cmp(&points[b].0));
    let mut rank = vec![0; points.len()];
    for (at, &p) in by_x.iter().enumerate() {
        rank[p] = at;
    }
    let mut upwards = by_x.clone();
    upwards.sort_by(|&a, &b| points[a].1.total_cmp(&points[b].1));
    let mut by_bottom: Vec<usize> = (0..boxes.len())
        .filter(|&b| {
            // Neither does a box one of whose sides is not a number hold a point.
            let Sides {
                left,
                right,
                bottom,
                top,
            } = boxes[b];
            ![left, right, bottom, top].iter().any(|side| side.is_nan())
        })
        .collect();
    by_bottom.sort_by(|&a, &b| boxes[a].bottom.total_cmp(&boxes[b].bottom));
    let mut by_bottom = by_bottom.into_iter().peekable();

    // The points are gone through from the lowest up. Each box begun by then is in the
    // nodes of a tree over the points' places from left to right that together are the
    // points between its sides, and is taken out where it is met when it has ended.
    let leaves = by_x.len();
    let mut nodes: Vec<BinaryHeap<Reverse<usize>>> = vec![BinaryHeap::new(); 2 * leaves];
    for p in upwards {
        let (_, y) = points[p];
        while let Some(b) = by_bottom.next_if(|&b| boxes[b].bottom <= y) {
            let sides = boxes[b];
            let mut from = leaves + by_x.partition_point(|&p| points[p].0 < sides.left);
            let mut to = leaves + by_x.partition_point(|&p| points[p].0 <= sides.right);
            while from < to {
                if from % 2 == 1 {
                    nodes[from].push(Reverse(b));
                    from += 1;
                }
                if to % 2 == 1 {
                    to -= 1;
                    nodes[to].push(Reverse(b));
                }
                from /= 2;
                to /= 2;
            }
        }
        let mut node = leaves + rank[p];
        while node > 0 {
            let here = &mut nodes[node];
            while let Some(&Reverse(b)) = here.peek() {
                if boxes[b].top >= y {
                    found[p] = Some(found[p].map_or(b, |first: usize| first.min(b)));
                    break;
                }
                here.pop();
            }
            node /= 2;
        }
    }
    found
}

#[cfg(test)]
#[path = "_tests/first_box_at__tests.rs"]
mod tests;
