//! Whether the tokens of a table cell spell a word of the text over it.

use crate::limits::Allowance;
use std::collections::HashMap;

/// The most bytes compared to spell the words of one span from the tokens of
/// a cell: enough for a word of thousands of single letters.
pub(crate) const SPELLING_BYTES: usize = 1024 * 1024;

/// Takes from `work`, the tokens of a cell and how many of each are left, a
/// sequence that spells `tok`: one token of a span may be the **concatenation
/// of several** of the cell's.
///
/// The two sides split words at different distances — word
/// clustering breaks at roughly 1.8 pt while the flow assembler
/// only inserts a space at about 7.2 pt for 10 pt Courier — so a
/// cell yielding `{"abc", "def"}` faces a flow span of
/// `"abcdef"`. Containment alone cannot absorb that: no budget
/// token contains the longer span token, so the span was kept
/// and its glyphs were emitted a second time alongside the
/// table's own rendering.
///
/// Consumes the covering sequence only if the whole token is
/// covered exactly, so nothing is spent on a partial match.
pub(crate) fn take_concatenation(
    work: &mut HashMap<&str, usize>,
    tok: &str,
    effort: &Allowance,
) -> bool {
    // Longest first. Of each length one token at most begins
    // what is left to cover, so the order is the same each time.
    let mut lengths: Vec<usize> = work
        .iter()
        .filter(|(token, left)| **left > 0 && !token.is_empty())
        .map(|(token, _)| token.len())
        .collect();
    lengths.sort_unstable_by(|a, b| b.cmp(a));
    lengths.dedup();

    // The tokens taken, each with the length to try after it
    // should the rest of the word not be covered.
    let mut taken: Vec<(&str, usize)> = Vec::new();
    let mut rest = tok;
    let mut next = 0;
    while !rest.is_empty() {
        let Some(&len) = lengths.get(next) else {
            let Some((token, after)) = taken.pop() else {
                return false;
            };
            put_back(work, token);
            rest = &tok[tok.len() - rest.len() - token.len()..];
            next = after;
            continue;
        };
        next += 1;
        // The ways to spell a start double with every letter.
        if !effort.take(len.min(rest.len()) + 16) {
            for (token, _) in taken {
                put_back(work, token);
            }
            return false;
        }
        let Some(start) = rest.get(..len) else {
            continue;
        };
        if let Some(left) = work.get_mut(start).filter(|left| **left > 0) {
            *left -= 1;
            taken.push((start, next));
            rest = &rest[len..];
            next = 0;
        }
    }
    true
}

fn put_back(work: &mut HashMap<&str, usize>, token: &str) {
    if let Some(left) = work.get_mut(token) {
        *left += 1;
    }
}

#[cfg(test)]
#[path = "_tests/cell_tokens__tests.rs"]
mod tests;
