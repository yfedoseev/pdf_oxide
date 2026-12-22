//! Structure tree reading order strategy.
//!
//! Uses PDF Tagged structure tree (ISO 32000-1:2008 Section 14.7) to determine
//! the correct reading order for text spans based on their MCID values.

use crate::error::Result;
use crate::layout::TextSpan;
use crate::pipeline::{OrderedTextSpan, ReadingOrderInfo};
use crate::structure::McidScope;

use super::{ArticleThreadStrategy, ReadingOrderContext, ReadingOrderStrategy, XYCutStrategy};

/// A marked-content id together with the content stream that defines it.
///
/// ISO 32000-1:2008 §14.7.4.2 makes an `/MCID` unique only "within its content
/// stream", so the id alone does not identify a piece of marked content: a
/// page and a Form XObject may each number theirs from 0.
pub(crate) type McidKey = (McidScope, u32);

/// The scope-qualified key for `span`, defaulting to the page's own scope when
/// the span carries none — the convention the rest of the crate uses.
fn span_mcid_key(span: &TextSpan, mcid: u32, page: u32) -> McidKey {
    (span.mcid_scope.clone().unwrap_or(McidScope::Page(page)), mcid)
}

/// Whether `next`, drawn right after `prev`, continues it on its line as the
/// next glyphs of one word: both upright page content, in one font and size,
/// on one baseline, `next` set where `prev`'s advance ends (§9.4.4), from a kern's
/// overlap to a hair past it, and the two glyphs that meet there both
/// letters or digits. No space glyph, punctuation or gap stands between
/// them, so no word boundary does either: a run ending in a space before
/// a link, or a full stop after one, is a boundary the structure keeps.
/// Artifacts are no content of the tree (§14.8.2.2) and are never moved
/// into it.
fn drawn_touching(prev: &TextSpan, next: &TextSpan) -> bool {
    let size = prev.font_size.max(next.font_size);
    if size <= 0.0 || !size.is_finite() {
        return false;
    }
    if prev.artifact_type.is_some() || next.artifact_type.is_some() {
        return false;
    }
    let meet = (prev.text.chars().next_back(), next.text.chars().next());
    let (Some(end), Some(start)) = meet else {
        return false;
    };
    if !end.is_alphanumeric() || !start.is_alphanumeric() {
        return false;
    }
    let upright = |s: &TextSpan| s.rotation_degrees == 0.0 && s.wmode == 0;
    if !upright(prev) || !upright(next) {
        return false;
    }
    // A change of font at the joint is a heading run on by its title, a
    // form's number beside its caption: two pieces the structure keeps
    // apart, however close.
    if !crate::pipeline::converters::same_font_of(prev, next)
        || (prev.font_size - next.font_size).abs() > 0.05 * size
    {
        return false;
    }
    if (prev.bbox.y - next.bbox.y).abs() > 0.05 * size {
        return false;
    }
    let gap = next.bbox.x - (prev.bbox.x + prev.bbox.width);
    (-0.15 * size..=0.05 * size).contains(&gap)
}

/// The runs drawn one after the other and touching on their line
/// ([`drawn_touching`]), as chains of two or more indices into `spans` in
/// drawing order. A producer can file the glyphs of one word under
/// structure elements far apart — a form's line label `6b`, the `6` listed
/// after every other line of the page — and read in the tree's order the
/// word lost its first glyph, which came out after the page. Text drawn
/// between two glyphs that touch cannot be read between them, so a chain
/// is read at one place in the tree's order.
pub(crate) fn touching_draw_chains(spans: &[TextSpan]) -> Vec<Vec<usize>> {
    let mut drawn: Vec<usize> = (0..spans.len()).collect();
    drawn.sort_by_key(|&i| spans[i].sequence);
    let mut chains = Vec::new();
    let mut start = 0;
    while start < drawn.len() {
        let mut end = start + 1;
        while end < drawn.len() && drawn_touching(&spans[drawn[end - 1]], &spans[drawn[end]]) {
            end += 1;
        }
        if end - start > 1 {
            chains.push(drawn[start..end].to_vec());
        }
        start = end;
    }
    chains
}

/// Read each chain of [`touching_draw_chains`] at the earliest slot any of
/// its runs has in the tree's order. A run with no slot (untagged, or an
/// MCID the tree does not reference) takes the slot of the runs it touches.
fn read_touching_draws_together(spans: &[TextSpan], slots: &mut [Option<usize>]) {
    for chain in touching_draw_chains(spans) {
        if let Some(first) = chain.iter().filter_map(|&i| slots[i]).min() {
            for &i in &chain {
                slots[i] = Some(first);
            }
        }
    }
}

/// Marked content no structure element owns (an MCID the tree does not
/// reference, no artifact) drawn right after a tagged run and set on that
/// run's line, from a word space before where its advance ends on, goes on
/// with that line: it takes the slot of the tagged run its line began with.
/// A raised note mark and the rest of a sentence the producer left out of the
/// tree are still read where they stand on the page (ISO 32000-1:2008
/// §14.8.2.3.1), not after the whole tagged page. Runs with no MCID at all
/// (untagged chrome: a running head, a page number) and runs drawn elsewhere
/// keep no slot.
fn read_unowned_line_ends_on_their_line(spans: &[TextSpan], slots: &mut [Option<usize>]) {
    let mut drawn: Vec<usize> = (0..spans.len()).collect();
    drawn.sort_by_key(|&i| spans[i].sequence);
    let upright = |s: &TextSpan| s.rotation_degrees == 0.0 && s.wmode == 0;
    // The tagged run the line began with, and the run drawn last on it.
    let mut line: Option<(usize, usize)> = None;
    for &i in &drawn {
        let s = &spans[i];
        if s.text.trim().is_empty() && slots[i].is_none() {
            // A space drawn on the line goes on with it, slot or none.
            line = line.filter(|&(anchor, last)| on_line_after(&spans[anchor], &spans[last], s));
            if let Some((anchor, _)) = line {
                line = Some((anchor, i));
                if s.mcid.is_some() && s.artifact_type.is_none() {
                    slots[i] = slots[anchor];
                }
            }
            continue;
        }
        if slots[i].is_some() {
            line = upright(s).then_some((i, i));
            continue;
        }
        let unowned = s.mcid.is_some() && s.artifact_type.is_none() && upright(s);
        match line {
            Some((anchor, last)) if unowned && on_line_after(&spans[anchor], &spans[last], s) => {
                slots[i] = slots[anchor];
                line = Some((anchor, i));
            },
            _ => line = None,
        }
    }
}

/// Whether `next` stands on `anchor`'s line (its baseline within half an em
/// of the anchor's, or a raised or lowered mark overlapping the line) and
/// starts from a word space before `last`'s end to an em past it.
fn on_line_after(anchor: &TextSpan, last: &TextSpan, next: &TextSpan) -> bool {
    let em = anchor.font_size.max(1.0);
    if !em.is_finite() {
        return false;
    }
    let (lo, hi) = (anchor.bbox.y, anchor.bbox.y + anchor.bbox.height.abs());
    let (nlo, nhi) = (next.bbox.y, next.bbox.y + next.bbox.height.abs());
    let on_line = (next.bbox.y - anchor.bbox.y).abs() <= 0.5 * em && nlo < hi && nhi > lo;
    let gap = next.bbox.x - (last.bbox.x + last.bbox.width);
    on_line && (-0.3 * em..=em).contains(&gap)
}

/// Structure tree-based reading order strategy.
///
/// This is the PDF-spec-compliant approach for Tagged PDFs (ISO 32000-1:2008
/// Section 14.7). It uses the structure tree's pre-order traversal to determine
/// the logical reading order of marked content.
///
/// For spans without MCIDs or when no structure tree is available, it falls
/// back to the XYCutStrategy (recursive spatial partitioning).
pub struct StructureTreeStrategy {
    /// Fallback for spans without MCIDs.
    fallback: XYCutStrategy,
}

impl StructureTreeStrategy {
    /// Construct a new strategy with a default XY-cut fallback.
    pub fn new() -> Self {
        Self {
            fallback: XYCutStrategy::new(),
        }
    }

    /// Order spans when the structure tree cannot be trusted for this page.
    ///
    /// Prefers article-thread order (`/Threads`, §12.4.3) when the canonical
    /// helper supplied bead rectangles for the page; otherwise uses the
    /// geometric XY-cut fallback. With no bead rects this is exactly the prior
    /// behaviour (fails closed).
    fn fallback_order(
        &self,
        spans: Vec<TextSpan>,
        context: &ReadingOrderContext,
    ) -> Result<Vec<OrderedTextSpan>> {
        if context.bead_rects.as_ref().is_some_and(|b| !b.is_empty()) {
            return ArticleThreadStrategy::new().apply(spans, context);
        }
        self.fallback.apply(spans, context)
    }
}

impl Default for StructureTreeStrategy {
    fn default() -> Self {
        Self::new()
    }
}

impl ReadingOrderStrategy for StructureTreeStrategy {
    fn apply(
        &self,
        spans: Vec<TextSpan>,
        context: &ReadingOrderContext,
    ) -> Result<Vec<OrderedTextSpan>> {
        // A caller that sets `suspects` asks for geometric order instead of the
        // tree's. The library's own pipeline does not: a TagSuspect sequence
        // (§14.8.2.3.1) doubts the content stream's order, not the tree's.
        if context.suspects {
            log::debug!("Structure tree marked as suspect, falling back to geometric ordering");
            return self.fallback_order(spans, context);
        }

        // If no structure tree or MCID order, fall back (article threads first,
        // then geometric) — see `fallback_order`.
        let mcid_order = match &context.mcid_order {
            Some(order) if !order.is_empty() => order,
            _ => return self.fallback_order(spans, context),
        };

        // The tree's order is the page's logical reading order (§14.8.2.3.1),
        // also where it steps across the page's columns: every surface reads
        // a tagged page in it, as plain text always has.

        // Create (scope, MCID) -> reading order mapping.
        //
        // The key carries the scope because ISO 32000-1:2008 §14.7.4.2 makes
        // an /MCID unique only "within its content stream": a page and a Form
        // XObject may each number theirs from 0. Keyed on the bare id, a
        // form's MCID 0 collided with the page's and the form's text was
        // ordered into the page's structural slot.
        let mcid_to_order: std::collections::HashMap<McidKey, usize> = mcid_order
            .iter()
            .enumerate()
            .map(|(order, key)| (key.clone(), order))
            .collect();

        // The spans' own keys, collected before the loop below consumes them.
        let span_keys: Vec<McidKey> = spans
            .iter()
            .filter_map(|s| s.mcid.map(|m| span_mcid_key(s, m, context.page_number)))
            .collect();

        // A span and the reference that names it can disagree about scope
        // without colliding. §14.7.4.3 lets a marked-content reference name its
        // stream with /Stm; a structure element whose kid is a bare integer
        // carries none and so resolves against the page's own stream — while a
        // producer that draws part of the page through a Form XObject numbers
        // one continuous id space across both. Every such run then failed to
        // find its slot and was demoted to "untagged", which appends it after
        // the whole tagged page: a callout label printed between two paragraphs
        // came out at the end. Match across scopes, but only where the bare id
        // is numbered once on each side — see `unambiguous_mcid_scopes`.
        let drawn_once = crate::structure::unambiguous_mcid_scopes(span_keys.iter());
        let referenced_once = crate::structure::unambiguous_mcid_scopes(mcid_to_order.keys());

        // Each span's slot in the tree's order; `None` for a span with no
        // MCID or one the tree does not reference.
        let mut slots: Vec<Option<usize>> = spans
            .iter()
            .map(|span| {
                let mcid = span.mcid?;
                let key = span_mcid_key(span, mcid, context.page_number);
                if drawn_once.contains_key(&mcid) {
                    crate::structure::resolve_mcid_key(&mcid_to_order, &referenced_once, &key)
                        .and_then(|k| mcid_to_order.get(&k).copied())
                } else {
                    mcid_to_order.get(&key).copied()
                }
            })
            .collect();
        read_touching_draws_together(&spans, &mut slots);
        read_unowned_line_ends_on_their_line(&spans, &mut slots);

        // Separate spans with and without a slot in the tree
        let mut with_mcid: Vec<(TextSpan, usize)> = Vec::new();
        let mut without_mcid: Vec<TextSpan> = Vec::new();

        for (span, slot) in spans.into_iter().zip(slots) {
            if let Some(order) = slot {
                with_mcid.push((span, order));
            } else {
                // No MCID, or one not in the structure tree - untagged
                without_mcid.push(span);
            }
        }

        // Sort spans by their structure tree order
        with_mcid.sort_by_key(|(_, order)| *order);

        // Build result: tagged spans first (in structure order), then untagged
        let mut result = Vec::new();
        let mut reading_order = 0;

        // Add tagged spans with StructureTree source
        for (span, _) in with_mcid {
            result.push(OrderedTextSpan::with_info(
                span,
                reading_order,
                ReadingOrderInfo::structure_tree(),
            ));
            reading_order += 1;
        }

        // Add untagged spans using fallback ordering with Fallback source
        if !without_mcid.is_empty() {
            let untagged_ordered = self.fallback.apply(without_mcid, context)?;
            for mut ordered_span in untagged_ordered {
                ordered_span.reading_order = reading_order;
                // Mark as fallback since these spans lack structure tree info
                ordered_span.order_info = ReadingOrderInfo::fallback();
                result.push(ordered_span);
                reading_order += 1;
            }
        }

        Ok(result)
    }

    fn name(&self) -> &'static str {
        "StructureTreeStrategy"
    }
}

#[cfg(test)]
#[path = "_tests/structure_tree__tests.rs"]
mod tests;
