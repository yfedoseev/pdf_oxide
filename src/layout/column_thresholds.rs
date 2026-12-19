//! The five empty-channel widths that decide where a column ends.
//!
//! Every one of these was once a `const MIN_GUTTER_PT` local to its own
//! function, five definitions with four values spanning 4.5× — so a 20 pt gap
//! was a gutter to two of them and not to the other two, and the same page
//! could be one column to `extract_structured` and two to the converters with
//! no way for a caller to reconcile the answers.
//!
//! They are **not** collapsed to one value here, and that is the finding of
//! reading them rather than counting them. Each detector measures a different
//! quantity, over a different population, behind different structural guards:
//! a corridor in a 1-D projection of body lines is not the same measurement as
//! a zero-count stretch in a histogram of line *starts*, and a threshold that
//! is right for one is wrong for the other. `measure_single_central_gutter`'s
//! own doc comment has said so since it was written: unifying them is high
//! blast radius for no benefit.
//!
//! What was wrong was the shared name. One name with four values reads as one
//! decision that disagrees with itself, which is what the audit found and what
//! a reader would have to reverse-engineer. Each threshold now names the
//! question it answers, and they sit side by side so the spread is visible in
//! one place instead of being a `grep` result.
//!
//! ISO 32000-1 does not specify column detection — §14.8.2.5 says outright
//! that identifying word and line breaks is not specified, and to a conforming
//! reader an untagged page has no columns at all. These are ours, and the
//! numbers are empirical.
//!
//! Widened or narrowed, any of these moves reading order on every multi-column
//! page in the corpus, so a change here is a change that needs the sweep.

/// `structured::detect_gutter_x` — the narrowest corridor that survives a 1-D
/// projection of body spans with cross-column chrome (anything wider than half
/// the content width) already removed.
///
/// The lowest of the five, and it can afford to be: by the time the projection
/// is taken, every line that would bridge the corridor has been excluded, so an
/// ordinary inter-word gap cannot survive — some line crosses it. The corridor
/// has to hold for the full height of the body. Short, ragged verse columns
/// need it this low; at 18 pt a two-column Bible collapsed to one.
pub(crate) const PROJECTED_CORRIDOR_MIN_PT: f32 = 8.0;

/// `PdfDocument::has_clean_column_gutter` — the width of a forward jump in a
/// left-to-right sweep-merge of span extents that counts as an empty channel.
///
/// Higher than the projected corridor because the sweep keeps spans the
/// projection drops: it only removes those over 60 % of the content width, so
/// a wide inter-cell gap in a table is still in the population and would read
/// as a gutter at 8 pt.
pub(crate) const SWEEP_CHANNEL_MIN_PT: f32 = 18.0;

/// `PdfDocument::measure_single_central_gutter` — the width of the one central
/// corridor a page must have exactly one of, at 0.30..=0.70 of the content
/// width, for the marginalia pre-filter and the union-find veto to fire.
///
/// Deliberately equal to [`SWEEP_CHANNEL_MIN_PT`]: it is the same
/// quantity — an empty channel between merged span extents — asked of a
/// narrower population (one corridor, near the middle). It is a separate
/// constant rather than a reuse because the two answers are free to part, and
/// a reader following one must not be told the other moved with it.
pub(crate) const CENTRAL_CORRIDOR_MIN_PT: f32 = 18.0;

/// `PdfDocument::has_bimodal_line_starts` — the zero-count stretch, in a 5 pt
/// histogram of line *start* positions, that separates two start modes.
///
/// The highest of the three `document.rs` figures because it measures the gap
/// between where lines *begin*, not the gap between where ink *is*. Body lines
/// are ragged on the right, so the channel between two columns' ink is
/// narrower than the distance between their left margins; a bar set at the ink
/// gap would pair a hanging indent with its own paragraph.
pub(crate) const LINE_START_MODE_GAP_MIN_PT: f32 = 30.0;

/// `converters::pdf_to_ir::detect_columns` — half an inch, the gap between
/// column 1's measured right edge and column 2's dominant left bin.
///
/// The strictest of the five, and the one on the surface with the most to lose:
/// this decision reaches the IR and from there DOCX, PPTX and XLSX, where a
/// wrong column split is a wrong document rather than a wrongly ordered
/// paragraph. It also runs last, over lines rather than spans, with column 2
/// already required on 25 % of them.
#[cfg(feature = "office")]
pub(crate) const IR_COLUMN_SPLIT_MIN_PT: f32 = 36.0;

/// The gap between two words on one baseline beyond which they are two
/// *lines* rather than one.
///
/// Reported as inert: the `3.0` multiplier only binds above 10 pt, so
/// for 48.5 % of the corpus's text the floor decides and the rule is not
/// font-relative at all. The arithmetic is right; the consequence it was given
/// is not. This constant does not decide whether a page has columns — since
/// the gutter work of an earlier report, earlier reports and an earlier report, that is
/// [`PROJECTED_CORRIDOR_MIN_PT`] and its neighbours above, which measure the
/// whitespace corridor against the rows it divides at any type size.
///
/// What is left to it is the line question, and there the floor is doing a
/// job. At 8 pt, three ems is 24 pt and the floor raises it to 30: a 3.75 em
/// hole on one baseline of 8 pt type is a wide word space or a tab between two
/// cells of a table row, and breaking the line there yields one line per cell.
/// Lowering the floor would move every small-type table row on the corpus and
/// buy nothing in column detection.
///
/// §14.8.2.5 NOTE 2 (`docs/spec/pdf.md`:37479) says a conforming reader does
/// not need to guess word breaks from glyph positioning. This is a guess, and
/// it is ours.
const LINE_BREAK_GAP_FLOOR_PT: f32 = 30.0;

/// Three ems, or [`LINE_BREAK_GAP_FLOOR_PT`], whichever is larger.
///
/// One function, because it was two copies — `layout::clustering`'s word
/// clusterer and `is_column_gap` in the markdown converter — that had to be
/// kept in step by a comment in each saying it mirrored the other.
/// A caller passes the larger of the two spans' sizes; `max(1.0)` is here
/// rather than at one of the call sites, because a font size of zero would
/// otherwise make every gap a break.
pub(crate) fn line_break_gap_pt(font_size: f32) -> f32 {
    (font_size.max(1.0) * 3.0).max(LINE_BREAK_GAP_FLOOR_PT)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hinge the report is about: below 10 pt the multiplier is inert and
    /// the floor answers, above it the multiplier does.
    #[test]
    fn test_the_floor_binds_below_ten_point_type() {
        assert_eq!(line_break_gap_pt(8.0), 30.0, "3 x 8 = 24, under the floor");
        assert_eq!(line_break_gap_pt(10.0), 30.0, "3 x 10 = 30, the hinge");
        assert_eq!(line_break_gap_pt(12.0), 36.0, "3 x 12 = 36, over the floor");
    }

    /// A zero or absent font size must not make every gap a line break.
    #[test]
    fn test_a_zero_font_size_does_not_break_every_gap() {
        assert_eq!(line_break_gap_pt(0.0), 30.0);
        assert_eq!(line_break_gap_pt(-3.0), 30.0);
    }
}
