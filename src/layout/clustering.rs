//! Distance-based clustering for text layout analysis.
//!
//! Groups characters into words ([`cluster_chars_into_words`]) and words into
//! lines ([`cluster_words_into_lines`]) by spatial proximity.
//!
//! # One implementation, not two
//!
//! Each of these two functions used to exist twice: a `#[cfg(feature = "ml")]`
//! variant and a `#[cfg(not(feature = "ml"))]` fallback that answered the same
//! question differently. Two of this module's own tests — ungated, in the
//! shared `#[cfg(test)]` block below — encoded the fallback's numbers, so they
//! could not pass under `--features ml`:
//!
//! ```text
//! test_pdx2_clustering_scales_on_large_input           2500 clusters, got 2475
//! test_column_gap_threshold_is_font_relative_not_flat     3 cells,     got 1
//! ```
//!
//! The `ml` variants were not a different-but-valid answer; they were
//! incomplete. `cluster_words_into_lines` grouped by Y and stopped — it had
//! **no column-gap split at all**, so three words on one line became one
//! cluster. And `cluster_chars_into_words` banded lines on the clustering
//! `epsilon` rather than on font size, so at epsilon 20 with a 20 pt line
//! pitch `(y - line_y).abs() <= epsilon` merged adjacent lines, which is the
//! missing 25.
//!
//! CONTRIBUTING §7 settles which side was right: a test whose name says what
//! it proves, proves that. `test_column_gap_threshold_is_font_relative_not_flat`
//! names a property, and a variant with no threshold at all does not have a
//! *different* threshold — it fails the property. So the surviving
//! implementation is the one that was already correct, and the gates are gone
//! rather than the tests being given `ml`-specific numbers.
//!
//! No clause applies and none is claimed. §14.8.2.5 NOTE 2
//! (`docs/spec/pdf.md:37479`) says a conforming reader "does not need to guess
//! about word breaks based on information such as glyph positioning on the
//! page, font changes, or glyph sizes" — which is exactly what this code does.
//! The spec declines to specify it, so there is nothing to conform to; what
//! there is, is one answer instead of two.
//!
//! **Why it shipped.** No workflow in `.github/workflows/` builds with
//! `--features ml` — not `cargo test`, not `cargo check`, not the feature
//! matrix in `ci.yml` (`cargo-deny --all-features` resolves dependencies and
//! compiles nothing). The one net was `revert-check.yml`, which derives
//! `--features <every cfg(feature) in the changed files>` for the tests a PR
//! touches; it would have reached these two only on a PR that edited this very
//! file. A tier whose tests are never run is a tier with no tests. The two
//! examples below were gated the same way — wrapped in
//! `# #[cfg(feature = "ml")] # { … # }`, which strips the body before the
//! doctest is type-checked — and both had rotted, missing the `is_italic`,
//! `is_monospace`, `ascent` and `descent` fields `TextChar` has carried for
//! several releases. They are ungated and asserting now.
//!
//! This module is also one of the copies an earlier report (font-relative, four ways) and
//! (absolute, five ways) are about; deleting a variant is the shape those
//! ask for.

use crate::layout::text_block::{TextBlock, TextChar};

/// Cluster characters into words by spatial proximity.
///
/// Characters are banded into lines by font-size-relative vertical proximity,
/// then split within each line wherever the horizontal gap between one
/// character's right edge and the next one's left edge exceeds `epsilon`.
/// This checks all characters within range rather than only consecutive ones,
/// so it survives an input array whose characters are out of reading order.
///
/// # Arguments
///
/// * `chars` - The characters to cluster
/// * `epsilon` - The largest horizontal gap that still joins two characters
///
/// # Returns
///
/// A vector of clusters, each a vector of indices into `chars`, sorted
/// left-to-right within the cluster.
///
/// # Examples
///
/// Two characters 1.0 unit apart, under an `epsilon` of 3.0, are one word:
///
/// ```
/// use pdf_oxide::geometry::Rect;
/// use pdf_oxide::layout::{TextChar, FontWeight, Color, clustering::cluster_chars_into_words};
///
/// fn glyph(c: char, x: f32, width: f32) -> TextChar {
///     TextChar {
///         char: c,
///         bbox: Rect::new(x, 0.0, width, 12.0),
///         font_name: "Times".to_string(),
///         font_size: 12.0,
///         font_weight: FontWeight::Normal,
///         is_italic: false,
///         is_monospace: false,
///         color: Color::black(),
///         mcid: None,
///         origin_x: x,
///         origin_y: 0.0,
///         rotation_degrees: 0.0,
///         advance_width: width,
///         rendered_advance: width,
///         ascent: 11.4,
///         descent: -4.2,
///         matrix: None,
///         ..Default::default()
///     }
/// }
///
/// // "Hi", then a 20-unit gap, then "x".
/// let chars = vec![glyph('H', 0.0, 10.0), glyph('i', 11.0, 5.0), glyph('x', 36.0, 6.0)];
///
/// let clusters = cluster_chars_into_words(&chars, 3.0);
/// assert_eq!(clusters.len(), 2);
/// assert_eq!(clusters[0], vec![0, 1]);
/// assert_eq!(clusters[1], vec![2]);
/// ```
pub fn cluster_chars_into_words(chars: &[TextChar], epsilon: f32) -> Vec<Vec<usize>> {
    if chars.is_empty() {
        return vec![];
    }

    if chars.len() == 1 {
        return vec![vec![0]];
    }

    // Optimized spatial clustering using sort-based approach: O(n log n)
    // Instead of O(n²) brute-force DBSCAN, sort characters by Y then X,
    // and scan linearly to find connected components.

    // Create indices sorted by Y (line grouping), then X (reading order)
    let mut indices: Vec<usize> = (0..chars.len()).collect();
    indices.sort_by(|&a, &b| {
        let y_cmp =
            crate::utils::safe_float_cmp(chars[b].bbox.center().y, chars[a].bbox.center().y);
        if y_cmp != std::cmp::Ordering::Equal {
            return y_cmp;
        }
        crate::utils::safe_float_cmp(chars[a].bbox.center().x, chars[b].bbox.center().x)
    });

    // Group into lines first (chars within font_size * 0.5 vertically). A
    // line is a stretch of `indices`, which the sort put in line order:
    // kept as its bounds, not copied out.
    let mut lines: Vec<(usize, usize)> = Vec::new();
    let mut line_start = 0usize;
    let mut line_y = chars[indices[0]].bbox.center().y;
    for (k, &idx) in indices.iter().enumerate().skip(1) {
        let y = chars[idx].bbox.center().y;
        let font_half = chars[idx].font_size * 0.5;
        let first = indices[line_start];
        if (y - line_y).abs() >= font_half.max(chars[first].font_size * 0.5) {
            lines.push((line_start, k));
            line_start = k;
            line_y = y;
        }
    }
    lines.push((line_start, indices.len()));

    // Within each line, cluster by X-proximity (gap <= epsilon)
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    let by_x = |cluster: &mut Vec<usize>| {
        cluster.sort_by(|&a, &b| crate::utils::safe_float_cmp(chars[a].bbox.x, chars[b].bbox.x));
    };
    for &(start, end) in &lines {
        // Line is already sorted by X from the initial sort
        let line = &indices[start..end];
        let mut cluster = vec![line[0]];
        for &idx in &line[1..] {
            let prev_idx = *cluster.last().unwrap();
            let prev_right = chars[prev_idx].bbox.right();
            let curr_left = chars[idx].bbox.left();
            let x_gap = (curr_left - prev_right).max(0.0);

            if x_gap <= epsilon {
                cluster.push(idx);
            } else {
                // Sort cluster by X position (left-to-right)
                by_x(&mut cluster);
                clusters.push(std::mem::take(&mut cluster));
                cluster.push(idx);
            }
        }
        // Don't forget the last cluster
        by_x(&mut cluster);
        clusters.push(cluster);
    }

    clusters
}

/// Cluster words into lines using column-aware Y-coordinate grouping.
///
/// Words are banded by Y coordinate within `epsilon_y`, then each band is
/// split wherever the horizontal distance between neighbours reaches the
/// font-relative column-gap threshold — so two words on the same baseline but
/// in different columns do not become one line.
///
/// # Arguments
///
/// * `words` - The word blocks to cluster
/// * `epsilon_y` - The largest vertical distance that still joins two words
///
/// # Returns
///
/// A vector of line clusters, each a vector of indices into `words`, sorted
/// left-to-right within the cluster.
///
/// # Examples
///
/// Sharing a baseline is not enough. These two words are 1.0 unit apart
/// vertically — well inside `epsilon_y` — but 40 units apart horizontally, and
/// the column-gap threshold for 12 pt text is `12.0 * 3.0 = 36.0`, so they are
/// two lines, not one:
///
/// ```
/// use pdf_oxide::geometry::Rect;
/// use pdf_oxide::layout::{TextChar, TextBlock, FontWeight, Color, clustering::cluster_words_into_lines};
///
/// fn word(c: char, x: f32, y: f32) -> TextBlock {
///     TextBlock::from_chars(vec![TextChar {
///         char: c,
///         bbox: Rect::new(x, y, 10.0, 12.0),
///         font_name: "Times".to_string(),
///         font_size: 12.0,
///         font_weight: FontWeight::Normal,
///         is_italic: false,
///         is_monospace: false,
///         color: Color::black(),
///         mcid: None,
///         origin_x: x,
///         origin_y: y,
///         rotation_degrees: 0.0,
///         advance_width: 10.0,
///         rendered_advance: 10.0,
///         ascent: 11.4,
///         descent: -4.2,
///         matrix: None,
///         ..Default::default()
///     }])
/// }
///
/// let split = vec![word('H', 0.0, 0.0), word('W', 50.0, 1.0)];
/// assert_eq!(cluster_words_into_lines(&split, 5.0).len(), 2);
///
/// // Move the second word inside the 36-unit threshold and they join.
/// let joined = vec![word('H', 0.0, 0.0), word('W', 40.0, 1.0)];
/// assert_eq!(cluster_words_into_lines(&joined, 5.0), vec![vec![0, 1]]);
/// ```
pub fn cluster_words_into_lines(words: &[TextBlock], epsilon_y: f32) -> Vec<Vec<usize>> {
    if words.is_empty() {
        return vec![];
    }

    // Optimized clustering using sort-based approach: O(n log n)
    // Sort words by Y coordinate, then group consecutive words within epsilon_y.
    // Within each Y-group, split by column gaps, font-size-relative.

    // Sort indices by Y coordinate
    let mut indices: Vec<usize> = (0..words.len()).collect();
    indices.sort_by(|&a, &b| {
        let y_cmp = crate::utils::safe_float_cmp(words[b].bbox.y, words[a].bbox.y);
        if y_cmp != std::cmp::Ordering::Equal {
            return y_cmp;
        }
        crate::utils::safe_float_cmp(words[a].bbox.x, words[b].bbox.x)
    });

    // Group into Y-bands (words within epsilon_y vertically)
    let mut y_bands: Vec<Vec<usize>> = vec![];
    let mut current_band: Vec<usize> = vec![indices[0]];
    let mut band_y = words[indices[0]].bbox.y;

    for &idx in &indices[1..] {
        if (words[idx].bbox.y - band_y).abs() <= epsilon_y {
            current_band.push(idx);
        } else {
            y_bands.push(std::mem::take(&mut current_band));
            current_band.push(idx);
            band_y = words[idx].bbox.y;
        }
    }
    if !current_band.is_empty() {
        y_bands.push(current_band);
    }

    // Within each Y-band, sort by X and split by column gaps
    let mut clusters: Vec<Vec<usize>> = vec![];

    for band in &mut y_bands {
        // Sort by X within band
        band.sort_by(|&a, &b| crate::utils::safe_float_cmp(words[a].bbox.x, words[b].bbox.x));

        let mut cluster = vec![band[0]];

        for &idx in &band[1..] {
            let prev_idx = *cluster.last().unwrap();
            let x_dist = (words[idx].bbox.left() - words[prev_idx].bbox.right())
                .abs()
                .min((words[prev_idx].bbox.left() - words[idx].bbox.right()).abs());

            // Font-size-relative line-break threshold, shared with
            // `is_column_gap` in the markdown converter — one function
            // now rather than two copies kept in step by a comment in
            // each. A flat 50 pt split made the gap-between-cells
            // decision depend only on how wide a row's words happened to
            // be: a header row of short words ("CEP"/"Cidade"/"UF")
            // cleared 50 pt and split into one line per cell, while the
            // value row directly below it ("73751-452"/"PLANALTINA"/"GO")
            // ate into the same column width and stayed under 50 pt,
            // merging into one line — though both rows share the same
            // column gutters.
            let font_size_ref = words[idx].avg_font_size.max(words[prev_idx].avg_font_size);
            let column_gap_threshold =
                crate::layout::column_thresholds::line_break_gap_pt(font_size_ref);

            if x_dist < column_gap_threshold {
                cluster.push(idx);
            } else {
                clusters.push(std::mem::take(&mut cluster));
                cluster.push(idx);
            }
        }

        clusters.push(cluster);
    }

    clusters
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Rect;
    use crate::layout::{Color, FontWeight};

    fn mock_char(c: char, x: f32, y: f32) -> TextChar {
        let bbox = Rect::new(x, y, 10.0, 12.0);
        TextChar {
            synthetic: false,
            sequence: 0,
            char: c,
            bbox,
            font_name: "Times".to_string(),
            font_size: 12.0,
            font_weight: FontWeight::Normal,
            color: Color::black(),
            stroke_color: None,
            render_mode: 0,
            mcid: None,
            is_italic: false,
            is_monospace: false,
            origin_x: bbox.x,
            origin_y: bbox.y,
            rotation_degrees: 0.0,
            advance_width: bbox.width,
            rendered_advance: bbox.width,
            ascent: crate::layout::text_block::DEFAULT_ASCENT_EM * 12.0,
            font_ascent: None,
            font_descent: None,
            descent: crate::layout::text_block::DEFAULT_DESCENT_EM * 12.0,
            matrix: None,
            clipped: false,
        }
    }

    #[test]
    fn test_cluster_chars_empty() {
        let chars = vec![];
        let clusters = cluster_chars_into_words(&chars, 8.0);
        assert_eq!(clusters.len(), 0);
    }

    #[test]
    fn test_cluster_chars_single() {
        let chars = vec![mock_char('A', 0.0, 0.0)];
        let clusters = cluster_chars_into_words(&chars, 8.0);
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0], vec![0]);
    }

    #[test]
    fn test_cluster_chars_into_words() {
        // "Hello World" - two words
        let chars = vec![
            mock_char('H', 0.0, 0.0),
            mock_char('e', 11.0, 0.0),
            mock_char('l', 22.0, 0.0),
            mock_char('l', 33.0, 0.0),
            mock_char('o', 44.0, 0.0),
            // Big gap
            mock_char('W', 100.0, 0.0),
            mock_char('o', 111.0, 0.0),
            mock_char('r', 122.0, 0.0),
            mock_char('l', 133.0, 0.0),
            mock_char('d', 144.0, 0.0),
        ];

        let clusters = cluster_chars_into_words(&chars, 20.0);

        // Should have 2 clusters
        assert_eq!(clusters.len(), 2);

        // First cluster: "Hello" (indices 0-4)
        assert!(clusters[0].contains(&0));
        assert!(clusters[0].contains(&1));
        assert!(clusters[0].contains(&2));
        assert!(clusters[0].contains(&3));
        assert!(clusters[0].contains(&4));

        // Second cluster: "World" (indices 5-9)
        assert!(clusters[1].contains(&5));
        assert!(clusters[1].contains(&6));
        assert!(clusters[1].contains(&7));
        assert!(clusters[1].contains(&8));
        assert!(clusters[1].contains(&9));
    }

    // PDX-2 (liteparse report): char clustering was O(n²) (BFS scanning all
    // unvisited chars per frontier member), making dense pages quadratic. The
    // sort-then-group rewrite is O(n log n). This guard clusters a large input
    // (50 words × 5 chars across 50 lines = 2500 chars); pre-fix this was
    // millions of inner-loop iterations, post-fix it returns promptly and with
    // the correct cluster count. A plain wall-clock assert would be flaky on a
    // shared CI box, so we pin correctness on a large input — a quadratic
    // regression would manifest as a hang well inside the test timeout.
    #[test]
    fn test_pdx2_clustering_scales_on_large_input() {
        let mut chars = Vec::new();
        let words = 50usize;
        let lines = 50usize;
        for line in 0..lines {
            let y = line as f32 * 20.0;
            for w in 0..words {
                // Each word: 5 glyphs at ~11pt pitch, words separated by a big gap.
                let word_x0 = w as f32 * 80.0;
                for g in 0..5 {
                    chars.push(mock_char('a', word_x0 + g as f32 * 11.0, y));
                }
            }
        }
        assert_eq!(chars.len(), words * lines * 5);

        let clusters = cluster_chars_into_words(&chars, 20.0);

        // Exactly one cluster per word per line — no cross-word or cross-line merges.
        assert_eq!(
            clusters.len(),
            words * lines,
            "PDX-2 regression: expected {} word clusters, got {}",
            words * lines,
            clusters.len()
        );
        assert!(
            clusters.iter().all(|c| c.len() == 5),
            "PDX-2 regression: every word cluster should contain its 5 glyphs"
        );
    }

    #[test]
    fn test_cluster_words_empty() {
        let words: Vec<TextBlock> = vec![];
        let clusters = cluster_words_into_lines(&words, 5.0);
        assert_eq!(clusters.len(), 0);
    }

    #[test]
    fn test_cluster_words_single() {
        let chars = vec![mock_char('A', 0.0, 0.0)];
        let word = TextBlock::from_chars(chars);
        let words = vec![word];

        let clusters = cluster_words_into_lines(&words, 5.0);
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0], vec![0]);
    }

    #[test]
    fn test_cluster_words_into_lines() {
        // Two lines: "Hello World" on line 1, "Foo Bar" on line 2.
        // Gap kept under the font-relative column threshold
        // (`line_break_gap_pt(12.0)` = 36 pt) so these read as ordinary
        // same-line word spacing rather than a column boundary.
        let word1 = TextBlock::from_chars(vec![mock_char('H', 0.0, 0.0)]);
        let word2 = TextBlock::from_chars(vec![mock_char('W', 20.0, 1.0)]); // Same line
        let word3 = TextBlock::from_chars(vec![mock_char('F', 0.0, 30.0)]); // Different line
        let word4 = TextBlock::from_chars(vec![mock_char('B', 20.0, 31.0)]); // Same as word3

        let words = vec![word1, word2, word3, word4];
        let lines = cluster_words_into_lines(&words, 5.0);

        // Should have 2 lines
        assert_eq!(lines.len(), 2);

        // Verify clustering - Y-descending order
        // Line 1: words 2 and 3 (y=30)
        assert!(lines[0].contains(&2));
        assert!(lines[0].contains(&3));

        // Line 2: words 0 and 1 (y=0)
        assert!(lines[1].contains(&0));
        assert!(lines[1].contains(&1));
    }

    #[test]
    fn test_words_sorted_by_x_in_line() {
        // Create words in reverse order (right to left) on same line
        // Using realistic word spacing (< 36pt font-relative column gap threshold)
        let word1 = TextBlock::from_chars(vec![mock_char('W', 40.0, 0.0)]); // "World" at x=40
        let word2 = TextBlock::from_chars(vec![mock_char('H', 0.0, 1.0)]); // "Hello" at x=0

        let words = vec![word1, word2];
        let lines = cluster_words_into_lines(&words, 5.0);

        assert_eq!(lines.len(), 1);
        // Should be sorted: index 1 (x=0) before index 0 (x=40)
        assert_eq!(lines[0], vec![1, 0]);
    }

    /// A 3-column row whose words are wide enough that the inter-column
    /// gap shrinks to 40pt (under the old flat 50pt split threshold, so it
    /// wrongly merged into one line-cluster) must still split into 3
    /// separate clusters — same as a header row above it with shorter
    /// words and a 70pt gap, which always split correctly. Mirrors the
    /// `form_row_line_split.pdf` repro: a label row splits per-cell while
    /// the value row directly below it (same columns, narrower gap) was
    /// wrongly merged into a single line.
    #[test]
    fn test_column_gap_threshold_is_font_relative_not_flat() {
        fn word_spanning(start_x: f32, width: f32, y: f32) -> TextBlock {
            let count = (width / 10.0).round() as i32;
            let chars = (0..count)
                .map(|i| mock_char('X', start_x + i as f32 * 10.0, y))
                .collect();
            TextBlock::from_chars(chars)
        }

        // Header row: narrow words, 90pt column step -> 70pt gap.
        let header = vec![
            word_spanning(0.0, 20.0, 700.0),
            word_spanning(90.0, 20.0, 700.0),
            word_spanning(180.0, 20.0, 700.0),
        ];
        let header_lines = cluster_words_into_lines(&header, 5.0);
        assert_eq!(header_lines.len(), 3, "narrow-word header row should split into 3 cells");

        // Value row: wide words, same 90pt column step -> 40pt gap (under
        // the old flat 50pt threshold but over the new font-relative one).
        let value = vec![
            word_spanning(0.0, 50.0, 600.0),
            word_spanning(90.0, 50.0, 600.0),
            word_spanning(180.0, 50.0, 600.0),
        ];
        let value_lines = cluster_words_into_lines(&value, 5.0);
        assert_eq!(
            value_lines.len(),
            3,
            "wide-word value row with the same column gutters must also split into 3 cells, \
             not merge into 1 just because its words are wider"
        );
    }
}
