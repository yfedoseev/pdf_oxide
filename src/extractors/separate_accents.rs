//! Accents drawn as glyphs of their own, attached to the letter under them.
//!
//! TeX has no precomposed glyph for `\hat D`, `\tilde x` or (in its OT1
//! fonts) `\'U`: it draws the accent, raised over the column the letter will
//! occupy, then the letter — and, rarely, the other way round. The text layer
//! then carries two runs where a reader sees one letter, and the raised one
//! is on no baseline the line's other runs share. Laid out as two runs, the
//! accent took the line's row and the letter, refused the space the accent
//! held, was read after the whole line (`Let ˆ denoteD`).
//!
//! The accent is attached to its letter here, in content-stream order and
//! before any row or reading-order decision, so it never becomes a run of
//! its own. pdftotext composes such a pair the same way (base, then the
//! combining mark); MuPDF and pdf.js keep the two glyphs in stream order.
//!
//! Unicode decides first, geometry second. Only a glyph that *is* an accent
//! can be one: a spacing diacritic, or a combining mark. A minus, a digit or
//! a letter set over another glyph — a fraction's numerator, a superscript,
//! `r − s` kerned tight — never is. Then the accent must be drawn right
//! before or right after the letter, at its size, near its baseline, with the
//! middle of its advance over the letter's advance. Anything else is left
//! exactly where the producer drew it.

use crate::model::TextSpan;
use unicode_normalization::UnicodeNormalization;

/// The combining mark a glyph stands for when it is drawn as an accent, or
/// `None` when it is no accent.
///
/// The spacing diacritics are the Latin-1 and Spacing Modifier Letters
/// forms a font's glyph names map to (`circumflex` → U+02C6, `acute` →
/// U+00B4 under the Adobe Glyph List, ISO 32000-1:2008 §9.10.2); a combining
/// mark (U+0300–U+036F, and U+20D7 for a vector arrow) is its own combining
/// form. The ASCII `^` and `~` are never accents: they are characters of code
/// and of formulas. The ASCII grave U+0060 is the AGL's `grave`, which is how
/// a TeX text font names its grave accent, so it counts — except in a
/// monospaced font, where it is a backtick.
pub(crate) fn combining_form(c: char, monospace: bool) -> Option<char> {
    Some(match c {
        '\u{0060}' if !monospace => '\u{0300}',
        '\u{00A8}' => '\u{0308}',
        '\u{00AF}' | '\u{02C9}' => '\u{0304}',
        '\u{00B4}' | '\u{02CA}' => '\u{0301}',
        '\u{02CB}' => '\u{0300}',
        '\u{00B8}' => '\u{0327}',
        '\u{02C6}' => '\u{0302}',
        '\u{02C7}' => '\u{030C}',
        '\u{02D8}' => '\u{0306}',
        '\u{02D9}' => '\u{0307}',
        '\u{02DA}' => '\u{030A}',
        '\u{02DC}' => '\u{0303}',
        '\u{02DD}' => '\u{030B}',
        '\u{0300}'..='\u{036F}' | '\u{20D7}' => c,
        _ => return None,
    })
}

/// Text render modes 3 and 7 paint nothing (§9.3.6): an OCR layer's boxes
/// are a recogniser's estimates, and a lone glyph overlapping a word there is
/// no accent drawn over it.
fn invisible(s: &TextSpan) -> bool {
    matches!(s.render_mode, 3 | 7)
}

fn horizontal(s: &TextSpan) -> bool {
    s.wmode == 0 && s.rotation_degrees == 0.0
}

/// The baseline, with the text rise (§9.3.7, `text_rise` is `Ts` ÷ size)
/// taken back out.
fn baseline(s: &TextSpan) -> f32 {
    let rise = if s.text_rise.is_finite() {
        s.text_rise * s.font_size
    } else {
        0.0
    };
    s.bbox.y - rise
}

/// The advance box `[x0, x1]` of the cluster `b..end` of a span's chars (a
/// glyph and the marks already on it, which advance nothing).
///
/// The first glyph begins at the span's origin and the last ends where the
/// span's advance ends, which already carries any kerning inside the span;
/// those are the only two glyphs an accent can be attached to.
fn cluster_box(s: &TextSpan, n: usize, (b, end): (usize, usize)) -> Option<(f32, f32)> {
    let w: f32 = if s.char_widths.len() == n {
        s.char_widths[b..end].iter().sum()
    } else if b == 0 && end == n {
        s.bbox.width
    } else {
        return None;
    };
    let (x, total) = (s.bbox.x, s.bbox.width);
    if !(w.is_finite() && x.is_finite() && total.is_finite()) {
        return None;
    }
    if b == 0 {
        Some((x, x + w))
    } else {
        Some((x + total - w, x + total))
    }
}

/// The middle of an accent span's advance: its one glyph's, past any blank
/// before it.
fn accent_mid(accent: &TextSpan) -> Option<f32> {
    let n = accent.text.chars().count();
    let (before, w) = if accent.char_widths.len() == n {
        let lead = accent
            .text
            .chars()
            .take_while(|c| c.is_whitespace())
            .count();
        (accent.char_widths[..lead].iter().sum::<f32>(), accent.char_widths[lead])
    } else if n == 1 {
        (0.0, accent.bbox.width)
    } else {
        return None;
    };
    let mid = accent.bbox.x + before + w / 2.0;
    mid.is_finite().then_some(mid)
}

fn is_mark(c: char) -> bool {
    unicode_normalization::char::is_combining_mark(c)
}

/// A letter or number that is not itself a mark: what an accent sits on.
fn is_base(c: char) -> bool {
    c.is_alphanumeric() && !is_mark(c)
}

/// Where in `base` the accent would go: the char index of the base glyph and
/// the end of its cluster (the base and the marks already on it).
fn cluster(chars: &[char], first: bool) -> Option<(usize, usize)> {
    if chars.is_empty() {
        return None;
    }
    if first {
        let b = 0;
        let end = 1 + chars[1..].iter().take_while(|&&c| is_mark(c)).count();
        Some((b, end))
    } else {
        let marks = chars.iter().rev().take_while(|&&c| is_mark(c)).count();
        let b = chars.len().checked_sub(marks + 1)?;
        Some((b, chars.len()))
    }
}

/// How far the accent's middle is from the middle of the glyph it would
/// sit on, or `None` when the pair fails any of the tests.
fn fit(accent: &TextSpan, base: &TextSpan, first: bool) -> Option<f32> {
    if invisible(accent) || invisible(base) || !horizontal(accent) || !horizontal(base) {
        return None;
    }
    let (fa, fb) = (accent.font_size, base.font_size);
    if !(fa.is_finite() && fb.is_finite() && fa > 0.0 && fb > 0.0) {
        return None;
    }
    // The accent comes from the text font and the letter often from the math
    // italic, but both at the text size.
    let ratio = fa / fb;
    if !(0.8..=1.25).contains(&ratio) {
        return None;
    }
    // A capital or ascender raises the accent by its height over the
    // x-height, at most about 0.3 em; a cedilla sits at or below the line.
    // A glyph further off belongs to another line.
    let dy = baseline(accent) - baseline(base);
    if dy.is_nan() || dy.abs() > 0.45 * fb {
        return None;
    }
    let chars: Vec<char> = base.text.chars().collect();
    let (b, end) = cluster(&chars, first)?;
    if !is_base(chars[b]) {
        return None;
    }
    let (x0, x1) = cluster_box(base, chars.len(), (b, end))?;
    let mid = accent_mid(accent)?;
    // The middle of the accent's advance over the letter's advance, widened
    // by a tenth of an em each side. The math italic skew moves a hat right
    // by up to 0.45 of a narrow letter's advance from its middle; it never
    // leaves the letter's box.
    let slack = 0.1 * fb;
    if mid < x0 - slack || mid > x1 + slack {
        return None;
    }
    Some((mid - (x0 + x1) / 2.0).abs())
}

/// Put `mark` on the base glyph's cluster in `base` (its first glyph when
/// `first`, else its last) and compose it where Unicode has a precomposed
/// letter (`U` + U+0301 → `Ú`). The base keeps its box and its advance: the
/// accent adds no width to the line.
fn attach(base: &mut TextSpan, mark: char, first: bool) {
    let chars: Vec<char> = base.text.chars().collect();
    let Some((b, end)) = cluster(&chars, first) else {
        return;
    };
    let mut joined: Vec<char> = chars[b..end].to_vec();
    joined.push(mark);
    let composed: Vec<char> = joined.into_iter().nfc().collect();
    let widths_fit = base.char_widths.len() == chars.len();
    let offsets_fit = base.char_x_offsets.len() == chars.len();
    let mut text: Vec<char> = chars[..b].to_vec();
    text.extend_from_slice(&composed);
    text.extend_from_slice(&chars[end..]);
    base.text = text.into_iter().collect();
    // One advance per char (§9.4.4): the cluster's whole advance on its
    // first char, nothing on the marks after it.
    let respread = |v: &mut Vec<f32>, total: f32| {
        let rest = v.split_off(end);
        v.truncate(b);
        v.push(total);
        v.extend(std::iter::repeat_n(0.0, composed.len() - 1));
        v.extend(rest);
    };
    if widths_fit {
        let w: f32 = base.char_widths[b..end].iter().sum();
        respread(&mut base.char_widths, w);
    }
    // The cluster folded into one letter stands at the letter's origin; a
    // mark kept beside its letter has no origin of its own there, and the run
    // carries none: given the letter's, the mark's box opened before the
    // letter's and text ordered by glyph put the mark first.
    if offsets_fit && composed.len() == 1 {
        let x = base.char_x_offsets[b];
        let rest = base.char_x_offsets.split_off(end);
        base.char_x_offsets.truncate(b);
        base.char_x_offsets
            .extend(std::iter::repeat_n(x, composed.len()));
        base.char_x_offsets.extend(rest);
    } else {
        base.char_x_offsets.clear();
    }
}

/// The neighbour of span `a` in stream order on one side, past spans already
/// attached and past one blank span.
fn neighbour(spans: &[TextSpan], gone: &[bool], a: usize, forward: bool) -> Option<usize> {
    let mut i = a;
    let mut skipped = 0;
    loop {
        i = if forward {
            (i + 1 < spans.len()).then_some(i + 1)?
        } else {
            i.checked_sub(1)?
        };
        if gone[i] {
            continue;
        }
        if spans[i].text.chars().all(char::is_whitespace) {
            skipped += 1;
            if skipped > 1 {
                return None;
            }
            continue;
        }
        return Some(i);
    }
}

/// Whether the mark put on the base's first glyph (`first`) or last glyph
/// left the span ending in a glyph with an accent set above it.
fn raises_end(base: &TextSpan, mark: char, first: bool) -> bool {
    let ends_span = !first || {
        let chars: Vec<char> = base.text.chars().collect();
        cluster(&chars, true).is_some_and(|(_, end)| end == chars.len())
    };
    ends_span && unicode_normalization::char::canonical_combining_class(mark) == 230
}

/// An accent that ends a longer run, attached to the first glyph of the run
/// after it.
///
/// A run is cut where the font changes, not where the pen moves: a `Tm`
/// that lands on the same line continues the run (`flush_tj_span_buffer`), so
/// TeX's `(\hat\tau` — `(` and the hat both from the text font, the `τ` from
/// the math italic — reaches here as `(ˆ` and `τ`. The hat is the run's last
/// glyph, and the letter it is drawn over begins the next run.
fn attach_trailing_accent(
    spans: &mut [TextSpan],
    a: usize,
    gone: &[bool],
) -> Option<(usize, char)> {
    let s = &spans[a];
    let chars: Vec<char> = s.text.chars().collect();
    let n = chars.len();
    if n < 2 || s.char_widths.len() != n {
        return None;
    }
    // A combining mark at the end of a run is already on the glyph before
    // it (Unicode puts a mark after its base); only a spacing accent is a
    // glyph of its own.
    if is_mark(chars[n - 1]) {
        return None;
    }
    let mark = combining_form(chars[n - 1], s.is_monospace)?;
    let w = s.char_widths[n - 1];
    let mut accent = s.clone();
    accent.text = chars[n - 1].to_string();
    accent.char_widths = vec![w];
    accent.char_x_offsets.clear();
    accent.bbox.x = s.bbox.x + s.bbox.width - w;
    accent.bbox.width = w;
    let b = neighbour(spans, gone, a, true)?;
    fit(&accent, &spans[b], true)?;
    attach(&mut spans[b], mark, true);
    let s = &mut spans[a];
    s.text.pop();
    s.char_widths.pop();
    s.bbox.width -= w;
    if s.char_x_offsets.len() == n {
        s.char_x_offsets.pop();
    } else {
        s.char_x_offsets.clear();
    }
    Some((b, mark))
}

/// Attach every accent drawn as a span of its own to the letter it is drawn
/// over, and drop the accent's span. `spans` is in content-stream order.
///
/// The letter is the first glyph of the next span or the last glyph of the
/// previous one (a blank span between them is passed over): TeX draws the
/// accent immediately before its letter, or immediately after it. Adjacency
/// is what keeps a hat from pairing with a letter of the line above or below
/// that happens to sit under it.
///
/// Returns, for each span left, whether its last glyph took an accent set
/// above it: TeX raises a superscript over such a letter higher than over a
/// bare one, and `snap_superscript_baselines` has to know that.
pub(crate) fn attach_separately_drawn_accents(spans: &mut Vec<TextSpan>) -> Vec<bool> {
    let mut gone = vec![false; spans.len()];
    let mut raised_end = vec![false; spans.len()];
    for a in 0..spans.len() {
        let mark = {
            let s = &spans[a];
            let mut it = s.text.trim().chars();
            match (it.next(), it.next()) {
                (Some(c), None) => combining_form(c, s.is_monospace),
                _ => None,
            }
        };
        let Some(mark) = mark else {
            if let Some((b, mark)) = attach_trailing_accent(spans, a, &gone) {
                raised_end[b] = raises_end(&spans[b], mark, true);
            }
            continue;
        };
        let after = neighbour(spans, &gone, a, true)
            .and_then(|n| Some((n, true, fit(&spans[a], &spans[n], true)?)));
        let before = neighbour(spans, &gone, a, false)
            .and_then(|p| Some((p, false, fit(&spans[a], &spans[p], false)?)));
        // A combining mark with no advance of its own, drawn where one glyph
        // ends and the next begins, follows the glyph that ends there: Unicode
        // puts a mark after its base, and a font may set a mark below at its
        // base's right edge (the outline lies left of the mark's origin). The
        // next glyph is the base only where its middle is clearly nearer, by
        // more than the tenth of an em the fit already allows.
        let follows_its_base = {
            let s = &spans[a];
            let mut it = s.text.trim().chars();
            it.next().is_some_and(is_mark) && s.bbox.width <= 0.01
        };
        let best = match (after, before) {
            (Some(x), Some(y)) if follows_its_base => {
                Some(if x.2 + 0.1 * spans[a].font_size < y.2 {
                    x
                } else {
                    y
                })
            },
            (Some(x), Some(y)) => Some(if y.2 < x.2 { y } else { x }),
            (x, y) => x.or(y),
        };
        if let Some((b, first, _)) = best {
            attach(&mut spans[b], mark, first);
            gone[a] = true;
            if raises_end(&spans[b], mark, first) {
                raised_end[b] = true;
            }
        }
    }
    let raised_end = raised_end
        .into_iter()
        .zip(&gone)
        .filter(|&(_, &g)| !g)
        .map(|(r, _)| r)
        .collect();
    let mut it = gone.into_iter();
    spans.retain(|_| !it.next().unwrap_or(false));
    raised_end
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Rect;

    fn span(text: &str, x: f32, y: f32, widths: &[f32], fs: f32) -> TextSpan {
        TextSpan {
            text: text.to_string(),
            bbox: Rect::new(x, y, widths.iter().sum(), fs),
            font_size: fs,
            char_widths: widths.to_vec(),
            ..Default::default()
        }
    }

    /// A zero-width dot below drawn at the right edge of its base, where the
    /// next letter begins, is the base's: a mark follows its base.
    #[test]
    fn test_a_zero_width_mark_at_a_glyph_boundary_goes_on_the_glyph_before_it() {
        let mut spans = vec![
            span("Man", 78.0, 700.0, &[8.0, 4.76, 5.5], 11.0),
            span("\u{0323}", 96.26, 700.5, &[0.0], 11.0),
            span("d", 96.26, 700.0, &[5.36], 11.0),
            span("\u{0323}", 101.62, 700.5, &[0.0], 11.0),
            span("ala", 101.62, 700.0, &[4.8, 2.7, 4.8], 11.0),
        ];
        attach_separately_drawn_accents(&mut spans);
        assert_eq!(spans.len(), 3);
        assert_eq!(spans[0].text, "Ma\u{1E47}");
        assert_eq!(spans[1].text, "\u{1E0D}");
        assert_eq!(spans[2].text, "ala");
    }

    #[test]
    fn test_accent_drawn_before_its_letter_goes_on_the_letter() {
        let mut spans = vec![
            span("Let ", 100.0, 700.0, &[8.0, 6.7, 3.3, 3.3], 12.0),
            span("\u{02C6}", 123.7, 703.0, &[4.0], 12.0),
            span("D", 121.3, 700.0, &[8.7], 12.0),
        ];
        let raised_end = attach_separately_drawn_accents(&mut spans);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[1].text, "D\u{0302}");
        assert_eq!(spans[1].char_widths, vec![8.7, 0.0]);
        assert_eq!(raised_end, vec![false, true], "the D ends its run, hat on it");
    }

    /// An accent set on a letter it has no precomposed form with stays beside
    /// it as a combining mark, and the letter's run then carries no origins;
    /// one folded into its letter keeps the letter's origin. Given the
    /// letter's, the kept mark's box opened before the letter's and the text
    /// put the mark first.
    #[test]
    fn test_an_accent_kept_beside_its_letter_leaves_its_run_without_origins() {
        for (letter, folded) in [("D", None), ("e", Some("\u{00EA}"))] {
            let mut base = span(letter, 121.3, 700.0, &[8.7], 12.0);
            base.char_x_offsets = vec![121.3];
            let mut spans = vec![
                span("Let ", 100.0, 700.0, &[8.0, 6.7, 3.3, 3.3], 12.0),
                span("\u{02C6}", 123.7, 703.0, &[4.0], 12.0),
                base,
            ];
            attach_separately_drawn_accents(&mut spans);
            let run = &spans[1];
            match folded {
                Some(text) => {
                    assert_eq!(run.text, text);
                    assert_eq!(run.char_x_offsets, vec![121.3]);
                },
                None => {
                    assert_eq!(run.text, "D\u{0302}");
                    assert!(run.char_x_offsets.is_empty(), "{:?}", run.char_x_offsets);
                },
            }
        }
    }

    #[test]
    fn test_accent_drawn_after_its_letter_goes_on_the_letter() {
        let mut spans = vec![
            span("Ul", 100.0, 700.0, &[8.7, 2.7], 12.0),
            span("\u{00B4}", 99.0, 703.0, &[4.0], 12.0),
        ];
        // The acute is over the `l`'s neighbour, not the `l`: no pair.
        attach_separately_drawn_accents(&mut spans);
        assert_eq!(spans.len(), 2);
        let mut spans = vec![
            span("U", 100.0, 700.0, &[8.7], 12.0),
            span("\u{00B4}", 102.3, 703.0, &[4.0], 12.0),
        ];
        attach_separately_drawn_accents(&mut spans);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].text, "\u{00DA}");
        assert_eq!(spans[0].char_widths, vec![8.7]);
    }

    #[test]
    fn test_an_accent_on_a_runs_first_letter_does_not_raise_its_end() {
        // `´` then `Ulfar`: the run ends in `r`, which carries nothing.
        let mut spans = vec![
            span("\u{00B4}", 102.3, 703.0, &[4.0], 12.0),
            span("Ulfar", 100.0, 700.0, &[8.7, 2.7, 3.3, 6.7, 4.0], 12.0),
        ];
        let raised_end = attach_separately_drawn_accents(&mut spans);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].text, "\u{00DA}lfar");
        assert_eq!(raised_end, vec![false]);
    }

    #[test]
    fn test_an_accent_ending_a_run_goes_on_the_next_runs_letter() {
        // `(\hat\tau`: the hat glued to the `(` before it, the `τ` next.
        let mut spans = vec![
            span("(\u{02C6}", 410.9, 434.6, &[3.9, 5.0], 10.0),
            span("\u{03C4},", 414.7, 434.6, &[4.4, 2.8], 10.0),
        ];
        attach_separately_drawn_accents(&mut spans);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].text, "(");
        assert_eq!(spans[0].char_widths, vec![3.9]);
        assert!((spans[0].bbox.width - 3.9).abs() < 1e-4);
        assert_eq!(spans[1].text, "\u{03C4}\u{0302},");
    }

    #[test]
    fn test_a_mark_already_on_its_letter_stays_there() {
        // The hat goes on the `D`; the `D̂` run then ends in a combining
        // mark, which is on the `D` and not an accent of the `m` after it.
        let mut spans = vec![
            span("\u{02C6}", 102.3, 703.0, &[4.0], 12.0),
            span("D", 100.0, 700.0, &[8.7], 12.0),
            span("ments", 108.7, 700.0, &[10.0, 6.7, 6.7, 3.3, 6.0], 12.0),
        ];
        attach_separately_drawn_accents(&mut spans);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].text, "D\u{0302}");
        assert_eq!(spans[1].text, "ments");
    }

    #[test]
    fn test_ascii_caret_and_minus_are_never_accents() {
        for c in ["^", "~", "\u{2212}", "2"] {
            let mut spans = vec![
                span(c, 102.3, 703.0, &[4.0], 12.0),
                span("y", 100.0, 700.0, &[8.7], 12.0),
            ];
            attach_separately_drawn_accents(&mut spans);
            assert_eq!(spans.len(), 2, "{c:?} is no accent");
        }
    }

    #[test]
    fn test_a_backtick_in_a_monospaced_font_is_no_grave() {
        let mut spans = vec![
            span("`", 102.3, 703.0, &[4.0], 12.0),
            span("y", 100.0, 700.0, &[8.7], 12.0),
        ];
        spans[0].is_monospace = true;
        attach_separately_drawn_accents(&mut spans);
        assert_eq!(spans.len(), 2);
        spans[0].is_monospace = false;
        attach_separately_drawn_accents(&mut spans);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].text, "\u{1EF3}");
    }

    #[test]
    fn test_an_invisible_accent_is_not_attached() {
        let mut spans = vec![
            span("\u{02C6}", 102.3, 703.0, &[4.0], 12.0),
            span("D", 100.0, 700.0, &[8.7], 12.0),
        ];
        spans[0].render_mode = 3;
        attach_separately_drawn_accents(&mut spans);
        assert_eq!(spans.len(), 2);
    }

    #[test]
    fn test_two_accents_on_one_letter_both_attach() {
        // Vietnamese `ế` drawn as `e`, then a circumflex, then an acute.
        let mut spans = vec![
            span("e", 100.0, 700.0, &[6.7], 12.0),
            span("\u{02C6}", 101.4, 700.0, &[4.0], 12.0),
            span("\u{00B4}", 101.4, 702.0, &[4.0], 12.0),
        ];
        attach_separately_drawn_accents(&mut spans);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].text, "\u{1EBF}");
        assert_eq!(spans[0].char_widths, vec![6.7]);
    }
}
