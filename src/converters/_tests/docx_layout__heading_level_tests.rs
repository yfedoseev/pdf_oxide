use super::*;

fn span(text: &str, size: f32) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        font_size: size,
        ..Default::default()
    }
}

/// The modal-body-size histogram inside `annotate_heading_levels` ties
/// 3-to-3 between 10 pt and 20 pt **by span count**. `max_by_key` over the
/// backing `HashMap` returned whichever bucket the per-process-randomized
/// iteration order visited last, so the body size — and therefore every
/// heading/body ratio — flapped between runs.
///
/// **Under character-mass weighting this is no longer a tie**, and that is
/// worth saying rather than quietly leaving the name: the three body spans
/// carry 45 characters against the three headings' 35, so 10 pt wins
/// outright and the tie-break is not consulted. The determinism this test
/// was written for still holds, by a route that does not need a tie-break
/// at all — which is the point of #1170a. The tie-break's own direction is
/// pinned by `a_true_mass_tie_resolves_to_the_larger_size` below.
#[test]
fn modal_body_size_is_decided_by_character_mass() {
    let mut spans = vec![
        span("Chapter One", 20.0),
        span("Chapter Two", 20.0),
        span("Chapter Three", 20.0),
        span("Some body text", 10.0),
        span("More body text", 10.0),
        span("Further body text", 10.0),
    ];
    annotate_heading_levels(&mut spans);
    for s in spans.iter().take(3) {
        assert_eq!(
            s.heading_level,
            Some(1),
            "20 pt span against a 10 pt body must be an H1: {:?}",
            s.text
        );
    }
    for s in spans.iter().skip(3) {
        assert_eq!(s.heading_level, None, "body-size span must not be a heading: {:?}", s.text);
    }
}

/// A footnote must not turn its page's body text into a heading.
///
/// #1170a's reproducer, with the counts made **unequal on purpose** so the
/// weighting is what decides it and not the tie-break.
///
/// One 11 pt body paragraph against *two* short 9 pt footnotes: by span
/// count 9 pt wins 2–1 outright, and the body's ratio becomes 11/9 = 1.22 —
/// over the 1.15 threshold — so the body paragraph is emitted as a
/// **Heading 3**, on every run. By character mass the paragraph outweighs
/// both notes together and 11 pt is the body size.
///
/// The issue's own version of this is a 1–1 tie, which the tie-break would
/// also fix; that case is `a_true_mass_tie_resolves_to_the_larger_size`.
/// Separating them is what makes each assertion attributable to one change.
/// Verified by perturbation: restoring `+= 1` reds this and leaves the
/// tie-break test green.
#[test]
fn test_footnote_does_not_make_the_body_a_heading() {
    // The body span must itself pass `looks_like_heading_text`, or the
    // assertion holds for a reason unrelated to the size vote — a long
    // sentence ending in a period is rejected as a heading candidate
    // outright, and an earlier version of this test passed vacuously that
    // way. So: under 120 characters, no terminal period, and still heavier
    // than both footnotes together.
    let body = "A paragraph of running text with no terminal punctuation";
    assert!(
        looks_like_heading_text(body),
        "premise: the body span must be a heading *candidate*, or the size \
             vote is never consulted for it"
    );
    let mut spans = vec![
        span(body, 11.0),
        span("1. See note.", 9.0),
        span("2. Another.", 9.0),
    ];
    assert!(
        spans[1].text.chars().count() + spans[2].text.chars().count()
            < spans[0].text.chars().count(),
        "premise: two footnote spans outnumber the body span but weigh less"
    );
    annotate_heading_levels(&mut spans);
    assert_eq!(
        spans[0].heading_level, None,
        "the body paragraph is the page's body text, not a Heading 3 — \
             two footnote spans outnumber it and cannot outweigh it"
    );
    for note in &spans[1..] {
        assert_eq!(
            note.heading_level, None,
            "and a footnote is smaller than the body, so it is not a \
                 heading either: {:?}",
            note.text
        );
    }
}

/// The genuine heading case must still work — the control that says the
/// mass weighting did not simply stop finding headings.
#[test]
fn test_real_heading_over_a_body_paragraph_is_still_a_heading() {
    let mut spans = vec![
        span("Chapter One", 22.0),
        span(
            "This is an ordinary paragraph of body text that runs on for a \
                 while, as body text does.",
            11.0,
        ),
    ];
    annotate_heading_levels(&mut spans);
    assert_eq!(spans[0].heading_level, Some(1), "22/11 = 2.0 is an H1");
    assert_eq!(spans[1].heading_level, None);
}

/// When the mass really is equal, the larger size wins — and the choice is
/// deterministic, which is what the tie-break exists for.
///
/// The direction is the opposite of the span-counting version's. A tie that
/// survives mass weighting means two sizes carrying the same number of
/// characters, which is the body-and-notes shape far more often than the
/// body-and-headings one. Picking the smaller there makes the body a
/// heading; picking the larger makes the notes body text, which is the
/// milder error.
#[test]
fn test_true_mass_tie_resolves_to_the_larger_size() {
    // Two spans of exactly equal length at 9 pt and 11 pt.
    let mut spans = vec![span("aaaaaaaaaa", 11.0), span("bbbbbbbbbb", 9.0)];
    annotate_heading_levels(&mut spans);
    assert_eq!(
        spans[0].heading_level, None,
        "11 pt is the body size, so the 11 pt span is body text"
    );

    // Stated again as the ratio the choice controls: with 11 pt as body, a
    // 9 pt span is ratio 0.82 and cannot be a heading. Had the tie resolved
    // to 9 pt, the 11 pt span would be ratio 1.22 and become an H3.
    let mut probe = vec![
        span("aaaaaaaaaa", 11.0),
        span("bbbbbbbbbb", 9.0),
        span("A heading here", 11.0),
    ];
    annotate_heading_levels(&mut probe);
    assert_eq!(
        probe[2].heading_level, None,
        "an 11 pt span is body text against an 11 pt body size"
    );
}

/// The tie-break must not disturb the ordinary case: a clear modal size
/// stays the body size regardless of the tie direction.
#[test]
fn unique_modal_body_size_is_unaffected_by_tie_break() {
    let mut spans = vec![
        span("Chapter One", 20.0),
        span("Some body text", 10.0),
        span("More body text", 10.0),
        span("Further body text", 10.0),
    ];
    annotate_heading_levels(&mut spans);
    assert_eq!(spans[0].heading_level, Some(1));
}
