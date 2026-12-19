//! `tests/` gets its first order-sensitive assertion.
//!
//! ## The gap this closes, stated as a proof
//!
//! The release sweep's primary correctness gate is `1 − symmetric_jaccard` over
//! token sets. Set distance is **permutation-invariant**: permuting every word
//! in a document changes it by *exactly zero*. So the gate cannot detect a
//! reading-order defect however long it runs — not a threshold-calibration
//! problem, an impossibility.
//!
//! Measures the cost: applying the identical construction to *sequence*
//! instead of set flags 45 documents on `head`, **29 of which the token gate
//! misses entirely**. And an earlier report has the sharpest single instance —
//! `IA_01021812.pdf` at 0.014 content distance (98.6% the same tokens) and
//! 0.225 sequence distance (22.5% sequence agreement) across 86,991
//! characters, panel unanimous, **not flagged**.
//!
//! ## Why the fix lands here and not in the harness
//!
//! Both gates live in the sweep harness (`harness/panel_static.py`,
//! `vNext/scripts/`), which is **not in this checkout** — so the second gate
//! itself cannot be written from here. What an earlier report also found is a fact about
//! this repository, and it is the actionable half:
//!
//! > `tests/` has no order-sensitive assertion either. `git grep -l
//! > "lcs\\|kendall" -- tests/ tools/` returns one hit, and it is a PDF fixture
//! > filename, not code. Every text assertion in `tests/` is either an exact
//! > string or a subsequence relation between two of our own surfaces.
//!
//! Confirmed on this tree. An exact-string assertion is order-sensitive but
//! brittle and local; a subsequence relation between two of *our* surfaces
//! (`test_differential_text_surfaces.rs`) says they agree, not that either is
//! right. Neither measures how wrong an order is.
//!
//! So this file supplies two things `tests/` did not have: an **LCS ratio** over
//! token sequences, and fixtures whose correct order is known **by
//! construction** — because the test chooses where every run is drawn, so what
//! a reader sees is not in question.
//!
//! `test_a_permutation_is_invisible_to_a_set_metric` is the one that matters
//! most: it needs no PDF and asserts the impossibility directly, so the reason
//! this file exists cannot rot into folklore.
//!
//! ## What it found, which was a defect in itself
//!
//! On its first three runs this file reported a two-column page reading
//! row-major at 0.562–0.667 sequence agreement, while the set metric reported a
//! perfect 1.000 — which looked precisely like the F-058 class an earlier report names.
//!
//! It was wrong. Every one of those fixtures had **no gutter**: first two narrow
//! marker words 260 pt apart (a sparse table, not a page), then two runs of
//! prose that overlapped by 88 pt. The reading-order code was correct
//! throughout; both a dense and a sparse two-column page read column-major once
//! the fixture actually had two columns.
//!
//! `test_two_column_spans_do_not_overlap` measures the rendered geometry and
//! fails if the columns are not columns, so a fourth version cannot repeat it.
//! **A fixture that asserts its own premise cannot lie about it.** That is the
//! durable lesson here, and it cost three iterations to learn in this one file.

use pdf_oxide::document::PdfDocument;

/// Longest-common-subsequence length of two token sequences.
fn lcs_len(a: &[&str], b: &[&str]) -> usize {
    let mut prev = vec![0usize; b.len() + 1];
    let mut cur = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            cur[j] = if a[i - 1] == b[j - 1] {
                prev[j - 1] + 1
            } else {
                prev[j].max(cur[j - 1])
            };
        }
        std::mem::swap(&mut prev, &mut cur);
        cur.iter_mut().for_each(|v| *v = 0);
    }
    prev[b.len()]
}

/// Sequence agreement in `0.0..=1.0`: `2·LCS / (|a| + |b|)`.
///
/// 1.0 only when the two sequences are equal. Unlike a set metric this falls
/// with every transposition, which is the whole point.
fn lcs_ratio(a: &[&str], b: &[&str]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    2.0 * lcs_len(a, b) as f64 / (a.len() + b.len()) as f64
}

/// Jaccard similarity of two token sequences read as sets — the sweep's gate,
/// reproduced here only to demonstrate what it cannot see.
fn set_similarity(a: &[&str], b: &[&str]) -> f64 {
    use std::collections::BTreeSet;
    let sa: BTreeSet<_> = a.iter().collect();
    let sb: BTreeSet<_> = b.iter().collect();
    let inter = sa.intersection(&sb).count() as f64;
    let union = sa.union(&sb).count() as f64;
    if union == 0.0 {
        1.0
    } else {
        inter / union
    }
}

#[test]
fn test_a_permutation_is_invisible_to_a_set_metric() {
    // **The proof, and it needs no PDF.** Reverse a document's words: the set
    // metric reports a perfect match, the sequence metric collapses. This is
    // why "25 of 729 flagged" is a content audit and a lower bound rather than
    // a defect total.
    let right = [
        "the", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog",
    ];
    let mut wrong = right;
    wrong.reverse();

    assert_eq!(
        set_similarity(&right, &wrong),
        1.0,
        "a set metric cannot distinguish a document from its own reversal — \
         permuting every word changes it by exactly zero"
    );
    let seq = lcs_ratio(&right, &wrong);
    assert!(seq < 0.5, "the sequence metric must fall on a reversal; got {seq:.3}");
}

#[test]
fn test_the_sequence_metric_is_one_only_on_equality() {
    // The calibration control. A metric that returned 1.0 for anything close
    // would make every assertion below vacuous.
    let a = ["alpha", "bravo", "charlie", "delta"];
    assert_eq!(lcs_ratio(&a, &a), 1.0);
    let swapped = ["alpha", "charlie", "bravo", "delta"];
    assert!(lcs_ratio(&a, &swapped) < 1.0, "one transposition must be visible");
    // And a single transposition is a *small* penalty, not a cliff — so the
    // metric grades rather than merely rejects.
    assert!(lcs_ratio(&a, &swapped) > 0.6);
}

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// A page of `(text, x, y)` runs, each its own `Tj`.
fn page(runs: &[(&str, f32, f32)]) -> Vec<u8> {
    let mut content = String::new();
    for (t, x, y) in runs {
        content.push_str(&format!("BT /F1 11 Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET\n"));
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

/// The marker tokens of `pdf`'s page 0, in the order extraction emits them.
///
/// Only `MARK`-prefixed tokens are kept, so the oracle does not depend on how
/// the assembler breaks lines or inserts spaces — only on the sequence.
fn marker_sequence(pdf: Vec<u8>) -> Vec<String> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    doc.extract_text(0)
        .unwrap_or_default()
        .split_whitespace()
        .filter(|t| t.starts_with("MARK"))
        .map(str::to_string)
        .collect()
}

/// A two-column page of `lines` rows: left column at x=60, right at x=330,
/// 20 pt leading, each line a full measure of prose ending in its marker.
///
/// **The prose is not decoration, and getting it wrong twice is why this
/// fixture now checks itself.** Version 1 drew one short marker word per cell —
/// two narrow strips with a 260 pt gap, which is the shape of a sparse table,
/// not a two-column page. Version 2 over-corrected: 58 characters at 11 pt is
/// ~358 pt, so the left run spanned 60..418 and the right 330..688 and the two
/// **overlapped by 88 pt**. Neither fixture contained the property it was
/// asserting about, and both produced a confident row-major failure that said
/// nothing about the code.
///
/// So `two_column_spans_do_not_overlap` measures the rendered geometry and
/// fails if the columns are not columns. A fixture that asserts its own premise
/// cannot lie about it three times.
fn two_column_page(lines: usize) -> Vec<u8> {
    // ~40 characters at 11 pt Helvetica is ~220 pt, so the left column occupies
    // roughly 60..280 and the right 330..550, with a 50 pt gutter.
    const FILL: &str = "lorem ipsum dolor sit amet consect";
    let mut runs: Vec<(String, f32, f32)> = Vec::new();
    for i in 0..lines {
        let y = 700.0 - 20.0 * i as f32;
        runs.push((format!("{FILL} MARKL{}", i + 1), 60.0, y));
        runs.push((format!("{FILL} MARKR{}", i + 1), 330.0, y));
    }
    let borrowed: Vec<(&str, f32, f32)> =
        runs.iter().map(|(t, x, y)| (t.as_str(), *x, *y)).collect();
    page(&borrowed)
}

#[test]
fn test_two_column_spans_do_not_overlap() {
    // **The fixture's premise, asserted rather than assumed.** Two earlier
    // versions of `two_column_page` were not two-column pages at all, and each
    // produced a confident failure about reading order that was really a
    // failure to build the shape.
    let doc = PdfDocument::from_bytes(two_column_page(8)).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let left_right = |needle: &str| -> (f32, f32) {
        let s = spans
            .iter()
            .find(|s| s.text.contains(needle))
            .unwrap_or_else(|| panic!("{needle} missing from {spans:?}"));
        (s.bbox.x, s.bbox.x + s.bbox.width)
    };
    let (l0, l1) = left_right("MARKL1");
    let (r0, r1) = left_right("MARKR1");
    assert!(
        l1 < r0,
        "the two columns overlap ({l0:.0}..{l1:.0} against {r0:.0}..{r1:.0}),          so this is not a two-column page and no conclusion about column          reading order can be drawn from it"
    );
    assert!(
        r0 - l1 > 20.0,
        "the gutter is only {:.0} pt ({l0:.0}..{l1:.0} against          {r0:.0}..{r1:.0}); a two-column page needs a gutter a detector can          see",
        r0 - l1
    );
}

fn column_major_expectation(lines: usize) -> Vec<String> {
    let mut e: Vec<String> = (1..=lines).map(|i| format!("MARKL{i}")).collect();
    e.extend((1..=lines).map(|i| format!("MARKR{i}")));
    e
}

#[test]
fn test_a_dense_two_column_page_reads_down_each_column_in_turn() {
    // Eight rows per column: enough evidence for the multi-column detector to
    // fire. This is the case that must be right, and it is the one a real
    // two-column document looks like.
    let lines = 8;
    let got = marker_sequence(two_column_page(lines));
    let refs: Vec<&str> = got.iter().map(String::as_str).collect();
    let owned = column_major_expectation(lines);
    let expected: Vec<&str> = owned.iter().map(String::as_str).collect();
    assert_eq!(
        lcs_ratio(&refs, &expected),
        1.0,
        "column-major reading order, measured as a sequence. Sequence \
         agreement was {:.3}; set agreement was {:.3}, which is 1.000 for any \
         permutation and so says nothing.\nGot: {got:?}",
        lcs_ratio(&refs, &expected),
        set_similarity(&refs, &expected)
    );
}

/// A sparse page — three rows — reads column-major too, so the detector does
/// not need a wall of text to see a gutter.
///
/// **This test replaces one that asserted the opposite, and the story is worth
/// keeping.** On its first three runs this file reported a two-column page
/// reading row-major (`L1 R1 L2 R2 …`) at 0.562–0.667 sequence agreement while
/// the set metric reported a perfect 1.000. That looked exactly like the F-058
/// class an earlier report names, and it was written up as a found defect.
///
/// It was not. All three runs used a fixture with **no gutter**: first two
/// narrow marker words 260 pt apart, then two runs of prose that overlapped by
/// 88 pt. The reading-order code was right every time; the fixture was not a
/// two-column page. `two_column_spans_do_not_overlap` now measures the rendered
/// geometry so a fourth version cannot make the same claim.
///
/// The oracle still earned its place — an order-sensitive assertion is the only
/// thing that could have raised the question at all, and a set metric would have
/// returned 1.000 for every one of those runs. But what it found was a defect in
/// its own fixture, which is the commoner outcome and the one worth recording.
#[test]
fn test_a_sparse_two_column_page_also_reads_down_each_column() {
    let lines = 3;
    let got = marker_sequence(two_column_page(lines));
    let refs: Vec<&str> = got.iter().map(String::as_str).collect();
    let owned = column_major_expectation(lines);
    let expected: Vec<&str> = owned.iter().map(String::as_str).collect();
    assert_eq!(
        lcs_ratio(&refs, &expected),
        1.0,
        "three rows are enough evidence for the column detector. Sequence \
         agreement {:.3}, set agreement {:.3}.\nGot: {got:?}",
        lcs_ratio(&refs, &expected),
        set_similarity(&refs, &expected)
    );
}

#[test]
fn test_a_wrapped_paragraph_reads_top_to_bottom() {
    // The simplest order there is, and the one a set metric is most completely
    // blind to: same tokens, four possible orders, only one right.
    let got = marker_sequence(page(&[
        ("MARKONE", 60.0, 700.0),
        ("MARKTWO", 60.0, 680.0),
        ("MARKTHREE", 60.0, 660.0),
        ("MARKFOUR", 60.0, 640.0),
    ]));
    let refs: Vec<&str> = got.iter().map(String::as_str).collect();
    let expected = ["MARKONE", "MARKTWO", "MARKTHREE", "MARKFOUR"];
    assert_eq!(
        lcs_ratio(&refs, &expected),
        1.0,
        "sequence agreement {:.3}, set agreement {:.3}.\nGot: {got:?}",
        lcs_ratio(&refs, &expected),
        set_similarity(&refs, &expected)
    );
}

#[test]
fn test_runs_on_one_line_read_left_to_right() {
    // Within a line, along the writing direction. Drawn out of order in the
    // content stream on purpose, so passing means the sort ran rather than the
    // file order being echoed.
    let got = marker_sequence(page(&[
        ("MARKTHIRD", 300.0, 700.0),
        ("MARKFIRST", 60.0, 700.0),
        ("MARKSECOND", 180.0, 700.0),
    ]));
    let refs: Vec<&str> = got.iter().map(String::as_str).collect();
    let expected = ["MARKFIRST", "MARKSECOND", "MARKTHIRD"];
    assert_eq!(
        lcs_ratio(&refs, &expected),
        1.0,
        "sequence agreement {:.3}.\nGot: {got:?}",
        lcs_ratio(&refs, &expected)
    );
}

#[test]
fn test_the_oracle_would_notice_a_reversal() {
    // **The gate on the oracle itself.** The three tests above assert 1.0; this
    // one shows that value is not free — the same comparison against a
    // deliberately reversed expectation must fail the equality it asserts.
    // Without this, a bug in `lcs_ratio` returning 1.0 unconditionally would
    // leave all three green and the file worthless.
    let got = marker_sequence(page(&[
        ("MARKONE", 60.0, 700.0),
        ("MARKTWO", 60.0, 680.0),
        ("MARKTHREE", 60.0, 660.0),
    ]));
    let refs: Vec<&str> = got.iter().map(String::as_str).collect();
    let reversed = ["MARKTHREE", "MARKTWO", "MARKONE"];
    assert!(
        lcs_ratio(&refs, &reversed) < 1.0,
        "the oracle reports a perfect match against a reversed expectation, so \
         it is not measuring order at all.\nGot: {refs:?}"
    );
    assert_eq!(
        set_similarity(&refs, &reversed),
        1.0,
        "and the set metric does report a perfect match — which is exactly the \
         blind spot this file exists to cover"
    );
}
