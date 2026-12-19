//! An `/S /A` or `/S /a` page label repeats one letter; it does not count in
//! base 26.
//!
//! ISO 32000-1:2008 Table 159 (`docs/spec/pdf.md`:25614) defines the two
//! alphabetic numbering styles by enumeration rather than by arithmetic:
//!
//! > A — Uppercase letters (A to Z for the first 26 pages, AA to ZZ for the
//! > next 26, and so on)
//! > a — Lowercase letters (a to z for the first 26 pages, aa to zz for the
//! > next 26, and so on)
//!
//! "AA to ZZ for the next 26" is decisive. Twenty-six labels in the second
//! band, each a doubled letter, so the 27th page is `AA`, the 28th `BB`, the
//! 52nd `ZZ`, and the 53rd `AAA`. There are only 26 labels per band, not 676.
//!
//! The generator implemented bijective base-26 instead — the spreadsheet
//! column scheme, where `AA` is followed by `AB` — so every label past the
//! 27th page was wrong. The two schemes agree on the first 27 pages
//! and diverge from the 28th, which is why the boundary cases below matter
//! more than the count of them.
//!
//! This is worth fixing on its own terms, and it is also a prerequisite: the
//! issue's substance is that `/PageLabels` should corroborate folio
//! detection, and a generator that renders the wrong label would corroborate
//! against the wrong string.

use pdf_oxide::api::{PageLabelRange, PageLabelStyle};

/// A range starting at page 0 whose first label is the `n`th of its style.
fn label_at(style: PageLabelStyle, nth: u32) -> String {
    PageLabelRange::new(0)
        .with_style(style)
        .with_start_value(u64::from(nth))
        .format_label(0)
}

#[test]
fn test_first_band_is_a_single_letter() {
    // "A to Z for the first 26 pages" — the band both schemes agree on.
    assert_eq!(label_at(PageLabelStyle::AlphaUpper, 1), "A");
    assert_eq!(label_at(PageLabelStyle::AlphaUpper, 2), "B");
    assert_eq!(label_at(PageLabelStyle::AlphaUpper, 26), "Z");
}

#[test]
fn test_second_band_repeats_the_letter() {
    // "AA to ZZ for the next 26". Page 27 is where both schemes still agree
    // and page 28 is where they part: bijective base-26 gives "AB" here.
    assert_eq!(label_at(PageLabelStyle::AlphaUpper, 27), "AA");
    assert_eq!(
        label_at(PageLabelStyle::AlphaUpper, 28),
        "BB",
        "Table 159 gives the second band 26 labels, AA to ZZ, so the 28th is the \
         doubled second letter. \"AB\" is bijective base-26 — the spreadsheet column \
         scheme — which would give the band 676 labels the clause does not describe."
    );
    assert_eq!(label_at(PageLabelStyle::AlphaUpper, 52), "ZZ");
}

#[test]
fn test_third_band_triples_it() {
    // "and so on" — the band width stays 26 and the letter count grows.
    assert_eq!(label_at(PageLabelStyle::AlphaUpper, 53), "AAA");
    assert_eq!(label_at(PageLabelStyle::AlphaUpper, 54), "BBB");
    assert_eq!(label_at(PageLabelStyle::AlphaUpper, 78), "ZZZ");
}

#[test]
fn test_lowercase_style_follows_the_same_rule() {
    // Table 159 states `a` in the same words as `A`, so the two must not
    // diverge — a fix applied to one arm only would pass every test above.
    assert_eq!(label_at(PageLabelStyle::AlphaLower, 1), "a");
    assert_eq!(label_at(PageLabelStyle::AlphaLower, 26), "z");
    assert_eq!(label_at(PageLabelStyle::AlphaLower, 27), "aa");
    assert_eq!(label_at(PageLabelStyle::AlphaLower, 28), "bb");
    assert_eq!(label_at(PageLabelStyle::AlphaLower, 53), "aaa");
}

#[test]
fn test_prefix_still_precedes_the_letters() {
    // Table 159's `/P` is independent of `/S`, so the band fix must not
    // disturb it — the control that keeps this a numbering change only.
    let label = PageLabelRange::new(0)
        .with_style(PageLabelStyle::AlphaUpper)
        .with_start_value(28)
        .with_prefix("App-")
        .format_label(0);
    assert_eq!(label, "App-BB");
}

#[test]
fn test_other_styles_are_untouched() {
    // Without this, a change that broke roman or decimal numbering while
    // fixing the alphabetic bands would go unnoticed here.
    assert_eq!(label_at(PageLabelStyle::Decimal, 28), "28");
    assert_eq!(label_at(PageLabelStyle::RomanLower, 28), "xxviii");
    assert_eq!(label_at(PageLabelStyle::RomanUpper, 28), "XXVIII");
}
