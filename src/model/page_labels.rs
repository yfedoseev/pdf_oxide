//! The document's page labels as data: a range's numbering style, prefix
//! and start value, and the label it gives a page (ISO 32000-1:2008
//! §12.4.2, Table 159). Reading them out of a file is
//! `crate::extractors::page_labels`; writing them is `crate::writer`.

/// Page numbering style as defined in PDF specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageLabelStyle {
    /// Decimal Arabic numerals (1, 2, 3, ...)
    Decimal,
    /// Uppercase Roman numerals (I, II, III, IV, ...)
    RomanUpper,
    /// Lowercase Roman numerals (i, ii, iii, iv, ...)
    RomanLower,
    /// Uppercase letters (A, B, C, ... Z, AA, AB, ...)
    AlphaUpper,
    /// Lowercase letters (a, b, c, ... z, aa, ab, ...)
    AlphaLower,
    /// No numbering style (only prefix is used, if any)
    None,
}

impl PageLabelStyle {
    /// Convert from PDF name value to PageLabelStyle.
    pub(crate) fn from_name(name: &str) -> Self {
        match name {
            "D" => PageLabelStyle::Decimal,
            "R" => PageLabelStyle::RomanUpper,
            "r" => PageLabelStyle::RomanLower,
            "A" => PageLabelStyle::AlphaUpper,
            "a" => PageLabelStyle::AlphaLower,
            _ => PageLabelStyle::None,
        }
    }

    /// Convert to PDF name value.
    pub fn to_name(&self) -> Option<&'static str> {
        match self {
            PageLabelStyle::Decimal => Some("D"),
            PageLabelStyle::RomanUpper => Some("R"),
            PageLabelStyle::RomanLower => Some("r"),
            PageLabelStyle::AlphaUpper => Some("A"),
            PageLabelStyle::AlphaLower => Some("a"),
            PageLabelStyle::None => None,
        }
    }
}

/// A page label range definition.
///
/// Each range defines the labeling scheme for a contiguous sequence of pages
/// starting at `start_page` and continuing until the next range begins.
#[derive(Debug, Clone, PartialEq)]
pub struct PageLabelRange {
    /// The zero-based page index where this labeling range begins.
    pub start_page: usize,
    /// The numbering style for this range.
    pub style: PageLabelStyle,
    /// Optional prefix string to prepend to page numbers.
    pub prefix: Option<String>,
    /// The value of the numeric portion for the first page in this range.
    /// Default is 1 if not specified. Table 159 sets no upper bound.
    pub start_value: u64,
}

impl Default for PageLabelRange {
    fn default() -> Self {
        Self {
            start_page: 0,
            style: PageLabelStyle::Decimal,
            prefix: None,
            start_value: 1,
        }
    }
}

impl PageLabelRange {
    /// Create a new page label range.
    pub fn new(start_page: usize) -> Self {
        Self {
            start_page,
            ..Default::default()
        }
    }

    /// Set the numbering style.
    pub fn with_style(mut self, style: PageLabelStyle) -> Self {
        self.style = style;
        self
    }

    /// Set the prefix string.
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = Some(prefix.into());
        self
    }

    /// Set the starting value for page numbering.
    pub fn with_start_value(mut self, start_value: u64) -> Self {
        self.start_value = start_value;
        self
    }

    /// Generate the label string for a given page within this range.
    ///
    /// # Arguments
    ///
    /// * `page_index` - Zero-based page index (must be >= start_page)
    ///
    /// # Returns
    ///
    /// The formatted page label string.
    pub fn format_label(&self, page_index: usize) -> String {
        let offset = (page_index.saturating_sub(self.start_page)) as u64;
        let number = self.start_value.saturating_add(offset);

        let number_str = match self.style {
            PageLabelStyle::Decimal => number.to_string(),
            PageLabelStyle::RomanUpper => to_roman(number, true),
            PageLabelStyle::RomanLower => to_roman(number, false),
            PageLabelStyle::AlphaUpper => to_alpha(number, true),
            PageLabelStyle::AlphaLower => to_alpha(number, false),
            PageLabelStyle::None => String::new(),
        };

        match &self.prefix {
            Some(prefix) => format!("{}{}", prefix, number_str),
            None => number_str,
        }
    }
}

/// Convert a number to Roman numerals.
pub(crate) fn to_roman(mut n: u64, uppercase: bool) -> String {
    if n == 0 {
        return String::new();
    }
    // One `m` per thousand: capped as the alphabetic styles are
    // (`MAX_ALPHA_LABEL_REPEATS`), so a huge /St cannot ask for a label of
    // millions of characters.
    let thousands = (n / 1000).min(u64::from(MAX_ALPHA_LABEL_REPEATS));
    n %= 1000;

    let numerals = [
        (900, "cm"),
        (500, "d"),
        (400, "cd"),
        (100, "c"),
        (90, "xc"),
        (50, "l"),
        (40, "xl"),
        (10, "x"),
        (9, "ix"),
        (5, "v"),
        (4, "iv"),
        (1, "i"),
    ];

    let mut result = "m".repeat(thousands as usize);

    for (value, numeral) in numerals.iter() {
        while n >= *value {
            result.push_str(numeral);
            n -= value;
        }
    }

    if uppercase {
        result.to_uppercase()
    } else {
        result
    }
}

/// Convert a number to alphabetic representation.
/// 1=A, 2=B, ..., 26=Z, 27=AA, 28=AB, ...
/// Upper bound on the repeat count of an alphabetic page label.
///
/// **This limit is ours, not the specification's.** Table 159 says "and so
/// on" without a ceiling, and ISO 32000-1:2008 Annex C.1 bounds a reader's
/// capability rather than a file's content. But the label grows one character
/// per 26 pages, so a `/St` near `u32::MAX` asks for a string of some 165
/// million characters for a single page — a memory cost set by a number in
/// the file. At the cap the label is truncated to `MAX_ALPHA_LABEL_REPEATS`
/// letters rather than the range being rejected: a reader that cannot render
/// a preposterous label should still name the page.
///
/// 1024 is far past any real document (26,624 pages of one alphabetic range)
/// and far short of a denial of service.
pub(crate) const MAX_ALPHA_LABEL_REPEATS: u32 = 1024;

/// Render `n` in Table 159's alphabetic styles: `A`..`Z`, then `AA`..`ZZ`,
/// then `AAA`..`ZZZ`.
///
/// ISO 32000-1:2008 Table 159 (`docs/spec/pdf.md`:25614) defines `/S /A` as
/// "Uppercase letters (A to Z for the first 26 pages, AA to ZZ for the next
/// 26, and so on)", and `/S /a` in the same words for lowercase.
///
/// **"AA to ZZ for the next 26" is the whole rule, and it is not base 26.**
/// Each band holds exactly 26 labels and every label in a band is one letter
/// repeated, so the 27th page is `AA` and the 28th is `BB`. This function
/// previously implemented bijective base-26 — the spreadsheet column scheme,
/// where `AA` is followed by `AB` — which agrees with Table 159 for the first
/// 27 pages and is wrong for every page after. Both schemes are
/// reasonable numbering systems; only one is the one the clause describes.
pub(crate) fn to_alpha(n: u64, uppercase: bool) -> String {
    if n == 0 {
        return String::new();
    }

    let base = if uppercase { b'A' } else { b'a' };
    let zero_based = n - 1;
    let letter = (base + (zero_based % 26) as u8) as char;
    let repeats = (zero_based / 26 + 1).min(u64::from(MAX_ALPHA_LABEL_REPEATS)) as usize;

    std::iter::repeat_n(letter, repeats).collect()
}
