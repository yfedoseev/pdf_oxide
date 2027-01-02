use super::*;

/// Table 159 sets no upper bound on /St: a start past 32 bits is kept,
/// and the next page's number is one more, not a wrapped one.
#[test]
fn test_start_value_past_32_bits() {
    let range = PageLabelRange::new(0).with_start_value(4_294_967_295);
    assert_eq!(range.format_label(0), "4294967295");
    assert_eq!(range.format_label(1), "4294967296");
    let range = PageLabelRange::new(0).with_start_value(5_000_000_000);
    assert_eq!(range.format_label(0), "5000000000");
}

/// Roman numerals keep one `m` per thousand up to the same cap as the
/// alphabetic styles, so a huge number cannot ask for a label of
/// millions of characters.
#[test]
fn test_roman_thousands_are_capped() {
    assert_eq!(to_roman(3999, false), "mmmcmxcix");
    let huge = to_roman(u64::MAX, true);
    assert!(huge.len() <= MAX_ALPHA_LABEL_REPEATS as usize + 16, "{}", huge.len());
}

#[test]
fn test_to_roman() {
    assert_eq!(to_roman(1, false), "i");
    assert_eq!(to_roman(4, false), "iv");
    assert_eq!(to_roman(9, false), "ix");
    assert_eq!(to_roman(42, false), "xlii");
    assert_eq!(to_roman(100, false), "c");
    assert_eq!(to_roman(1994, false), "mcmxciv");
    assert_eq!(to_roman(1, true), "I");
    assert_eq!(to_roman(4, true), "IV");
}

/// Table 159's alphabetic bands.
///
/// **This test changed sides in an earlier report, and it was asserting the wrong
/// scheme.** It previously required `to_alpha(28) == "AB"`, `52 == "AZ"`
/// and `53 == "BA"` — bijective base-26, the spreadsheet column scheme.
/// Table 159 (`docs/spec/pdf.md`:25614) says "A to Z for the first 26
/// pages, AA to ZZ for the next 26, and so on", which gives each band
/// exactly 26 labels and makes every label in a band a repeated letter.
/// The two schemes agree up to page 27, which is how the old expectations
/// looked plausible.
#[test]
fn test_to_alpha() {
    assert_eq!(to_alpha(1, true), "A");
    assert_eq!(to_alpha(2, true), "B");
    assert_eq!(to_alpha(26, true), "Z");
    assert_eq!(to_alpha(27, true), "AA");
    assert_eq!(to_alpha(28, true), "BB");
    assert_eq!(to_alpha(52, true), "ZZ");
    assert_eq!(to_alpha(53, true), "AAA");
    assert_eq!(to_alpha(1, false), "a");
}

/// A `/St` large enough to ask for a preposterous label is truncated
/// rather than allowed to allocate. The bound is ours, not Table 159's —
/// see `MAX_ALPHA_LABEL_REPEATS`.
#[test]
fn an_absurd_start_value_does_not_allocate_without_bound() {
    let label = to_alpha(u64::from(u32::MAX), true);
    assert_eq!(label.len(), MAX_ALPHA_LABEL_REPEATS as usize);
    assert!(
        label.chars().all(|c| c == label.chars().next().unwrap()),
        "the truncated label is still one repeated letter"
    );
}

#[test]
fn test_format_label() {
    let range = PageLabelRange::new(0)
        .with_style(PageLabelStyle::RomanLower)
        .with_start_value(1);

    assert_eq!(range.format_label(0), "i");
    assert_eq!(range.format_label(1), "ii");
    assert_eq!(range.format_label(2), "iii");
    assert_eq!(range.format_label(3), "iv");
}

#[test]
fn test_format_label_with_prefix() {
    let range = PageLabelRange::new(0)
        .with_style(PageLabelStyle::Decimal)
        .with_prefix("A-")
        .with_start_value(8);

    assert_eq!(range.format_label(0), "A-8");
    assert_eq!(range.format_label(1), "A-9");
    assert_eq!(range.format_label(2), "A-10");
}

#[test]
fn test_get_label() {
    let ranges = vec![
        PageLabelRange::new(0).with_style(PageLabelStyle::RomanLower),
        PageLabelRange::new(4).with_style(PageLabelStyle::Decimal),
        PageLabelRange::new(7)
            .with_style(PageLabelStyle::Decimal)
            .with_prefix("A-")
            .with_start_value(8),
    ];

    // Roman numeral section (pages 0-3)
    assert_eq!(PageLabelExtractor::get_label(&ranges, 0), "i");
    assert_eq!(PageLabelExtractor::get_label(&ranges, 1), "ii");
    assert_eq!(PageLabelExtractor::get_label(&ranges, 3), "iv");

    // Decimal section (pages 4-6)
    assert_eq!(PageLabelExtractor::get_label(&ranges, 4), "1");
    assert_eq!(PageLabelExtractor::get_label(&ranges, 5), "2");
    assert_eq!(PageLabelExtractor::get_label(&ranges, 6), "3");

    // Prefixed section (pages 7+)
    assert_eq!(PageLabelExtractor::get_label(&ranges, 7), "A-8");
    assert_eq!(PageLabelExtractor::get_label(&ranges, 8), "A-9");
}

#[test]
fn test_page_label_style_from_name() {
    assert_eq!(PageLabelStyle::from_name("D"), PageLabelStyle::Decimal);
    assert_eq!(PageLabelStyle::from_name("R"), PageLabelStyle::RomanUpper);
    assert_eq!(PageLabelStyle::from_name("r"), PageLabelStyle::RomanLower);
    assert_eq!(PageLabelStyle::from_name("A"), PageLabelStyle::AlphaUpper);
    assert_eq!(PageLabelStyle::from_name("a"), PageLabelStyle::AlphaLower);
    assert_eq!(PageLabelStyle::from_name("X"), PageLabelStyle::None);
}

#[test]
fn test_page_label_style_to_name() {
    assert_eq!(PageLabelStyle::Decimal.to_name(), Some("D"));
    assert_eq!(PageLabelStyle::RomanUpper.to_name(), Some("R"));
    assert_eq!(PageLabelStyle::RomanLower.to_name(), Some("r"));
    assert_eq!(PageLabelStyle::AlphaUpper.to_name(), Some("A"));
    assert_eq!(PageLabelStyle::AlphaLower.to_name(), Some("a"));
    assert_eq!(PageLabelStyle::None.to_name(), None);
}

#[test]
fn test_page_label_style_roundtrip() {
    for style in [
        PageLabelStyle::Decimal,
        PageLabelStyle::RomanUpper,
        PageLabelStyle::RomanLower,
        PageLabelStyle::AlphaUpper,
        PageLabelStyle::AlphaLower,
    ] {
        let name = style.to_name().unwrap();
        assert_eq!(PageLabelStyle::from_name(name), style);
    }
}

#[test]
fn test_page_label_range_default() {
    let range = PageLabelRange::default();
    assert_eq!(range.start_page, 0);
    assert_eq!(range.style, PageLabelStyle::Decimal);
    assert!(range.prefix.is_none());
    assert_eq!(range.start_value, 1);
}

#[test]
fn test_page_label_range_new() {
    let range = PageLabelRange::new(5);
    assert_eq!(range.start_page, 5);
    assert_eq!(range.style, PageLabelStyle::Decimal);
    assert_eq!(range.start_value, 1);
}

#[test]
fn test_page_label_range_builder() {
    let range = PageLabelRange::new(10)
        .with_style(PageLabelStyle::AlphaUpper)
        .with_prefix("App-")
        .with_start_value(3);
    assert_eq!(range.start_page, 10);
    assert_eq!(range.style, PageLabelStyle::AlphaUpper);
    assert_eq!(range.prefix.as_deref(), Some("App-"));
    assert_eq!(range.start_value, 3);
}

#[test]
fn test_format_label_decimal() {
    let range = PageLabelRange::new(0).with_style(PageLabelStyle::Decimal);
    assert_eq!(range.format_label(0), "1");
    assert_eq!(range.format_label(9), "10");
}

#[test]
fn test_format_label_roman_upper() {
    let range = PageLabelRange::new(0).with_style(PageLabelStyle::RomanUpper);
    assert_eq!(range.format_label(0), "I");
    assert_eq!(range.format_label(3), "IV");
    assert_eq!(range.format_label(8), "IX");
}

#[test]
fn test_format_label_alpha_lower() {
    let range = PageLabelRange::new(0).with_style(PageLabelStyle::AlphaLower);
    assert_eq!(range.format_label(0), "a");
    assert_eq!(range.format_label(1), "b");
    assert_eq!(range.format_label(25), "z");
    assert_eq!(range.format_label(26), "aa");
}

#[test]
fn test_format_label_alpha_upper() {
    let range = PageLabelRange::new(0).with_style(PageLabelStyle::AlphaUpper);
    assert_eq!(range.format_label(0), "A");
    assert_eq!(range.format_label(25), "Z");
    assert_eq!(range.format_label(26), "AA");
}

#[test]
fn test_format_label_none_style() {
    let range = PageLabelRange::new(0).with_style(PageLabelStyle::None);
    assert_eq!(range.format_label(0), "");
    assert_eq!(range.format_label(5), "");
}

#[test]
fn test_format_label_none_style_with_prefix() {
    let range = PageLabelRange::new(0)
        .with_style(PageLabelStyle::None)
        .with_prefix("Cover");
    assert_eq!(range.format_label(0), "Cover");
}

#[test]
fn test_format_label_with_nonzero_start_page() {
    let range = PageLabelRange::new(5)
        .with_style(PageLabelStyle::Decimal)
        .with_start_value(10);
    assert_eq!(range.format_label(5), "10");
    assert_eq!(range.format_label(6), "11");
    assert_eq!(range.format_label(10), "15");
}

#[test]
fn test_get_label_no_ranges() {
    assert_eq!(PageLabelExtractor::get_label(&[], 0), "1");
    assert_eq!(PageLabelExtractor::get_label(&[], 4), "5");
}

#[test]
fn test_get_all_labels() {
    let ranges = vec![
        PageLabelRange::new(0).with_style(PageLabelStyle::RomanLower),
        PageLabelRange::new(3).with_style(PageLabelStyle::Decimal),
    ];
    let labels = PageLabelExtractor::get_all_labels(&ranges, 6);
    assert_eq!(labels, vec!["i", "ii", "iii", "1", "2", "3"]);
}

#[test]
fn test_get_all_labels_empty() {
    let labels = PageLabelExtractor::get_all_labels(&[], 3);
    assert_eq!(labels, vec!["1", "2", "3"]);
}

#[test]
fn test_to_roman_zero() {
    assert_eq!(to_roman(0, false), "");
    assert_eq!(to_roman(0, true), "");
}

#[test]
fn test_to_roman_large_numbers() {
    assert_eq!(to_roman(3999, false), "mmmcmxcix");
    assert_eq!(to_roman(3999, true), "MMMCMXCIX");
}

#[test]
fn test_to_roman_all_subtractive() {
    assert_eq!(to_roman(4, false), "iv");
    assert_eq!(to_roman(9, false), "ix");
    assert_eq!(to_roman(40, false), "xl");
    assert_eq!(to_roman(90, false), "xc");
    assert_eq!(to_roman(400, false), "cd");
    assert_eq!(to_roman(900, false), "cm");
}

#[test]
fn test_to_alpha_zero() {
    assert_eq!(to_alpha(0, true), "");
    assert_eq!(to_alpha(0, false), "");
}

/// The band boundaries a long way out.
///
/// **This test changed sides in an earlier report for the same reason as
/// `test_to_alpha`**: it asserted `to_alpha(702) == "ZZ"`, which is
/// bijective base-26's last two-letter value (26 x 27). Under Table 159 a
/// band is 26 labels wide, so 702 is in the 27th band and its label is
/// twenty-seven `Z`s. `703` opening a new band is common to both schemes,
/// which is why only the first line moved.
#[test]
fn test_to_alpha_multi_digit() {
    assert_eq!(to_alpha(702, true), "Z".repeat(27));
    assert_eq!(to_alpha(703, true), "A".repeat(28));
    // The band arithmetic, stated directly: label n is letter
    // ((n - 1) mod 26) repeated ((n - 1) div 26 + 1) times.
    assert_eq!(to_alpha(26 * 5, true), "Z".repeat(5));
    assert_eq!(to_alpha(26 * 5 + 1, true), "A".repeat(6));
}

#[test]
fn test_page_label_style_eq_and_copy() {
    let s1 = PageLabelStyle::Decimal;
    let s2 = s1; // Copy
    assert_eq!(s1, s2);
}

#[test]
fn test_page_label_range_clone_eq() {
    let r1 = PageLabelRange::new(0).with_prefix("X-");
    let r2 = r1.clone();
    assert_eq!(r1, r2);
}

#[test]
fn test_page_label_style_debug() {
    let debug = format!("{:?}", PageLabelStyle::RomanUpper);
    assert!(debug.contains("RomanUpper"));
}

#[test]
fn test_decode_text_string_utf16be() {
    // UTF-16BE BOM (FE FF) followed by "A" (0x0041)
    let bytes = vec![0xFE, 0xFF, 0x00, 0x41];
    let result = PageLabelExtractor::decode_text_string(&bytes);
    assert_eq!(result, Some("A".to_string()));
}

#[test]
fn test_decode_text_string_pdfdoc() {
    // Simple ASCII in PDFDocEncoding
    let bytes = b"Hello";
    let result = PageLabelExtractor::decode_text_string(bytes);
    assert_eq!(result, Some("Hello".to_string()));
}

/// A document of 100 pages with these page labels, and `objects` from number 10.
fn labelled(labels: &str, objects: &[String]) -> PdfDocument {
    let mut pdf = String::from("%PDF-1.7\n");
    let mut xref = String::from("xref\n");
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] >>".to_string();
    let head = [
        format!("<< /Type /Catalog /Pages 2 0 R /PageLabels {labels} >>"),
        format!(
            "<< /Type /Pages /Count 100 /Kids [{}] >>",
            (200..300).map(|n| format!("{n} 0 R ")).collect::<String>()
        ),
    ];
    let pages: Vec<String> = vec![page; 100];
    let all = (1..)
        .zip(&head)
        .chain((10..).zip(objects))
        .chain((200..).zip(&pages));
    for (number, body) in all {
        xref += &format!("{number} 1\n{:010} 00000 n \n", pdf.len());
        pdf += &format!("{number} 0 obj\n{body}\nendobj\n");
    }
    let start = pdf.len();
    pdf += &format!("{xref}trailer\n<< /Size 300 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n");
    PdfDocument::from_bytes(pdf.into_bytes()).expect("open")
}

/// A prefix is kept for each range and written on each page (§12.4.2): what they
/// come to is bounded, whether many ranges name one dictionary or one range has
/// many pages.
#[test]
fn test_prefixes_that_come_to_more_than_may_be_held_are_refused() {
    let label = |bytes: usize| vec![format!("<< /S /D /P ({}) >>", "p".repeat(bytes))];
    let refused = "Invalid PDF: the prefixes of the page labels come to more than 1048576 bytes";

    let ranges: String = (0..100).map(|page| format!("{page} 10 0 R ")).collect();
    let shared = |bytes| {
        PageLabelExtractor::extract(&labelled(&format!("<< /Nums [{ranges}] >>"), &label(bytes)))
    };
    assert_eq!(shared(MAX_LABEL_BYTES / 200).expect("labels").len(), 100);
    assert_eq!(shared(MAX_LABEL_BYTES / 90).unwrap_err().to_string(), refused);

    let on_every_page =
        |bytes| PageLabelExtractor::extract(&labelled("<< /Nums [0 10 0 R] >>", &label(bytes)));
    assert_eq!(on_every_page(MAX_LABEL_BYTES / 101).expect("labels").len(), 1);
    assert_eq!(
        on_every_page(MAX_LABEL_BYTES / 100)
            .unwrap_err()
            .to_string(),
        refused
    );
}

/// Nodes written inside each other are read where they are, without a copy of the
/// object that holds them.
#[test]
fn test_nodes_nested_in_place_are_read_without_a_copy() {
    let nested =
        format!("{}<< /Nums [0 << /S /r >>] >>{}", "<< /Kids [ ".repeat(60), " ] >>".repeat(60));
    let document = labelled(&nested, &[]);
    crate::work::reset();
    let ranges = PageLabelExtractor::extract(&document).expect("labels");
    assert_eq!(PageLabelExtractor::get_all_labels(&ranges, 3), ["i", "ii", "iii"]);
    assert_eq!(crate::work::count(crate::work::Work::ObjectCopies), 0);
}

/// The labels of all pages are those asked for one by one, in whatever order the
/// ranges are given and where two begin on one page.
#[test]
fn test_all_labels_are_those_of_each_page() {
    let range = |page, prefix: &str| PageLabelRange::new(page).with_prefix(prefix);
    for ranges in [
        vec![],
        vec![range(2, "a")],
        vec![range(0, "a"), range(3, "b"), range(3, "c"), range(5, "d")],
        vec![range(3, "b"), range(0, "a")],
    ] {
        let one_by_one: Vec<String> = (0..7)
            .map(|page| PageLabelExtractor::get_label(&ranges, page))
            .collect();
        assert_eq!(PageLabelExtractor::get_all_labels(&ranges, 7), one_by_one, "{ranges:?}");
    }
}

/// A tree whose arrays of nodes are reached again through the nodes in them, by a cycle or
/// twice at each level: each array is read once, where it is first reached.
#[test]
fn test_an_array_of_nodes_is_read_once() {
    let read = |labels: &str, objects: &[String]| {
        PageLabelExtractor::extract(&labelled(labels, objects))
            .expect("labels")
            .into_iter()
            .map(|range| (range.start_page, range.style))
            .collect::<Vec<_>>()
    };
    let twice = |id: usize| format!("[<< /Kids {id} 0 R >> << /Kids {id} 0 R >>]");
    assert_eq!(read("<< /Kids 10 0 R >>", &[twice(10)]), []);
    let mut levels: Vec<String> = (11..70).map(twice).collect();
    levels.push("[<< /Nums 70 0 R >> << /Nums 70 0 R >>]".to_string());
    levels.push("[0 << /S /r >> 4 << /S /D >>]".to_string());
    assert_eq!(
        read("<< /Kids 10 0 R >>", &levels),
        [
            (0, PageLabelStyle::RomanLower),
            (4, PageLabelStyle::Decimal)
        ]
    );
}
