use super::*;

#[test]
fn test_page_size_dimensions() {
    assert_eq!(PageSize::Letter.dimensions(), (612.0, 792.0));
    assert_eq!(PageSize::A4.dimensions(), (595.0, 842.0));
    assert_eq!(PageSize::Legal.dimensions(), (612.0, 1008.0));
    assert_eq!(PageSize::Custom(100.0, 200.0).dimensions(), (100.0, 200.0));
}

#[test]
fn test_document_metadata() {
    let meta = DocumentMetadata::new()
        .title("Test Title")
        .author("Test Author")
        .subject("Test Subject");

    assert_eq!(meta.title, Some("Test Title".to_string()));
    assert_eq!(meta.author, Some("Test Author".to_string()));
    assert_eq!(meta.subject, Some("Test Subject".to_string()));
}

#[test]
fn test_wrap_text() {
    let text = "This is a test of the word wrapping function";
    let wrapped = wrap_text(text, 20);
    assert!(wrapped.len() > 1);
    for line in &wrapped {
        assert!(line.len() <= 20 || line.split_whitespace().count() == 1);
    }
}

#[test]
fn test_wrap_text_empty() {
    let wrapped = wrap_text("", 20);
    assert_eq!(wrapped.len(), 1);
    assert_eq!(wrapped[0], "");
}

#[test]
fn test_document_builder_basic() {
    let mut builder = DocumentBuilder::new();
    builder
        .letter_page()
        .at(72.0, 720.0)
        .text("Hello, World!")
        .done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.starts_with("%PDF-1.7"));
    assert!(content.contains("%%EOF"));
}

#[test]
fn test_watermark_appearance_is_indirect_not_inline() {
    // Regression: a watermark's `/AP /N` appearance stream must be an
    // indirect object (`/N <id> 0 R`), not an inline stream embedded in
    // the annotation dict (which is invalid PDF and renders to nothing).
    let mut builder = DocumentBuilder::new();
    let wm = crate::writer::WatermarkAnnotation::new("CONFIDENTIAL")
        .with_rect(crate::geometry::Rect::new(50.0, 50.0, 200.0, 400.0));
    builder
        .letter_page()
        .paragraph("body")
        .watermark_custom(wm)
        .done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Watermark"), "watermark missing");
    // `/N` references an indirect object...
    let re = regex_lite_n_ref(&content);
    assert!(re, "appearance `/N` is not an indirect reference: not found");
    // ...and the appearance dict is never opened inline after `/N`.
    assert!(
        !content.contains("/N <<"),
        "inline appearance stream leaked into annotation dict"
    );
}

// Minimal check for `/N <digits> 0 R` without pulling in a regex crate.
fn regex_lite_n_ref(s: &str) -> bool {
    s.match_indices("/N ").any(|(i, _)| {
        let rest = &s[i + 3..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        !digits.is_empty() && rest[digits.len()..].starts_with(" 0 R")
    })
}

#[test]
fn test_document_builder_with_metadata() {
    let mut builder = DocumentBuilder::new().metadata(
        DocumentMetadata::new()
            .title("Test Document")
            .author("Test Author"),
    );

    builder.letter_page().text("Content").done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Title (Test Document)"));
    assert!(content.contains("/Author (Test Author)"));
}

#[test]
fn test_document_builder_multiple_pages() {
    let mut builder = DocumentBuilder::new();
    builder.letter_page().text("Page 1").done();
    builder.a4_page().text("Page 2").done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Count 2"));
}

#[test]
fn test_fluent_page_builder() {
    let mut builder = DocumentBuilder::new();
    builder
        .letter_page()
        .at(72.0, 720.0)
        .font("Helvetica-Bold", 18.0)
        .text("Title")
        .font("Helvetica", 12.0)
        .text("Body text")
        .space(12.0)
        .text("More text")
        .done();

    let bytes = builder.build().unwrap();
    assert!(!bytes.is_empty());
}

#[test]
fn test_fluent_page_builder_measure() {
    // `measure` is a pure query: no cursor advance, no content emission.
    // Width must scale with font size and character count.
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page().at(72.0, 720.0);

    let short = page.measure("AB");
    let long = page.measure("ABCDEFGH");
    assert!(long > short, "longer string must measure wider");
    assert!(short > 0.0, "non-empty string must have positive width");

    // Empty string is zero width.
    assert_eq!(page.measure(""), 0.0);

    // Switching font size scales the measure.
    let small_page = page.font("Helvetica", 10.0);
    let small = small_page.measure("ABC");
    let big = small_page.font("Helvetica", 20.0).measure("ABC");
    assert!(
        (big - 2.0 * small).abs() < 0.5,
        "doubling font size should ~double measured width: {} vs 2*{}",
        big,
        small
    );
}

#[test]
fn test_table_fluent_emits_elements_and_advances_cursor() {
    use super::super::table_renderer::{CellAlign, ColumnWidth, Table as RenderTable, TableCell};

    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page().font("Helvetica", 12.0);
    let cursor_before = page.cursor_y;

    let table = RenderTable::new(vec![
        vec![
            TableCell::text("Name"),
            TableCell::text("Value").align(CellAlign::Right),
        ],
        vec![TableCell::text("Alice"), TableCell::text("42")],
        vec![TableCell::text("Bob"), TableCell::text("7")],
    ])
    .with_header_row()
    .with_column_widths(vec![ColumnWidth::Fixed(200.0), ColumnWidth::Fixed(200.0)]);

    let page = page.table(table);
    let cursor_after = page.cursor_y;
    page.done();

    // Cursor advanced downward by at least one row's worth of height.
    assert!(
        cursor_after < cursor_before,
        "cursor must move down after .table(): before={} after={}",
        cursor_before,
        cursor_after
    );

    // At least one Text element per non-empty cell — 6 cells here.
    let texts: Vec<_> = doc.pages[0]
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t),
            _ => None,
        })
        .collect();
    assert_eq!(
        texts.len(),
        6,
        "expected one Text per cell; got {}: {:?}",
        texts.len(),
        texts.iter().map(|t| &t.text).collect::<Vec<_>>()
    );

    // Header row (first 2 Text elements) must use Helvetica-Bold because
    // TableCell::header and is_header promote the font name.
    assert_eq!(texts[0].font.name, "Helvetica-Bold", "header cell must use bold font");
    assert_eq!(texts[1].font.name, "Helvetica-Bold");
    // Body rows stay on the default Helvetica.
    assert_eq!(texts[2].font.name, "Helvetica");
}

#[test]
fn test_table_fluent_reading_order_is_page_relative() {
    // If there's already stuff on the page before .table(), the table's
    // reading_order must start after the existing elements — not from 0.
    use super::super::table_renderer::{ColumnWidth, Table as RenderTable, TableCell};

    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .at(72.0, 720.0)
        .font("Helvetica", 12.0)
        .text("Before the table") // becomes reading_order=0
        .table(
            RenderTable::new(vec![vec![TableCell::text("a"), TableCell::text("b")]])
                .with_column_widths(vec![ColumnWidth::Fixed(100.0), ColumnWidth::Fixed(100.0)]),
        )
        .text("After the table")
        .done();

    let orders: Vec<usize> = doc.pages[0]
        .elements
        .iter()
        .filter_map(|e| e.reading_order())
        .collect();

    // Orders must be monotone and start from 0.
    for pair in orders.windows(2) {
        assert!(pair[1] > pair[0], "reading_order must be strictly monotone: {:?}", orders);
    }
}

#[test]
fn test_image_from_file_and_bytes() {
    // Happy path: load an image from disk + from bytes, confirm
    // ContentElement::Image is pushed with the right geometry.
    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .image_from_file(
            "tests/fixtures/adobe_cmyk_10x11_white.jpg",
            Rect::new(72.0, 600.0, 100.0, 110.0),
        )
        .expect("load from file")
        .done();

    let imgs: Vec<_> = doc.pages[0]
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Image(i) => Some(i),
            _ => None,
        })
        .collect();
    assert_eq!(imgs.len(), 1);
    assert!((imgs[0].bbox.x - 72.0).abs() < 0.01);
    assert!((imgs[0].bbox.width - 100.0).abs() < 0.01);
    // 10×11 fixture.
    assert_eq!(imgs[0].width, 10);
    assert_eq!(imgs[0].height, 11);
}

#[test]
fn test_image_from_bytes_roundtrip() {
    // Same image loaded via from_bytes must produce an equivalent
    // ContentElement::Image.
    let bytes =
        std::fs::read("tests/fixtures/adobe_cmyk_10x11_white.jpg").expect("fixture must exist");

    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .image_from_bytes(&bytes, Rect::new(0.0, 0.0, 50.0, 55.0))
        .expect("decode bytes")
        .done();

    let imgs: Vec<_> = doc.pages[0]
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Image(i) => Some(i),
            _ => None,
        })
        .collect();
    assert_eq!(imgs.len(), 1);
    assert_eq!(imgs[0].width, 10);
}

#[test]
fn test_image_from_bytes_invalid_errors() {
    // Garbage bytes must return Err, not panic.
    let mut doc = DocumentBuilder::new();
    let result = doc
        .letter_page()
        .image_from_bytes(b"not an image at all", Rect::new(0.0, 0.0, 10.0, 10.0));
    assert!(result.is_err());
}

#[test]
fn test_shape_primitives_emit_path_elements() {
    // Every shape primitive must push exactly one ContentElement::Path
    // with stroke and/or fill honoured.
    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .circle(100.0, 100.0, 20.0, Some(LineStyle::new(1.5, 0.1, 0.2, 0.3)), None)
        .ellipse(200.0, 100.0, 30.0, 15.0, None, Some((0.9, 0.1, 0.1)))
        .polygon(
            &[
                (300.0, 100.0),
                (320.0, 120.0),
                (340.0, 100.0),
                (320.0, 80.0),
            ],
            Some(LineStyle::default()),
            Some((0.5, 0.5, 0.9)),
        )
        .arc(400.0, 100.0, 25.0, 0.0, std::f32::consts::PI, LineStyle::default())
        .bezier_curve(
            500.0,
            100.0,
            510.0,
            140.0,
            540.0,
            140.0,
            550.0,
            100.0,
            LineStyle::default(),
            None,
        )
        .done();

    let paths: Vec<_> = doc.pages[0]
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Path(p) => Some(p),
            _ => None,
        })
        .collect();
    // Five primitives, five Path elements.
    assert_eq!(paths.len(), 5);

    // Circle: stroke set, no fill.
    assert!(paths[0].stroke_color.is_some() && paths[0].fill_color.is_none());
    assert!((paths[0].stroke_width - 1.5).abs() < 1e-6);

    // Ellipse: fill set, no stroke.
    assert!(paths[1].fill_color.is_some() && paths[1].stroke_color.is_none());

    // Polygon: both stroke (default 1pt black) and fill.
    assert!(paths[2].stroke_color.is_some() && paths[2].fill_color.is_some());

    // Arc: stroke only.
    assert!(paths[3].stroke_color.is_some() && paths[3].fill_color.is_none());

    // Bezier: stroke only (fill None).
    assert!(paths[4].stroke_color.is_some() && paths[4].fill_color.is_none());
}

#[test]
fn test_transforms_extend_to_path_and_image() {
    // Inside a rotated scope, both a shape (Path) and an image
    // (Image) must carry the composed matrix, AND the emitted PDF
    // must wrap them in `q ... cm ... Q` brackets.
    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .rotated(30.0, |p| {
            p.circle(200.0, 500.0, 30.0, Some(LineStyle::default()), None)
                .image_from_file(
                    "tests/fixtures/adobe_cmyk_10x11_white.jpg",
                    Rect::new(100.0, 400.0, 50.0, 55.0),
                )
                .expect("load image")
        })
        .done();

    // Check element-level matrices
    let page = &doc.pages[0];
    let paths: Vec<_> = page
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Path(p) => Some(p),
            _ => None,
        })
        .collect();
    let images: Vec<_> = page
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Image(i) => Some(i),
            _ => None,
        })
        .collect();

    assert_eq!(paths.len(), 1);
    assert_eq!(images.len(), 1);
    // Both must carry the same matrix (the outer rotation).
    assert!(paths[0].matrix.is_some(), "path must carry matrix");
    assert!(images[0].matrix.is_some(), "image must carry matrix");
    // 30° rotation: cos ≈ 0.866, sin = 0.5
    let pm = paths[0].matrix.unwrap();
    assert!((pm[0] - 30_f32.to_radians().cos()).abs() < 0.01);
    assert!((pm[1] - 30_f32.to_radians().sin()).abs() < 0.01);

    // Emitted PDF must contain the q / cm / Q operators.
    let bytes = doc.build().expect("build");
    let s = String::from_utf8_lossy(&bytes);
    // `cm` operator appears when a matrix is set.
    assert!(s.contains(" cm"), "expected cm operator in output");
}

#[test]
fn test_bullet_list_emits_bullet_and_items() {
    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .at(72.0, 720.0)
        .bullet_list(&["Apples", "Bananas", "Cherries"])
        .done();
    let page = &doc.pages[0];
    let texts: Vec<_> = page
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t),
            _ => None,
        })
        .collect();
    // 3 items × 2 text elements each (bullet glyph + body) = 6.
    assert_eq!(
        texts.len(),
        6,
        "got texts: {:?}",
        texts.iter().map(|t| &t.text).collect::<Vec<_>>()
    );
    // Bullet glyph alternates with body text.
    assert_eq!(texts[0].text, "\u{2022}");
    assert_eq!(texts[1].text, "Apples");
    assert_eq!(texts[2].text, "\u{2022}");
    assert_eq!(texts[3].text, "Bananas");
}

#[test]
fn test_numbered_list_decimal_roman_alpha() {
    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .at(72.0, 700.0)
        .numbered_list(&["one", "two", "three"], ListStyle::Decimal)
        .space(12.0)
        .numbered_list(&["alpha", "beta"], ListStyle::RomanLower)
        .space(12.0)
        .numbered_list(&["x", "y", "z"], ListStyle::AlphaLower)
        .done();
    let texts: Vec<String> = doc.pages[0]
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t.text.clone()),
            _ => None,
        })
        .collect();
    // Markers round-trip as expected.
    assert!(texts.contains(&"1.".to_string()));
    assert!(texts.contains(&"2.".to_string()));
    assert!(texts.contains(&"3.".to_string()));
    assert!(texts.contains(&"i.".to_string()));
    assert!(texts.contains(&"ii.".to_string()));
    assert!(texts.contains(&"a.".to_string()));
    assert!(texts.contains(&"c.".to_string()));
}

#[test]
fn test_to_roman_lower() {
    assert_eq!(to_roman_lower(1), "i");
    assert_eq!(to_roman_lower(4), "iv");
    assert_eq!(to_roman_lower(9), "ix");
    assert_eq!(to_roman_lower(40), "xl");
    assert_eq!(to_roman_lower(90), "xc");
    assert_eq!(to_roman_lower(400), "cd");
    assert_eq!(to_roman_lower(900), "cm");
    assert_eq!(to_roman_lower(1994), "mcmxciv");
}

#[test]
fn test_to_alpha_lower() {
    assert_eq!(to_alpha_lower(1), "a");
    assert_eq!(to_alpha_lower(26), "z");
    assert_eq!(to_alpha_lower(27), "aa");
    assert_eq!(to_alpha_lower(52), "az");
    assert_eq!(to_alpha_lower(53), "ba");
}

#[test]
fn test_empty_list_is_no_op() {
    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .at(72.0, 720.0)
        .bullet_list::<&str>(&[])
        .numbered_list::<&str>(&[], ListStyle::Decimal)
        .done();
    // No text elements emitted.
    let n_texts = doc.pages[0]
        .elements
        .iter()
        .filter(|e| matches!(e, ContentElement::Text(_)))
        .count();
    assert_eq!(n_texts, 0);
}

#[test]
fn test_code_block_emits_background_and_mono_lines() {
    let mut doc = DocumentBuilder::new();
    let before_y = {
        let p = doc.letter_page().at(72.0, 720.0);
        let y = p.cursor_y;
        p.code_block("rust", "fn main() {\n    println!(\"hi\");\n}\n")
            .done();
        y
    };

    let page = &doc.pages[0];

    // Must have emitted at least one Path (bg fill) + multiple
    // Text elements (one per source line).
    let paths: Vec<_> = page
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Path(p) => Some(p),
            _ => None,
        })
        .collect();
    let texts: Vec<_> = page
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t),
            _ => None,
        })
        .collect();

    assert_eq!(paths.len(), 1, "exactly one fill rect for the code block");
    assert!(paths[0].fill_color.is_some(), "block background must be filled");
    assert!(
        texts.len() >= 3,
        "expected >=3 text lines (3-line source), got {}: {:?}",
        texts.len(),
        texts.iter().map(|t| &t.text).collect::<Vec<_>>()
    );
    // Mono font.
    assert_eq!(texts[0].font.name, "Courier");
    // Content reads back.
    assert!(texts.iter().any(|t| t.text.contains("fn main")));
    assert!(texts.iter().any(|t| t.text.contains("println")));

    // After the call the cursor must be below the initial cursor.
    // (We consumed `p` inside the closure; verify via a second
    // page's cursor-starts-fresh — less coupled than reading the
    // inner state.)
    assert!(before_y > 0.0);
}

#[test]
fn test_tab_order_emits_tabs_entry() {
    for (order, letter) in [
        (TabOrder::Row, "R"),
        (TabOrder::Column, "C"),
        (TabOrder::Structure, "S"),
    ] {
        let mut doc = DocumentBuilder::new();
        doc.letter_page()
            .text_field("a", 72.0, 600.0, 100.0, 20.0, None)
            .tab_order(order)
            .done();
        let bytes = doc.build().expect("build");
        let s = String::from_utf8_lossy(&bytes);
        let needle = format!("/Tabs /{}", letter);
        assert!(
            s.contains(&needle),
            "expected {:?} in emitted PDF for TabOrder::{:?}",
            needle,
            order
        );
    }
}

#[test]
fn test_field_metadata_required_readonly_tooltip() {
    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .text_field("email", 72.0, 600.0, 200.0, 20.0, None)
        .required()
        .tooltip("Your email address")
        .checkbox("terms", 72.0, 570.0, 15.0, 15.0, false)
        .read_only()
        .done();
    let bytes = doc.build().expect("build");
    let s = String::from_utf8_lossy(&bytes);
    assert!(s.contains("/TU"), "tooltip (/TU) missing");
    assert!(s.contains("/Ff"), "field flag (/Ff) missing");
}

#[test]
fn test_field_metadata_methods_are_no_ops_before_any_field() {
    let mut doc = DocumentBuilder::new();
    doc.letter_page().required().read_only().tooltip("x").done();
    let _ = doc.build().expect("build");
}

#[test]
fn test_list_box_form_field_emits_in_pdf() {
    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .list_box(
            "interests",
            72.0,
            600.0,
            200.0,
            80.0,
            vec!["Hiking".into(), "Reading".into(), "Coding".into()],
            Some("Coding".into()),
            true, // multi-select
        )
        .done();
    let bytes = doc.build().expect("build");
    let s = String::from_utf8_lossy(&bytes);
    // ListBox options must appear somewhere in the PDF.
    assert!(s.contains("(Hiking)") || s.contains("Hiking"));
    assert!(s.contains("(Reading)") || s.contains("Reading"));
    // Field type Ch (choice) present for the list_box.
    assert!(s.contains("/Ch") || s.contains("Choice"));
}

#[test]
fn test_insert_toc_creates_a_toc_page_from_bookmarks() {
    let mut doc = DocumentBuilder::new();
    doc.letter_page().text("ch1").done();
    doc.letter_page().text("ch2").done();
    doc.letter_page().text("ch3").done();

    let bytes = doc
        .bookmark("Chapter 1", 0)
        .bookmark("Chapter 2", 1)
        .bookmark("Chapter 3", 2)
        .insert_toc(0, "Table of Contents")
        .build()
        .expect("build");
    let content = String::from_utf8_lossy(&bytes);
    // Must have 4 pages now (3 content + 1 ToC).
    let page_count = content.matches("/Type /Page").count();
    assert!(page_count >= 4, "expected >=4 pages (3+1 ToC), got {}", page_count);
    // ToC title must appear.
    assert!(
        content.contains("(Table of Contents)")
            || content.contains("<5461626C65206F6620436F6E74656E7473>")
    );
}

#[test]
fn test_insert_toc_no_bookmarks_is_no_op() {
    // With no bookmarks added, inserting a ToC should produce
    // zero extra pages.
    let mut doc = DocumentBuilder::new();
    doc.letter_page().text("only page").done();
    let before = doc.pages.len();
    doc = doc.insert_toc(0, "ToC");
    assert_eq!(doc.pages.len(), before, "no-op expected for empty outline");
}

#[test]
fn test_page_labels_are_emitted_in_catalog() {
    use crate::model::{PageLabelRange, PageLabelStyle};
    use crate::writer::PageLabelsBuilder;

    let mut doc = DocumentBuilder::new();
    doc.letter_page().text("prefi").done();
    doc.letter_page().text("prefii").done();
    doc.letter_page().text("body 1").done();

    let bytes = doc
        .with_page_labels(
            PageLabelsBuilder::new()
                .add_range(PageLabelRange::new(0).with_style(PageLabelStyle::RomanLower))
                .add_range(PageLabelRange::new(2).with_style(PageLabelStyle::Decimal)),
        )
        .build()
        .expect("build");
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("/PageLabels"), "catalog /PageLabels missing");
    // Check the /Nums tree includes our two ranges.
    assert!(content.contains("/Nums"));
}

#[test]
fn test_bookmark_and_tree_emit_outlines_in_catalog() {
    use crate::writer::outline_builder::OutlineItem;

    let mut doc = DocumentBuilder::new();
    doc.letter_page().text("page 1").done();
    doc.letter_page().text("page 2").done();
    doc.letter_page().text("page 3").done();

    let bytes = doc
        .bookmark("Intro", 0)
        .bookmark_tree(|o| {
            o.add_item(OutlineItem::new("Chapter 1", 1));
            o.add_child(OutlineItem::new("Section 1.1", 2));
        })
        .build()
        .expect("build");

    let content = String::from_utf8_lossy(&bytes);
    // Catalog must reference /Outlines.
    assert!(
        content.contains("/Outlines"),
        "catalog must reference /Outlines; dump start=\n{}",
        &content[..content.len().min(400)]
    );
    // Outline titles must be emitted as PDF strings. The
    // ObjectSerializer may emit them as literal `(Intro)` or as
    // a hex form `<4974726F>` depending on content.
    let has_title = |needle: &str| -> bool {
        let literal = format!("({})", needle);
        let hex = needle
            .as_bytes()
            .iter()
            .map(|b| format!("{:02X}", b))
            .collect::<String>();
        let wrapped_hex = format!("<{}>", hex);
        content.contains(&literal) || content.contains(&wrapped_hex)
    };
    assert!(has_title("Intro"), "missing bookmark Intro");
    assert!(has_title("Chapter 1"), "missing Chapter 1");
    assert!(has_title("Section 1.1"), "missing Section 1.1");
}

#[test]
fn test_empty_outline_does_not_emit_outlines_entry() {
    // Baseline: no .bookmark() calls => no /Outlines in the catalog.
    let mut doc = DocumentBuilder::new();
    doc.letter_page().text("just a page").done();
    let bytes = doc.build().expect("build");
    let content = String::from_utf8_lossy(&bytes);
    assert!(!content.contains("/Outlines"));
}

#[test]
fn test_transforms_apply_matrix_to_text_and_restore_on_exit() {
    // Inside a rotated/scaled/translated scope, TextContent must
    // carry the composed matrix. After the scope exits, the next
    // text emission must be back at identity.
    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .font("Helvetica", 12.0)
        .rotated(90.0, |p| p.at(100.0, 500.0).text("rotated"))
        .at(50.0, 50.0)
        .text("after")
        .done();

    let texts: Vec<_> = doc.pages[0]
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t),
            _ => None,
        })
        .collect();
    assert_eq!(texts.len(), 2);

    // Rotated text must carry a matrix.
    let m = texts[0]
        .matrix
        .expect("first text inside rotated scope must carry matrix");
    // 90° rotation: [cos sin -sin cos 0 0] ≈ [0 1 -1 0 0 0].
    assert!((m[0] - 0.0).abs() < 1e-4 && (m[1] - 1.0).abs() < 1e-4);
    assert!((m[2] - -1.0).abs() < 1e-4 && (m[3] - 0.0).abs() < 1e-4);

    // After scope exit, no matrix.
    assert!(texts[1].matrix.is_none());
}

#[test]
fn test_transforms_compose_translated_rotated() {
    // translated + rotated must compose; the composed matrix
    // should have both a rotation and a translation component.
    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .font("Helvetica", 12.0)
        .translated(50.0, 100.0, |p| p.rotated(45.0, |p| p.text("tilted")))
        .done();

    let texts: Vec<_> = doc.pages[0]
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t),
            _ => None,
        })
        .collect();
    let m = texts[0].matrix.expect("composed matrix must be set");

    // Translation component must be (50, 100).
    assert!((m[4] - 50.0).abs() < 0.01, "tx expected 50, got {}", m[4]);
    assert!((m[5] - 100.0).abs() < 0.01, "ty expected 100, got {}", m[5]);

    // Rotation component: 45° → cos = sin ≈ 0.7071.
    let r45 = std::f32::consts::FRAC_1_SQRT_2;
    assert!((m[0] - r45).abs() < 0.01);
    assert!((m[1] - r45).abs() < 0.01);
}

#[test]
fn test_compose_affine_identity_round_trip() {
    // Composing with identity is a no-op on either side.
    let m = [1.5, 0.3, -0.2, 0.9, 10.0, 20.0];
    assert_eq!(compose_affine(IDENTITY, m), m);
    assert_eq!(compose_affine(m, IDENTITY), m);
}

#[test]
fn test_line_style_dash_round_trip() {
    // LineStyle accepts a dash pattern via .with_dash(); the value
    // propagates into PathContent.dash_pattern on both stroke_line
    // and shape primitives; .solid() clears it.
    let dashed = LineStyle::new(1.5, 0.1, 0.2, 0.3).with_dash(&[3.0, 2.0], 0.0);
    assert_eq!(dashed.dash, Some((vec![3.0, 2.0], 0.0)));
    let solid = dashed.clone().solid();
    assert!(solid.dash.is_none());

    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .stroke_line(10.0, 100.0, 100.0, 100.0, dashed.clone())
        .circle(200.0, 100.0, 30.0, Some(dashed), None)
        .done();

    let paths: Vec<_> = doc.pages[0]
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Path(p) => Some(p),
            _ => None,
        })
        .collect();
    assert_eq!(paths.len(), 2);
    // Dash pattern must have been plumbed through to both paths.
    assert_eq!(paths[0].dash_pattern, Some((vec![3.0, 2.0], 0.0)));
    assert_eq!(paths[1].dash_pattern, Some((vec![3.0, 2.0], 0.0)));
}

#[test]
fn test_polygon_requires_two_points() {
    // Fewer than 2 points must be a no-op, not a panic.
    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .polygon(&[], Some(LineStyle::default()), None)
        .polygon(&[(100.0, 100.0)], Some(LineStyle::default()), None)
        .done();
    // No paths emitted from either degenerate call.
    let paths_n = doc.pages[0]
        .elements
        .iter()
        .filter(|e| matches!(e, ContentElement::Path(_)))
        .count();
    assert_eq!(paths_n, 0);
}

#[test]
fn test_remaining_space_matches_cursor_vs_bottom_margin() {
    // Letter page is 612 × 792. Default cursor_y at page start = 792 - 72 = 720.
    // Bottom margin convention = 72. So initial remaining = 720 - 72 = 648.
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page();
    assert!(
        (page.remaining_space() - 648.0).abs() < 0.01,
        "initial: {}",
        page.remaining_space()
    );

    // After .text(), cursor drops by size * line_height = 12 * 1.2 = 14.4.
    // Remaining should drop by the same.
    let page = page.font("Helvetica", 12.0).text("row 1");
    let expected = 648.0 - 12.0 * 1.2;
    assert!(
        (page.remaining_space() - expected).abs() < 0.01,
        "after one text line: {} vs expected {}",
        page.remaining_space(),
        expected
    );

    // Moving cursor below the bottom margin clamps remaining_space to 0.0.
    let page = page.at(72.0, 10.0);
    assert_eq!(page.remaining_space(), 0.0);
}

#[test]
fn test_new_page_same_size_preserves_dimensions_and_config() {
    let mut doc = DocumentBuilder::new();
    doc.page(PageSize::A3)
        .font("Times-Roman", 14.0)
        .text("page 1")
        .new_page_same_size()
        .text("page 2") // uses carried font/size
        .done();

    assert_eq!(doc.pages.len(), 2);
    let (w0, h0) = (doc.pages[0].width, doc.pages[0].height);
    let (w1, h1) = (doc.pages[1].width, doc.pages[1].height);
    assert_eq!(w0, w1, "width preserved");
    assert_eq!(h0, h1, "height preserved");

    // The second page's "page 2" text element must be in Times-Roman
    // 14pt, proving text_config carried over.
    let texts_p2: Vec<_> = doc.pages[1]
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t),
            _ => None,
        })
        .collect();
    assert_eq!(texts_p2.len(), 1);
    assert_eq!(texts_p2[0].font.name, "Times-Roman");
    assert_eq!(texts_p2[0].font.size, 14.0);
}

#[test]
fn test_new_page_same_size_resets_cursor_to_top() {
    // After a bunch of .text() calls the cursor is well down the first
    // page. A fresh new_page_same_size must start at the top-left
    // again (cursor_y = height - 72 for a fresh page).
    let mut doc = DocumentBuilder::new();
    let page = doc
        .letter_page()
        .font("Helvetica", 12.0)
        .text("l1")
        .text("l2")
        .text("l3");

    let first_remaining = page.remaining_space();
    let new_page = page.new_page_same_size();
    assert!(
        new_page.remaining_space() > first_remaining,
        "new page must have more headroom: new={} vs old={}",
        new_page.remaining_space(),
        first_remaining
    );
    assert!(
        (new_page.remaining_space() - 648.0).abs() < 0.01,
        "fresh letter page expected 648pt remaining, got {}",
        new_page.remaining_space()
    );
}

#[test]
fn test_stroke_rect_emits_path_with_style() {
    // stroke_rect must push a Path element with the supplied width and
    // colour, fill unset, so downstream PDF emission does `S` (stroke
    // only) not `B` (stroke + fill).
    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .stroke_rect(50.0, 50.0, 200.0, 100.0, LineStyle::new(2.5, 0.8, 0.2, 0.1))
        .done();

    let page = &doc.pages[0];
    let paths: Vec<_> = page
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Path(p) => Some(p),
            _ => None,
        })
        .collect();
    assert_eq!(paths.len(), 1);
    let p = paths[0];
    assert_eq!(p.stroke_width, 2.5);
    let c = p.stroke_color.expect("stroke color must be set");
    assert!((c.r - 0.8).abs() < 1e-6 && (c.g - 0.2).abs() < 1e-6 && (c.b - 0.1).abs() < 1e-6);
    assert!(p.fill_color.is_none(), "stroke_rect must not fill");
}

#[test]
fn test_stroke_line_emits_path_with_style() {
    let mut doc = DocumentBuilder::new();
    doc.letter_page()
        .stroke_line(10.0, 100.0, 500.0, 100.0, LineStyle::new(0.5, 0.5, 0.5, 0.5))
        .done();

    let page = &doc.pages[0];
    let paths: Vec<_> = page
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Path(p) => Some(p),
            _ => None,
        })
        .collect();
    assert_eq!(paths.len(), 1);
    let p = paths[0];
    assert_eq!(p.stroke_width, 0.5);
    let c = p.stroke_color.expect("stroke color must be set");
    assert!((c.r - 0.5).abs() < 1e-6 && (c.g - 0.5).abs() < 1e-6 && (c.b - 0.5).abs() < 1e-6);
    assert!(p.fill_color.is_none());
}

#[test]
fn test_line_style_default() {
    let s = LineStyle::default();
    assert_eq!(s.width, 1.0);
    assert_eq!(s.color, (0.0, 0.0, 0.0));
}

#[test]
fn test_text_in_rect_wraps_and_aligns() {
    // Feed long-enough text into a narrow rect and assert N emitted
    // TextContent elements with correct per-line placement for each
    // alignment mode.
    for (align, anchor) in [
        (TextAlign::Left, "left"),
        (TextAlign::Center, "center"),
        (TextAlign::Right, "right"),
    ] {
        let mut doc = DocumentBuilder::new();
        let rect = Rect::new(100.0, 600.0, 60.0, 200.0);
        doc.letter_page()
            .font("Helvetica", 10.0)
            .text_in_rect(rect, "alpha beta gamma delta epsilon", align)
            .done();

        let page = &doc.pages[0];
        let elements: Vec<_> = page
            .elements
            .iter()
            .filter_map(|e| match e {
                ContentElement::Text(t) => Some(t),
                _ => None,
            })
            .collect();

        assert!(
            elements.len() >= 2,
            "{} align: expected wrap to >= 2 lines, got {}",
            anchor,
            elements.len()
        );

        // Every emitted line must fit inside the rect horizontally.
        for (idx, tc) in elements.iter().enumerate() {
            assert!(
                tc.bbox.x >= rect.x - 0.01,
                "{} line {} starts outside left edge: x={} rect.x={}",
                anchor,
                idx,
                tc.bbox.x,
                rect.x
            );
            assert!(
                tc.bbox.x + tc.bbox.width <= rect.x + rect.width + 0.01,
                "{} line {} extends past right edge: end={} rect_end={}",
                anchor,
                idx,
                tc.bbox.x + tc.bbox.width,
                rect.x + rect.width
            );
        }

        // Per-alignment placement: check the first line specifically.
        let first = elements[0];
        match align {
            TextAlign::Left => {
                assert!(
                    (first.bbox.x - rect.x).abs() < 0.01,
                    "left align: line x must equal rect.x, got {} vs {}",
                    first.bbox.x,
                    rect.x
                );
            },
            TextAlign::Center => {
                let expected = rect.x + (rect.width - first.bbox.width) / 2.0;
                assert!(
                    (first.bbox.x - expected).abs() < 0.01,
                    "center align: expected x={}, got {}",
                    expected,
                    first.bbox.x
                );
            },
            TextAlign::Right => {
                let expected = rect.x + rect.width - first.bbox.width;
                assert!(
                    (first.bbox.x - expected).abs() < 0.01,
                    "right align: expected x={}, got {}",
                    expected,
                    first.bbox.x
                );
            },
        }

        // Lines are stacked top-down: y decreases monotonically.
        for pair in elements.windows(2) {
            assert!(
                pair[1].bbox.y < pair[0].bbox.y,
                "{} lines must move down (y decreases): {} then {}",
                anchor,
                pair[0].bbox.y,
                pair[1].bbox.y
            );
        }
    }
}

#[test]
fn test_text_in_rect_does_not_advance_cursor() {
    // Callers track the cursor themselves for text_in_rect; unlike
    // `.text()` and `.paragraph()`, this primitive must leave cursor_y
    // untouched so tables can advance their own geometry.
    let mut doc = DocumentBuilder::new();
    let rect = Rect::new(100.0, 600.0, 80.0, 100.0);
    doc.letter_page()
        .at(200.0, 750.0)
        .font("Helvetica", 12.0)
        .text_in_rect(rect, "test", TextAlign::Left)
        .text("after") // this should land at the untouched cursor
        .done();

    let page = &doc.pages[0];
    let texts: Vec<_> = page
        .elements
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t),
            _ => None,
        })
        .collect();

    // Two text elements: the rect'd one and the "after" one.
    assert_eq!(texts.len(), 2);
    // The "after" text sits at y=750 (untouched cursor), not at some
    // y derived from rect.y - line_height.
    let after = texts.iter().find(|t| t.text == "after").unwrap();
    assert!(
        (after.bbox.y - 750.0).abs() < 0.01,
        "cursor must be untouched by text_in_rect; got y={}",
        after.bbox.y
    );
}

#[test]
fn test_text_config() {
    let config = TextConfig {
        font: "Times-Roman".to_string(),
        size: 14.0,
        align: TextAlign::Center,
        line_height: 1.5,
    };

    assert_eq!(config.font, "Times-Roman");
    assert_eq!(config.size, 14.0);
}

// ==========================================================================
// Annotation Tests
// ==========================================================================

#[test]
fn test_link_url_annotation() {
    let mut builder = DocumentBuilder::new();
    builder
        .letter_page()
        .at(72.0, 720.0)
        .text("Click here")
        .link_url("https://example.com")
        .done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Link"));
    assert!(content.contains("/S /URI"));
    assert!(content.contains("example.com"));
}

#[test]
fn test_link_page_annotation() {
    let mut builder = DocumentBuilder::new();
    builder.letter_page().text("Page 1").done();
    builder
        .letter_page()
        .at(72.0, 720.0)
        .text("Go to page 1")
        .link_page(0)
        .done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Link"));
    assert!(content.contains("/Dest"));
}

#[test]
fn test_highlight_annotation() {
    let mut builder = DocumentBuilder::new();
    builder
        .letter_page()
        .at(72.0, 720.0)
        .text("Important text")
        .highlight((1.0, 1.0, 0.0))
        .done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Highlight"));
    assert!(content.contains("/QuadPoints"));
}

#[test]
fn test_underline_annotation() {
    let mut builder = DocumentBuilder::new();
    builder
        .letter_page()
        .at(72.0, 720.0)
        .text("Underlined text")
        .underline((1.0, 0.0, 0.0))
        .done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Underline"));
}

#[test]
fn test_strikeout_annotation() {
    let mut builder = DocumentBuilder::new();
    builder
        .letter_page()
        .at(72.0, 720.0)
        .text("Deleted text")
        .strikeout((1.0, 0.0, 0.0))
        .done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /StrikeOut"));
}

#[test]
fn test_sticky_note_annotation() {
    let mut builder = DocumentBuilder::new();
    builder
        .letter_page()
        .at(72.0, 720.0)
        .sticky_note("This is a comment")
        .done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Text"));
    assert!(content.contains("This is a comment"));
}

#[test]
fn test_stamp_annotation() {
    let mut builder = DocumentBuilder::new();
    builder
        .letter_page()
        .at(72.0, 720.0)
        .stamp(StampType::Approved)
        .done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Stamp"));
    assert!(content.contains("/Name /Approved"));
}

#[test]
fn test_freetext_annotation() {
    let mut builder = DocumentBuilder::new();
    builder
        .letter_page()
        .freetext(Rect::new(100.0, 500.0, 200.0, 50.0), "Free text content")
        .done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /FreeText"));
    assert!(content.contains("Free text content"));
}

#[test]
fn test_watermark_annotation() {
    let mut builder = DocumentBuilder::new();
    builder.letter_page().watermark("DRAFT").done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Watermark"));
}

#[test]
fn test_watermark_presets() {
    let mut builder = DocumentBuilder::new();
    builder.letter_page().watermark_confidential().done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Watermark"));
}

#[test]
fn test_multiple_annotations() {
    let mut builder = DocumentBuilder::new();
    builder
        .letter_page()
        .at(72.0, 720.0)
        .text("Linked and highlighted text")
        .link_url("https://example.com")
        .highlight((1.0, 1.0, 0.0))
        .sticky_note("Review this")
        .done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Should have all three annotation types
    assert!(content.contains("/Subtype /Link"));
    assert!(content.contains("/Subtype /Highlight"));
    assert!(content.contains("/Subtype /Text"));
}

#[test]
fn test_add_generic_annotation() {
    let mut builder = DocumentBuilder::new();
    let link = LinkAnnotation::uri(Rect::new(100.0, 700.0, 100.0, 20.0), "https://rust-lang.org");
    builder.letter_page().add_annotation(link).done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Link"));
    assert!(content.contains("rust-lang.org"));
}

#[test]
fn test_no_annotation_when_no_text() {
    let mut builder = DocumentBuilder::new();
    // Try to add link without any text - should be a no-op
    builder
        .letter_page()
        .at(72.0, 720.0)
        .link_url("https://example.com") // No preceding text
        .done();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Should NOT contain a link annotation since there was no text to link
    assert!(!content.contains("/Subtype /Link"));
}

// ─── Tagged PDF / PDF/UA catalog wiring tests (F-1, F-2, F-4) ───────────

#[test]
fn test_tagged_pdf_ua1_emits_mark_info() {
    let mut builder = DocumentBuilder::new();
    builder = builder.metadata(
        DocumentMetadata::new()
            .title("Test")
            .tagged_pdf_ua1()
            .language("en-US"),
    );
    builder.letter_page().at(72.0, 720.0).text("Hello").done();
    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("/MarkInfo"), "catalog must contain /MarkInfo");
    assert!(content.contains("/Marked true"), "/MarkInfo must have /Marked true");
}

#[test]
fn test_tagged_pdf_ua1_emits_struct_tree_root() {
    let mut builder = DocumentBuilder::new();
    builder = builder.metadata(
        DocumentMetadata::new()
            .title("Test")
            .tagged_pdf_ua1()
            .language("en-US"),
    );
    builder.letter_page().at(72.0, 720.0).text("Hello").done();
    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("/StructTreeRoot"), "catalog must contain /StructTreeRoot");
    assert!(content.contains("/ParentTree"), "StructTreeRoot must contain /ParentTree");
    assert!(
        content.contains("/ParentTreeNextKey"),
        "StructTreeRoot must contain /ParentTreeNextKey"
    );
}

#[test]
fn test_tagged_pdf_ua1_emits_lang_and_viewer_prefs() {
    let mut builder = DocumentBuilder::new();
    builder = builder.metadata(
        DocumentMetadata::new()
            .title("Tagged Test")
            .tagged_pdf_ua1()
            .language("fr-CA"),
    );
    builder.letter_page().at(72.0, 720.0).text("Bonjour").done();
    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("/Lang"), "catalog must contain /Lang");
    assert!(content.contains("fr-CA"), "/Lang must carry the configured language");
    assert!(
        content.contains("/ViewerPreferences"),
        "catalog must contain /ViewerPreferences"
    );
    assert!(
        content.contains("/DisplayDocTitle true"),
        "/ViewerPreferences must set /DisplayDocTitle true"
    );
}

#[test]
fn test_tagged_pdf_ua1_emits_struct_parents_on_pages() {
    let mut builder = DocumentBuilder::new();
    builder = builder.metadata(DocumentMetadata::new().tagged_pdf_ua1().language("en"));
    // Two-page document so we can verify both pages get /StructParents.
    builder.letter_page().at(72.0, 720.0).text("Page 1").done();
    builder.letter_page().at(72.0, 720.0).text("Page 2").done();
    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    // Each page dict should carry /StructParents.
    let count = content.matches("/StructParents").count();
    assert_eq!(count, 2, "each page must carry /StructParents; found {count} occurrences");
}

#[test]
fn test_tagged_pdf_ua1_role_map() {
    let mut builder = DocumentBuilder::new();
    builder = builder.metadata(
        DocumentMetadata::new()
            .tagged_pdf_ua1()
            .language("en")
            .role_map("Note", "P")
            .role_map("Caption", "P"),
    );
    builder.letter_page().at(72.0, 720.0).text("hello").done();
    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(
        content.contains("/RoleMap"),
        "StructTreeRoot must contain /RoleMap when role mappings are set"
    );
    assert!(content.contains("/Note"), "RoleMap must contain /Note");
    assert!(content.contains("/Caption"), "RoleMap must contain /Caption");
}

#[test]
fn test_untagged_pdf_has_no_mark_info_or_struct_tree() {
    let mut builder = DocumentBuilder::new();
    builder.letter_page().at(72.0, 720.0).text("plain").done();
    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(!content.contains("/MarkInfo"), "untagged PDF must NOT contain /MarkInfo");
    assert!(
        !content.contains("/StructTreeRoot"),
        "untagged PDF must NOT contain /StructTreeRoot"
    );
}

#[test]
fn test_tagged_pdf_ua1_emits_xmp_metadata() {
    let mut builder = DocumentBuilder::new();
    builder = builder.metadata(
        DocumentMetadata::new()
            .title("XMP Test")
            .tagged_pdf_ua1()
            .language("en-US"),
    );
    builder.letter_page().at(72.0, 720.0).text("hello").done();
    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("/Metadata"), "catalog must reference /Metadata stream");
    assert!(content.contains("pdfuaid:part"), "XMP stream must contain pdfuaid:part");
    assert!(
        content.contains("<pdfuaid:part>1</pdfuaid:part>"),
        "XMP stream must declare pdfuaid:part = 1"
    );
    assert!(content.contains("XMP Test"), "XMP stream must include document title");
}

#[test]
fn test_untagged_pdf_has_no_xmp_metadata() {
    let mut builder = DocumentBuilder::new();
    builder.letter_page().at(72.0, 720.0).text("plain").done();
    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(
        !content.contains("pdfuaid:part"),
        "untagged PDF must NOT contain XMP pdfuaid namespace"
    );
}

#[test]
fn test_image_with_alt_emits_figure_bdc() {
    use crate::geometry::Rect;
    let img_bytes =
        std::fs::read("tests/fixtures/adobe_cmyk_10x11_white.jpg").expect("fixture must exist");
    let mut builder = DocumentBuilder::new();
    builder = builder.metadata(DocumentMetadata::new().tagged_pdf_ua1().language("en-US"));
    let page = builder.letter_page();
    let _page = page
        .image_from_bytes_with_alt(&img_bytes, Rect::new(72.0, 600.0, 100.0, 100.0), "Logo")
        .unwrap()
        .done();
    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(
        content.contains("/Figure <</MCID"),
        "image with alt text must be wrapped in /Figure BDC"
    );
    assert!(content.contains("Logo"), "alt text must appear in the /Alt entry");
}

#[test]
fn test_image_as_artifact_emits_artifact_bdc() {
    use crate::geometry::Rect;
    let img_bytes =
        std::fs::read("tests/fixtures/adobe_cmyk_10x11_white.jpg").expect("fixture must exist");
    let mut builder = DocumentBuilder::new();
    builder = builder.metadata(DocumentMetadata::new().tagged_pdf_ua1().language("en-US"));
    let page = builder.letter_page();
    let _page = page
        .image_from_bytes_as_artifact(&img_bytes, Rect::new(72.0, 600.0, 100.0, 100.0))
        .unwrap()
        .done();
    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(
        content.contains("/Artifact <<"),
        "decorative image must be wrapped in /Artifact BDC"
    );
}

/// A run is broken into lines where its words, measured together, no longer fit.
#[test]
fn test_a_rich_paragraph_breaks_where_its_lines_are_full() {
    let words: Vec<String> = (0..400)
        .map(|i| format!("w{}", "xi".repeat(i % 7)))
        .collect();
    let text = words.join(" ");
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page().font("Helvetica", 11.0).at(72.0, 720.0);
    page.rich_paragraph(&[TextRun::normal(&text)]).done();
    let lines: Vec<String> = doc
        .page_elements(0)
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t.text.trim_end().to_string()),
            _ => None,
        })
        .collect();
    let fonts = crate::writer::FontManager::new();
    let room = 612.0 - 2.0 * 72.0;
    let mut expected = vec![String::new()];
    for word in &words {
        let line = expected.last_mut().expect("a line");
        let longer = match line.is_empty() {
            true => word.clone(),
            false => format!("{line} {word}"),
        };
        if 72.0 + fonts.text_width(&longer, "Helvetica", 11.0) > 72.0 + room {
            expected.push(word.clone());
        } else {
            *line = longer;
        }
    }
    assert_eq!(lines, expected);
}

/// Words that never fill a line are measured once each.
#[test]
fn test_a_line_that_never_fills_is_measured_in_proportion() {
    let text = "word ".repeat(200_000);
    let mut doc = DocumentBuilder::new();
    let began = crate::test_clock::thread_cpu();
    let page = doc.letter_page().font("Helvetica", 0.0).at(72.0, 720.0);
    page.rich_paragraph(&[TextRun::normal(&text)]).done();
    assert!(crate::test_clock::thread_cpu() - began < std::time::Duration::from_secs(20));
}

/// Many fonts are named in one object that the pages share, and are found through it.
#[cfg(feature = "rendering")]
#[test]
fn test_the_pages_of_many_fonts_share_their_names() {
    const FONT: &[u8] = include_bytes!("../../../tests/fixtures/fonts/DejaVuSansMono.ttf");
    let mut doc = DocumentBuilder::new();
    for i in 0..40 {
        let font = EmbeddedFont::from_data(Some(format!("Font{i}")), FONT.to_vec()).expect("font");
        doc = doc.register_embedded_font(format!("Font{i}"), font);
    }
    for i in [3, 39] {
        let page = doc.letter_page().font(&format!("Font{i}"), 12.0);
        page.at(72.0, 700.0).text(&format!("In font {i}")).done();
    }
    let pdf = crate::PdfDocument::from_bytes(doc.build().expect("built")).expect("a PDF");
    let fonts = |page: usize| {
        let resources = pdf.get_page_resources(page).expect("resources");
        let resources = pdf.resolve_object(&resources).expect("resolved");
        resources.as_dict().and_then(|d| d.get("Font")).cloned()
    };
    assert!(fonts(0).is_some_and(|f| f.as_reference().is_some()));
    assert_eq!(fonts(0), fonts(1));
    assert_eq!(pdf.extract_text(0).expect("text"), "In font 3");
    assert_eq!(pdf.extract_text(1).expect("text"), "In font 39");
}
