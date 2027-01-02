use super::*;

/// Encode runs as `"<tag>:<text>"` joined by `|` for compact
/// assertions. tag = B(old) / I(talic) / J(=bold+italic) / C(ode) /
/// P(lain).
fn enc(s: &str) -> String {
    parse_inline_runs(s)
        .iter()
        .map(|r| {
            let tag = match (r.code, r.bold, r.italic) {
                (true, _, _) => "C",
                (false, true, true) => "J",
                (false, true, false) => "B",
                (false, false, true) => "I",
                (false, false, false) => "P",
            };
            format!("{tag}:{}", r.text)
        })
        .collect::<Vec<_>>()
        .join("|")
}

#[test]
fn test_parse_inline_runs_basic_and_edges() {
    // Plain / single spans.
    assert_eq!(enc("plain"), "P:plain");
    assert_eq!(enc("**bold**"), "B:bold");
    assert_eq!(enc("*it*"), "I:it");
    assert_eq!(enc("`code`"), "C:code");
    assert_eq!(enc("a **b** c"), "P:a |B:b|P: c");

    // Underscores are literal — `snake_case` must survive intact.
    assert_eq!(enc("call my_func_name(x)"), "P:call my_func_name(x)");

    // Unbalanced delimiters fall back to literal text, not
    // "rest of line is italic".
    assert_eq!(enc("a * b"), "P:a * b");
    assert_eq!(enc("a `b"), "P:a `b");
    assert_eq!(enc("**oops"), "P:**oops");

    // Nesting and combined bold+italic.
    assert_eq!(enc("**b *bi* b**"), "B:b |J:bi|B: b");
    assert_eq!(enc("***x***"), "J:x");

    // Code span wins over emphasis: markers inside are literal.
    assert_eq!(enc("`a*b*c`"), "C:a*b*c");

    // Degenerate inputs produce no runs (and never panic).
    assert_eq!(enc(""), "");
    assert_eq!(enc("****"), "");
}

#[test]
fn test_pdf_config_default() {
    let config = PdfConfig::default();
    assert_eq!(config.margin_left, 72.0);
    assert_eq!(config.font_size, 12.0);
    assert!(config.title.is_none());
}

#[test]
fn test_pdf_builder_chain() {
    let builder = PdfBuilder::new()
        .title("Test")
        .author("Author")
        .subject("Subject")
        .keywords("test, pdf")
        .page_size(PageSize::A4)
        .margin(50.0)
        .font_size(11.0)
        .line_height(1.4);

    assert_eq!(builder.config.title, Some("Test".to_string()));
    assert_eq!(builder.config.author, Some("Author".to_string()));
    assert_eq!(builder.config.margin_left, 50.0);
    assert_eq!(builder.config.font_size, 11.0);
}

#[test]
fn test_pdf_builder_margins() {
    let builder = PdfBuilder::new().margins(10.0, 20.0, 30.0, 40.0);

    assert_eq!(builder.config.margin_left, 10.0);
    assert_eq!(builder.config.margin_right, 20.0);
    assert_eq!(builder.config.margin_top, 30.0);
    assert_eq!(builder.config.margin_bottom, 40.0);
}

#[test]
fn test_pdf_from_text() {
    let result = Pdf::from_text("Hello, World!");
    assert!(result.is_ok());

    let pdf = result.unwrap();
    assert!(!pdf.as_bytes().is_empty());
}

#[test]
fn test_pdf_from_markdown() {
    let result = Pdf::from_markdown("# Hello\n\nWorld");
    assert!(result.is_ok());

    let pdf = result.unwrap();
    assert!(!pdf.as_bytes().is_empty());
}

#[test]
fn test_pdf_from_html() {
    let result = Pdf::from_html("<h1>Hello</h1><p>World</p>");
    assert!(result.is_ok());

    let pdf = result.unwrap();
    assert!(!pdf.as_bytes().is_empty());
}

#[test]
fn test_html_to_markdown() {
    let builder = PdfBuilder::new();
    let md = builder.html_to_markdown("<h1>Title</h1><p>Text</p>");

    assert!(md.contains("# Title"));
    assert!(md.contains("Text"));
}

#[test]
fn test_pdf_into_bytes() {
    let pdf = Pdf::from_text("Test").unwrap();
    let bytes = pdf.into_bytes();
    assert!(!bytes.is_empty());
    assert!(bytes.starts_with(b"%PDF"));
}

// GFM Table parsing tests

#[test]
fn test_gfm_table_parse_simple() {
    let lines = vec![
        "| Name | Age |",
        "|------|-----|",
        "| Alice | 30 |",
        "| Bob | 25 |",
    ];
    let table = super::GfmTable::parse(&lines);
    assert!(table.is_some());

    let table = table.unwrap();
    assert_eq!(table.headers.len(), 2);
    assert_eq!(table.headers[0], "Name");
    assert_eq!(table.headers[1], "Age");
    assert_eq!(table.rows.len(), 2);
    assert_eq!(table.rows[0][0], "Alice");
    assert_eq!(table.rows[0][1], "30");
}

#[test]
fn test_gfm_table_alignments() {
    let lines = vec![
        "| Left | Center | Right |",
        "|:-----|:------:|------:|",
        "| L | C | R |",
    ];
    let table = super::GfmTable::parse(&lines).unwrap();

    assert_eq!(table.alignments[0], super::GfmAlign::Left);
    assert_eq!(table.alignments[1], super::GfmAlign::Center);
    assert_eq!(table.alignments[2], super::GfmAlign::Right);
}

#[test]
fn test_gfm_table_render() {
    let lines = vec!["| A | B |", "|---|---|", "| 1 | 2 |"];
    let table = super::GfmTable::parse(&lines).unwrap();
    let rendered = table.render();

    assert_eq!(rendered.len(), 3); // header + separator + 1 data row
    assert!(rendered[0].contains("A"));
    assert!(rendered[0].contains("B"));
    assert!(rendered[1].contains("-"));
    assert!(rendered[2].contains("1"));
    assert!(rendered[2].contains("2"));
}

#[test]
fn test_gfm_table_invalid_separator() {
    // Missing separator row
    let lines = vec!["| Name | Age |", "| Alice | 30 |"];
    let table = super::GfmTable::parse(&lines);
    assert!(table.is_none());
}

#[test]
fn test_gfm_table_in_markdown() {
    let markdown = r#"# Table Test

Here is a table:

| Item | Price |
|------|-------|
| Apple | $1 |
| Orange | $2 |

End of table.
"#;
    let result = Pdf::from_markdown(markdown);
    assert!(result.is_ok());
}

#[test]
fn test_is_table_line() {
    assert!(super::is_table_line("| A | B |"));
    assert!(super::is_table_line("|---|---|"));
    assert!(super::is_table_line("| Cell |"));
    assert!(!super::is_table_line("Not a table"));
    assert!(!super::is_table_line("| Only one pipe"));
    assert!(!super::is_table_line(""));
}

#[test]
fn test_pdf_from_image_bytes_jpeg() {
    // Minimal valid JPEG bytes (just header + EOF markers)
    // This is a 1x1 white JPEG
    let jpeg_bytes: Vec<u8> = vec![
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00,
        0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x08, 0x06, 0x06, 0x07, 0x06,
        0x05, 0x08, 0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D, 0x0C, 0x0B, 0x0B,
        0x0C, 0x19, 0x12, 0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F, 0x1E, 0x1D, 0x1A, 0x1C, 0x1C, 0x20,
        0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C, 0x23, 0x1C, 0x1C, 0x28, 0x37, 0x29, 0x2C, 0x30, 0x31,
        0x34, 0x34, 0x34, 0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32, 0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF,
        0xC0, 0x00, 0x0B, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x11, 0x00, 0xFF, 0xC4, 0x00,
        0x1F, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
        0xFF, 0xC4, 0x00, 0xB5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05, 0x05,
        0x04, 0x04, 0x00, 0x00, 0x01, 0x7D, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
        0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
        0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A,
        0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37,
        0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56,
        0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75,
        0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93,
        0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9,
        0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6,
        0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
        0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7,
        0xF8, 0xF9, 0xFA, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0xFB, 0xD5,
        0xDB, 0x20, 0xA8, 0xF9, 0xFF, 0xD9,
    ];

    let result = Pdf::from_image_bytes(&jpeg_bytes);
    assert!(result.is_ok(), "Failed to create PDF from JPEG: {:?}", result.err());

    let pdf = result.unwrap();
    assert!(!pdf.as_bytes().is_empty());
    assert!(pdf.as_bytes().starts_with(b"%PDF"));
}

#[test]
fn test_pdf_from_images_empty() {
    let paths: Vec<&str> = vec![];
    let result = Pdf::from_images(&paths);
    assert!(result.is_err());
}

#[test]
fn test_calculate_image_page_layout() {
    use crate::writer::ColorSpace;
    use crate::writer::ImageData;

    let builder = PdfBuilder::new().page_size(PageSize::Letter);

    // Create a test image (100x50 pixels)
    let image = ImageData::new(100, 50, ColorSpace::DeviceRGB, vec![0; 15000]);

    let (page_w, page_h, x, y, w, h) = builder.calculate_image_page_layout(&image);

    // Page should be Letter size
    assert_eq!(page_w, 612.0);
    assert_eq!(page_h, 792.0);

    // Image should fit within margins and maintain aspect ratio
    assert!(w > 0.0);
    assert!(h > 0.0);
    assert!((w / h - 2.0).abs() < 0.01); // Aspect ratio should be 2:1

    // Image should be centered
    assert!(x > 0.0);
    assert!(y > 0.0);
}

#[test]
fn test_pdf_from_bytes() {
    // Create a PDF, get its bytes, then open via from_bytes
    let pdf = Pdf::from_text("Hello from bytes").unwrap();
    let bytes = pdf.into_bytes();
    assert!(!bytes.is_empty());

    let mut reopened = Pdf::from_bytes(bytes).unwrap();
    assert_eq!(reopened.page_count().unwrap(), 1);
}

#[test]
fn test_pdf_from_bytes_invalid() {
    let result = Pdf::from_bytes(vec![0, 1, 2, 3]);
    assert!(result.is_err());
}

#[test]
fn test_pdf_from_bytes_edit_and_save() {
    let pdf = Pdf::from_text("Editable content").unwrap();
    let bytes = pdf.into_bytes();

    let mut doc = Pdf::from_bytes(bytes).unwrap();
    // Should be able to access pages
    let count = doc.page_count().unwrap();
    assert_eq!(count, 1);
    // Should be able to save to bytes
    let saved = doc.save_to_bytes().unwrap();
    assert!(!saved.is_empty());
}

/// A source line longer than the measure is broken into lines that each
/// end inside the right margin, with every word kept in order.
#[test]
fn test_long_markdown_line_is_laid_out_inside_the_right_margin() {
    let text = (0..60)
        .map(|i| ["lorem", "ipsum", "dolor", "amet"][i % 4])
        .collect::<Vec<_>>()
        .join(" ");
    for source in [text.clone(), format!("**{text}**"), format!("- {text}")] {
        let pdf = Pdf::from_markdown(&source).unwrap();
        let doc = crate::PdfDocument::from_bytes(pdf.into_bytes()).unwrap();
        let chars = doc.extract_chars(0).unwrap();
        let right = chars
            .iter()
            .map(|c| c.bbox.x + c.bbox.width)
            .fold(f32::MIN, f32::max);
        assert!(right <= 612.0 - 72.0 + 0.5, "{source:.20}: right edge {right}");
        let baselines = {
            let mut ys: Vec<i32> = chars.iter().map(|c| c.origin_y.round() as i32).collect();
            ys.sort_unstable();
            ys.dedup();
            ys.len()
        };
        assert!(baselines >= 3, "{source:.20}: {baselines} lines");
        let drawn: String = chars
            .iter()
            .map(|c| c.char)
            .filter(|c| c.is_alphabetic())
            .collect();
        let want: String = text.chars().filter(|c| c.is_alphabetic()).collect();
        assert_eq!(drawn, want, "{source:.20}");
    }
}

/// A row with fewer cells than the header stays as it is, and one with more is cut: a
/// wide header before many short lines would else make a cell for each of its columns in
/// every one of them.
#[test]
fn test_gfm_table_rows_are_not_filled_to_the_width_of_the_header() {
    let header = "|a".repeat(300) + "|";
    let separator = "|-".repeat(300) + "|";
    let mut lines = vec![header.as_str(), separator.as_str()];
    let long = "|x".repeat(301) + "|";
    lines.extend(["|1|2|", "|3|", &long]);
    let table = super::GfmTable::parse(&lines).expect("table");
    let cells: Vec<usize> = table.rows.iter().map(Vec::len).collect();
    assert_eq!(cells, [2, 1, 300]);
}

/// The labels of pages are read once, however many pages are asked for.
#[test]
fn test_the_label_of_each_page_is_read_from_labels_read_once() {
    let pages = 20;
    let source = Pdf::from_text(&"line\n\n".repeat(2000))
        .unwrap()
        .into_bytes();
    let mut pdf = Pdf::from_bytes(source).expect("open");
    let pages = pdf.page_count().expect("count").min(pages);
    assert!(pages > 3);
    crate::extractors::page_labels::EXTRACTS.with(|count| count.set(0));
    let labels: Vec<String> = (0..pages)
        .map(|page| pdf.page_label(page).expect("label"))
        .collect();
    let expected: Vec<String> = (1..=pages).map(|number| number.to_string()).collect();
    assert_eq!(labels, expected);
    let read = crate::extractors::page_labels::EXTRACTS.with(|count| count.get());
    assert_eq!(read, 1);
}
