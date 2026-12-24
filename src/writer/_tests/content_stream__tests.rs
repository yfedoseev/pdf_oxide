use super::*;
use crate::elements::{FontSpec, TextStyle};
use crate::geometry::Rect;

#[test]
fn test_an_operand_that_is_not_finite_is_refused() {
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let mut b = ContentStreamBuilder::new();
        b.op(ContentStreamOp::Transform(1.0, 0.0, 0.0, 1.0, bad, 0.0));
        assert!(b.build().is_err(), "{bad}");
    }
    // Text that says `inf` is text.
    let mut b = ContentStreamBuilder::new();
    b.op(ContentStreamOp::ShowText("inf NaN".to_string()));
    assert!(b.build().is_ok());
}

#[test]
fn artifact_properties_use_only_registered_entries() {
    use crate::model::{ArtifactType, PaginationSubtype};
    let area = Rect::new(10.0, 20.0, 30.0, 40.0);
    let props = |a: ArtifactType| artifact_properties(&a, &area, None);
    assert_eq!(
        props(ArtifactType::Pagination(PaginationSubtype::PageNumber)),
        ("Pagination".to_string(), None, None)
    );
    assert_eq!(
        props(ArtifactType::Pagination(PaginationSubtype::Header)),
        ("Pagination".to_string(), Some("Header".to_string()), None)
    );
    assert_eq!(
        props(ArtifactType::Background),
        ("Background".to_string(), None, Some([10.0, 20.0, 40.0, 60.0]))
    );
    assert_eq!(props(ArtifactType::Layout), ("Layout".to_string(), None, None));
    assert_eq!(props(ArtifactType::Generic), (String::new(), None, None));
}

#[test]
fn a_generic_artifact_is_written_as_a_bare_marked_content_sequence() {
    let mut builder = ContentStreamBuilder::new();
    builder.op(ContentStreamOp::BeginArtifact {
        artifact_type: String::new(),
        subtype: None,
        bbox: None,
    });
    builder.op(ContentStreamOp::EndArtifact);
    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("/Artifact BMC"), "{content}");
    assert!(!content.contains("/Type"), "{content}");
}

#[test]
fn transformed_box_encloses_the_moved_corners() {
    let area = Rect::new(1.0, 2.0, 3.0, 3.0);
    assert_eq!(transformed_box(&area, None), [1.0, 2.0, 4.0, 5.0]);
    assert_eq!(
        transformed_box(&area, Some([2.0, 0.0, 0.0, 3.0, 10.0, 20.0])),
        [12.0, 26.0, 18.0, 35.0]
    );
    assert_eq!(
        transformed_box(&area, Some([0.0, 1.0, -1.0, 0.0, 0.0, 0.0])),
        [-5.0, 1.0, -2.0, 4.0]
    );
}

/// Text the caller handed us that cannot be encoded is reported, not
/// silently replaced.
///
/// Every other silent-loss site in this crate loses content it FAILED TO
/// READ. This one destroys content it was GIVEN: a code point outside
/// WinAnsiEncoding becomes `?` and the call returns `Ok(())`, so the
/// document the caller gets back is not the document they asked for and
/// nothing in the API says so.
///
/// The substitution itself is correct — ISO 32000-1:2008 §9.6.6.4
/// (`docs/spec/pdf.md`:18466) ties a simple font's codes to
/// WinAnsiEncoding, and carrying the rest needs an embedded composite font
/// under §9.7, which is the caller's decision. Only the silence was wrong.
#[test]
fn test_unencodable_text_is_reported_not_silently_substituted() {
    let _ = crate::extractors::warnings::drain_global_warnings();

    let mut builder = ContentStreamBuilder::new();
    builder
        .begin_text()
        .set_font("Helvetica", 12.0)
        .text("Ελληνικά", 72.0, 720.0)
        .end_text();
    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Premise: the characters really are being replaced. If they survived,
    // there would be nothing to report and this test would prove nothing.
    assert!(
        content.contains('?'),
        "premise: the Greek must actually be substituted.\nGot: {content}"
    );

    let reported = crate::extractors::warnings::drain_global_warnings();
    assert!(
        reported
            .iter()
            .any(|w| w.message.contains("WinAnsiEncoding") && w.message.contains("U+")),
        "the caller's own text was replaced with '?' and nothing said so.\nGot: {reported:?}"
    );
}

/// The counter-case: text that encodes cleanly reports nothing. Without
/// it, warning unconditionally would satisfy the test above and stamp every
/// ordinary string with a false alarm.
#[test]
fn test_encodable_text_reports_nothing() {
    let _ = crate::extractors::warnings::drain_global_warnings();

    let mut builder = ContentStreamBuilder::new();
    builder
        .begin_text()
        .set_font("Helvetica", 12.0)
        .text("Ordinary Latin text, with (parens) and a dash — too", 72.0, 720.0)
        .end_text();
    let _ = builder.build().unwrap();

    let reported: Vec<_> = crate::extractors::warnings::drain_global_warnings()
        .into_iter()
        .filter(|w| w.message.contains("WinAnsiEncoding"))
        .collect();
    assert!(
        reported.is_empty(),
        "nothing was lost, so nothing may be reported.\nGot: {reported:?}"
    );
}

#[test]
fn test_simple_text() {
    let mut builder = ContentStreamBuilder::new();
    builder
        .begin_text()
        .set_font("Helvetica", 12.0)
        .text("Hello, World!", 72.0, 720.0)
        .end_text();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("BT"));
    assert!(content.contains("/Helvetica 12 Tf"));
    assert!(content.contains("(Hello, World!) Tj"));
    assert!(content.contains("ET"));
}

#[test]
fn test_text_content_element() {
    let text_content = TextContent {
        artifact_type: None,
        text: "Test".to_string(),
        bbox: Rect::new(100.0, 700.0, 50.0, 12.0),
        font: FontSpec::new("Helvetica", 12.0),
        style: TextStyle::default(),
        reading_order: Some(0),
        origin: None,
        rotation_degrees: None,
        matrix: None,
    };

    let mut builder = ContentStreamBuilder::new();
    builder.add_element(&ContentElement::Text(text_content));
    builder.end_text();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("BT"));
    assert!(content.contains("100 700"));
    assert!(content.contains("(Test) Tj"));
    assert!(content.contains("ET"));
}

#[test]
fn test_path_operations() {
    let mut builder = ContentStreamBuilder::new();
    builder
        .stroke_color(Color::black())
        .op(ContentStreamOp::SetLineWidth(1.0))
        .op(ContentStreamOp::MoveTo(0.0, 0.0))
        .op(ContentStreamOp::LineTo(100.0, 100.0))
        .stroke();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("0 0 0 RG"));
    assert!(content.contains("1 w"));
    assert!(content.contains("0 0 m"));
    assert!(content.contains("100 100 l"));
    assert!(content.contains("S"));
}

#[test]
fn test_marked_content_operators() {
    let mut builder = ContentStreamBuilder::new();

    builder
        .op(ContentStreamOp::BeginMarkedContentDict {
            tag: "P".to_string(),
            mcid: 0,
        })
        .op(ContentStreamOp::EndMarkedContent);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/P <</MCID 0>> BDC"));
    assert!(content.contains("EMC"));
}

#[test]
fn test_mcid_allocation() {
    let mut builder = ContentStreamBuilder::new();
    assert_eq!(builder.next_mcid(), 0);
    assert_eq!(builder.next_mcid(), 1);
    assert_eq!(builder.next_mcid(), 2);
}

#[test]
fn test_structure_element_with_text() {
    use crate::elements::FontSpec;
    use crate::geometry::Rect;

    let text_content = TextContent {
        artifact_type: None,
        text: "Hello".to_string(),
        bbox: Rect::new(100.0, 700.0, 50.0, 12.0),
        font: FontSpec::new("Helvetica", 12.0),
        style: TextStyle::default(),
        reading_order: Some(0),
        origin: None,
        rotation_degrees: None,
        matrix: None,
    };

    let structure = StructureElement {
        structure_type: "P".to_string(),
        bbox: Rect::new(100.0, 700.0, 200.0, 50.0),
        children: vec![ContentElement::Text(text_content)],
        reading_order: Some(0),
        alt_text: None,
        language: None,
    };

    let mut builder = ContentStreamBuilder::new();
    builder.add_structure_element(&structure);
    builder.end_text();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/P <</MCID 0>> BDC"));
    assert!(content.contains("EMC"));
    assert!(content.contains("(Hello) Tj"));
}

#[test]
fn test_nested_structure_elements() {
    use crate::geometry::Rect;

    let inner_structure = StructureElement {
        structure_type: "Span".to_string(),
        bbox: Rect::new(100.0, 700.0, 50.0, 12.0),
        children: vec![],
        reading_order: None,
        alt_text: None,
        language: None,
    };

    let outer_structure = StructureElement {
        structure_type: "P".to_string(),
        bbox: Rect::new(100.0, 700.0, 200.0, 50.0),
        children: vec![ContentElement::Structure(inner_structure)],
        reading_order: Some(0),
        alt_text: None,
        language: None,
    };

    let mut builder = ContentStreamBuilder::new();
    builder.add_structure_element(&outer_structure);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Should have BDC/EMC pairs for both outer and inner structures
    assert!(content.contains("/P <</MCID 0>> BDC"));
    assert!(content.contains("/Span <</MCID 1>> BDC"));

    // Count EMC to ensure proper nesting
    let emc_count = content.matches("EMC").count();
    assert_eq!(emc_count, 2);
}

#[test]
fn test_rectangle() {
    let mut builder = ContentStreamBuilder::new();
    builder.rect(72.0, 72.0, 468.0, 648.0).stroke();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("72 72 468 648 re"));
    assert!(content.contains("S"));
}

#[test]
fn test_escaped_text() {
    let mut builder = ContentStreamBuilder::new();
    builder
        .begin_text()
        .set_font("Helvetica", 12.0)
        .text("Text with (parens) and \\backslash", 72.0, 720.0)
        .end_text();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("\\(parens\\)"));
    assert!(content.contains("\\\\backslash"));
}

#[test]
fn test_font_mapping() {
    let builder = ContentStreamBuilder::new();

    assert_eq!(builder.map_font_name("Arial", false), "Helvetica");
    assert_eq!(builder.map_font_name("Arial", true), "Helvetica-Bold");
    assert_eq!(builder.map_font_name("Times New Roman", false), "Times-Roman");
    assert_eq!(builder.map_font_name("Courier", false), "Courier");
}

/// An earlier report core: an explicit Standard-14 PostScript name (with or
/// without a style flag) must resolve to *itself*, not collapse to
/// the regular family face. Also covers the oblique path that did
/// not exist before. Symbol/ZapfDingbats are intentionally NOT
/// routed (they need built-in non-WinAnsi encodings and aren't in
/// the page font set) — they fall through to Helvetica.
#[test]
fn test_font_mapping_explicit_standard14() {
    let b = ContentStreamBuilder::new();

    // Every Latin Standard-14 face round-trips by name.
    for f in [
        "Helvetica",
        "Helvetica-Bold",
        "Helvetica-Oblique",
        "Helvetica-BoldOblique",
        "Times-Roman",
        "Times-Bold",
        "Times-Italic",
        "Times-BoldItalic",
        "Courier",
        "Courier-Bold",
        "Courier-Oblique",
        "Courier-BoldOblique",
    ] {
        assert_eq!(b.map_font_name(f, false), f, "{f} did not round-trip");
    }

    // The style flag composes with a name-derived style.
    assert_eq!(b.map_font_name("Helvetica", true), "Helvetica-Bold");
    assert_eq!(b.map_font_name("Helvetica-Oblique", true), "Helvetica-BoldOblique");

    // Case-insensitive, and generic styled aliases.
    assert_eq!(b.map_font_name("helvetica-bold", false), "Helvetica-Bold");
    assert_eq!(b.map_font_name("Arial Bold", false), "Helvetica-Bold");
    assert_eq!(b.map_font_name("Times New Roman Italic", false), "Times-Italic");

    // Symbol / ZapfDingbats are NOT routed by this function: they
    // use built-in (non-WinAnsi) encodings and aren't pre-registered
    // in the page /Font dict, so emitting their names would yield a
    // dangling Tf (Copilot review on an earlier report caught this). They
    // fall through to the Helvetica fallback; callers who actually
    // need Symbol/ZapfDingbats must use the embedded-font path.
    assert_eq!(b.map_font_name("Symbol", false), "Helvetica");
    assert_eq!(b.map_font_name("Symbol", true), "Helvetica-Bold");
    assert_eq!(b.map_font_name("ZapfDingbats", true), "Helvetica-Bold");
}

#[test]
fn test_table_content_rendering() {
    use crate::elements::{TableCellContent, TableContent, TableContentStyle, TableRowContent};

    // Create a simple 2x2 table
    let mut table = TableContent::new(Rect::new(72.0, 600.0, 200.0, 100.0));
    table.column_widths = vec![100.0, 100.0];
    table.style = TableContentStyle::bordered();

    // Header row
    let header = TableRowContent::header(vec![
        TableCellContent::header("Name"),
        TableCellContent::header("Value"),
    ]);
    table.add_row(header);

    // Data row
    let row =
        TableRowContent::new(vec![TableCellContent::new("Item"), TableCellContent::new("100")]);
    table.add_row(row);

    let mut builder = ContentStreamBuilder::new();
    builder.add_element(&ContentElement::Table(table));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Should contain graphics state operations
    assert!(content.contains("q")); // Save state
    assert!(content.contains("Q")); // Restore state

    // Should contain text for cells
    assert!(content.contains("(Name) Tj"));
    assert!(content.contains("(Value) Tj"));
    assert!(content.contains("(Item) Tj"));
    assert!(content.contains("(100) Tj"));

    // Should contain stroke operations for borders
    assert!(content.contains("re")); // Rectangle
    assert!(content.contains("S")); // Stroke

    // No pending images
    assert!(builder.pending_images().is_empty());
}

/// Rows that give no height share the table's.
#[test]
fn test_rows_without_a_height_share_the_height_of_their_table() {
    use crate::elements::{TableCellContent, TableContent, TableContentStyle, TableRowContent};
    let mut table = TableContent::new(Rect::new(72.0, 600.0, 200.0, 100.0));
    table.column_widths = vec![200.0];
    table.style = TableContentStyle::bordered();
    for text in ["One", "Two", "Three", "Four"] {
        table.add_row(TableRowContent::new(vec![TableCellContent::new(text)]));
    }
    let mut builder = ContentStreamBuilder::new();
    builder.add_element(&ContentElement::Table(table));
    let content = String::from_utf8(builder.build().unwrap()).unwrap();
    let heights_of = |operator: &str| -> Vec<f32> {
        let lines = content.lines().filter(|line| line.ends_with(operator));
        lines
            .map(|line| {
                let numbers: Vec<&str> = line.split_whitespace().collect();
                numbers[numbers.len() - 2].parse().unwrap()
            })
            .collect()
    };
    let borders: Vec<f32> = heights_of(" l")
        .into_iter()
        .filter(|y| *y != 600.0)
        .collect();
    assert_eq!(borders, [675.0, 650.0, 625.0], "{content}");
    let texts: Vec<f32> = [" Td", " Tm"].into_iter().flat_map(heights_of).collect();
    assert_eq!(texts.len(), 4, "{content}");
}

/// Without widths for its columns, the cells of a row share its width.
#[test]
fn test_cells_without_widths_share_the_width_of_their_table() {
    use crate::elements::{TableCellContent, TableContent, TableRowContent};
    let mut table = TableContent::new(Rect::new(72.0, 600.0, 200.0, 100.0));
    table.style.cell_padding = 5.0;
    let cells = ["One", "Two", "Three", "Four"].map(TableCellContent::new);
    table.add_row(TableRowContent::new(cells.to_vec()));
    let mut builder = ContentStreamBuilder::new();
    builder.add_element(&ContentElement::Table(table));
    let content = String::from_utf8(builder.build().unwrap()).unwrap();
    let starts: Vec<f32> = content
        .lines()
        .filter(|line| line.ends_with(" Tm"))
        .map(|line| line.split_whitespace().nth(4).unwrap().parse().unwrap())
        .collect();
    assert_eq!(starts, [77.0, 127.0, 177.0, 227.0], "{content}");
}

#[test]
fn test_image_content_rendering() {
    use crate::elements::{ColorSpace, ImageContent, ImageFormat};

    // Create a test image
    let image = ImageContent {
        bbox: Rect::new(100.0, 500.0, 200.0, 150.0),
        format: ImageFormat::Jpeg,
        data: vec![0xFF, 0xD8, 0xFF, 0xE0], // JPEG magic bytes
        width: 800,
        height: 600,
        bits_per_component: 8,
        color_space: ColorSpace::RGB,
        reading_order: Some(0),
        alt_text: Some("Test image".to_string()),
        horizontal_dpi: None,
        vertical_dpi: None,
        soft_mask: None,
        matrix: None,
        is_artifact: false,
        colour_data: None,
    };

    let mut builder = ContentStreamBuilder::new();
    builder.add_element(&ContentElement::Image(image));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Should contain image drawing operations
    assert!(content.contains("q")); // Save state
    assert!(content.contains("Q")); // Restore state
    assert!(content.contains("cm")); // Transform matrix
    assert!(content.contains("Do")); // Paint XObject

    // Should have one pending image
    let pending = builder.pending_images();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].resource_id, "Im1");
    assert_eq!(pending[0].image.width, 800);
    assert_eq!(pending[0].image.height, 600);
}

#[test]
fn test_mixed_content_elements() {
    use crate::elements::{
        ColorSpace, ImageContent, ImageFormat, TableCellContent, TableContent, TableContentStyle,
        TableRowContent,
    };

    let mut builder = ContentStreamBuilder::new();

    // Add text
    let text_content = TextContent {
        artifact_type: None,
        text: "Header".to_string(),
        bbox: Rect::new(72.0, 720.0, 100.0, 14.0),
        font: FontSpec::new("Helvetica", 14.0),
        style: TextStyle::default(),
        reading_order: Some(0),
        origin: None,
        rotation_degrees: None,
        matrix: None,
    };
    builder.add_element(&ContentElement::Text(text_content));

    // Add table
    let mut table = TableContent::new(Rect::new(72.0, 600.0, 200.0, 50.0));
    table.column_widths = vec![200.0];
    table.style = TableContentStyle::minimal();
    table.add_row(TableRowContent::new(vec![TableCellContent::new("Row 1")]));
    builder.add_element(&ContentElement::Table(table));

    // Add image
    let image = ImageContent {
        bbox: Rect::new(72.0, 400.0, 100.0, 100.0),
        format: ImageFormat::Png,
        data: vec![0x89, 0x50, 0x4E, 0x47], // PNG magic bytes
        width: 200,
        height: 200,
        bits_per_component: 8,
        color_space: ColorSpace::RGB,
        reading_order: Some(2),
        alt_text: None,
        horizontal_dpi: None,
        vertical_dpi: None,
        soft_mask: None,
        matrix: None,
        is_artifact: false,
        colour_data: None,
    };
    builder.add_element(&ContentElement::Image(image));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Verify all content types are present
    assert!(content.contains("(Header) Tj")); // Text
    assert!(content.contains("(Row 1) Tj")); // Table cell text
    assert!(content.contains("/Im1 Do")); // Image

    // Should have one pending image
    assert_eq!(builder.pending_images().len(), 1);
}

#[test]
fn test_take_pending_images() {
    use crate::elements::{ColorSpace, ImageContent, ImageFormat};

    let image = ImageContent {
        bbox: Rect::new(0.0, 0.0, 100.0, 100.0),
        format: ImageFormat::Jpeg,
        data: vec![0xFF, 0xD8],
        width: 100,
        height: 100,
        bits_per_component: 8,
        color_space: ColorSpace::RGB,
        reading_order: None,
        alt_text: None,
        horizontal_dpi: None,
        vertical_dpi: None,
        soft_mask: None,
        matrix: None,
        is_artifact: false,
        colour_data: None,
    };

    let mut builder = ContentStreamBuilder::new();
    builder.add_element(&ContentElement::Image(image));

    // Take pending images
    let pending = builder.take_pending_images();
    assert_eq!(pending.len(), 1);

    // After taking, should be empty
    assert!(builder.pending_images().is_empty());
    assert!(builder.take_pending_images().is_empty());
}

// ========== Additional Coverage Tests ==========

#[test]
fn test_save_restore_state() {
    let mut builder = ContentStreamBuilder::new();
    builder.save_state().restore_state();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("q\n"));
    assert!(content.contains("Q\n"));
}

#[test]
fn test_transform_matrix() {
    let mut builder = ContentStreamBuilder::new();
    builder.transform(1.0, 0.0, 0.0, 1.0, 100.0, 200.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("1 0 0 1 100 200 cm"));
}

#[test]
fn test_translate() {
    let mut builder = ContentStreamBuilder::new();
    builder.translate(50.0, 75.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("1 0 0 1 50 75 cm"));
}

#[test]
fn test_scale() {
    let mut builder = ContentStreamBuilder::new();
    builder.scale(2.0, 3.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("2 0 0 3 0 0 cm"));
}

#[test]
fn test_rotate() {
    let mut builder = ContentStreamBuilder::new();
    builder.rotate(std::f32::consts::PI / 2.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("cm"));
}

#[test]
fn test_rotate_degrees() {
    let mut builder = ContentStreamBuilder::new();
    builder.rotate_degrees(90.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("cm"));
}

#[test]
fn test_fill_color() {
    let mut builder = ContentStreamBuilder::new();
    builder.fill_color(Color {
        r: 1.0,
        g: 0.0,
        b: 0.0,
    });

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("1 0 0 rg"));
}

#[test]
fn test_stroke_color() {
    let mut builder = ContentStreamBuilder::new();
    builder.stroke_color(Color {
        r: 0.0,
        g: 1.0,
        b: 0.0,
    });

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("0 1 0 RG"));
}

#[test]
fn test_set_fill_color_rgb() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_fill_color(0.5, 0.6, 0.7);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("0.5 0.6 0.7 rg"));
}

#[test]
fn test_set_stroke_color_rgb() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_stroke_color(0.1, 0.2, 0.3);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("0.1 0.2 0.3 RG"));
}

#[test]
fn test_set_line_width() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_line_width(2.5);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("2.5 w"));
}

#[test]
fn test_move_to_and_line_to() {
    let mut builder = ContentStreamBuilder::new();
    builder.move_to(10.0, 20.0).line_to(30.0, 40.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("10 20 m"));
    assert!(content.contains("30 40 l"));
}

#[test]
fn test_close_path() {
    let mut builder = ContentStreamBuilder::new();
    builder
        .move_to(0.0, 0.0)
        .line_to(100.0, 0.0)
        .line_to(100.0, 100.0)
        .close_path();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("h\n"));
}

#[test]
fn test_fill() {
    let mut builder = ContentStreamBuilder::new();
    builder.rect(0.0, 0.0, 100.0, 100.0).fill();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("re\n"));
    assert!(content.contains("f\n"));
}

#[test]
fn test_fill_stroke() {
    let mut builder = ContentStreamBuilder::new();
    builder.rect(0.0, 0.0, 100.0, 100.0).fill_stroke();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("B\n"));
}

#[test]
fn test_fill_even_odd() {
    let mut builder = ContentStreamBuilder::new();
    builder.rect(0.0, 0.0, 100.0, 100.0).fill_even_odd();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("f*\n"));
}

#[test]
fn test_fill_stroke_even_odd() {
    let mut builder = ContentStreamBuilder::new();
    builder.rect(0.0, 0.0, 100.0, 100.0).fill_stroke_even_odd();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("B*\n"));
}

#[test]
fn test_close_fill_stroke() {
    let mut builder = ContentStreamBuilder::new();
    builder
        .move_to(0.0, 0.0)
        .line_to(100.0, 0.0)
        .close_fill_stroke();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("b\n"));
}

#[test]
fn test_clip() {
    let mut builder = ContentStreamBuilder::new();
    builder.rect(10.0, 10.0, 200.0, 200.0).clip().end_path();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("W\n"));
    assert!(content.contains("n\n"));
}

#[test]
fn test_clip_even_odd() {
    let mut builder = ContentStreamBuilder::new();
    builder
        .rect(10.0, 10.0, 200.0, 200.0)
        .clip_even_odd()
        .end_path();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("W*\n"));
}

#[test]
fn test_clip_rect() {
    let mut builder = ContentStreamBuilder::new();
    builder.clip_rect(10.0, 10.0, 200.0, 200.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("10 10 200 200 re"));
    assert!(content.contains("W\n"));
    assert!(content.contains("n\n"));
}

#[test]
fn test_end_path() {
    let mut builder = ContentStreamBuilder::new();
    builder.rect(0.0, 0.0, 100.0, 100.0).end_path();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("n\n"));
}

#[test]
fn test_set_ext_gstate() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_ext_gstate("GS0");

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("/GS0 gs"));
}

#[test]
fn test_curve_to() {
    let mut builder = ContentStreamBuilder::new();
    builder
        .move_to(0.0, 0.0)
        .curve_to(10.0, 20.0, 30.0, 40.0, 50.0, 60.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("10 20 30 40 50 60 c"));
}

#[test]
fn test_curve_to_v() {
    let mut builder = ContentStreamBuilder::new();
    builder.move_to(0.0, 0.0).curve_to_v(10.0, 20.0, 30.0, 40.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("10 20 30 40 v"));
}

#[test]
fn test_curve_to_y() {
    let mut builder = ContentStreamBuilder::new();
    builder.move_to(0.0, 0.0).curve_to_y(10.0, 20.0, 30.0, 40.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("10 20 30 40 y"));
}

#[test]
fn test_circle() {
    let mut builder = ContentStreamBuilder::new();
    builder.circle(100.0, 100.0, 50.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    // Circle uses move_to and curve_to
    assert!(content.contains("m\n"));
    assert!(content.contains("c\n"));
    assert!(content.contains("h\n")); // close_path
}

#[test]
fn test_ellipse() {
    let mut builder = ContentStreamBuilder::new();
    builder.ellipse(200.0, 200.0, 80.0, 40.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("m\n"));
    assert!(content.contains("c\n"));
    assert!(content.contains("h\n"));
}

#[test]
fn test_rounded_rect() {
    let mut builder = ContentStreamBuilder::new();
    builder.rounded_rect(50.0, 50.0, 200.0, 100.0, 10.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    // Should contain move, line, and curve operations
    assert!(content.contains("m\n"));
    assert!(content.contains("l\n"));
    assert!(content.contains("c\n"));
    assert!(content.contains("h\n"));
}

#[test]
fn test_rounded_rect_large_radius() {
    let mut builder = ContentStreamBuilder::new();
    // Radius larger than half width -- should be clamped
    builder.rounded_rect(0.0, 0.0, 20.0, 40.0, 50.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("m\n"));
}

#[test]
fn test_set_line_cap() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_line_cap(LineCap::Round);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("1 J"));
}

#[test]
fn test_set_line_cap_square() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_line_cap(LineCap::Square);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("2 J"));
}

#[test]
fn test_set_line_join() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_line_join(LineJoin::Round);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("1 j"));
}

#[test]
fn test_set_line_join_bevel() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_line_join(LineJoin::Bevel);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("2 j"));
}

#[test]
fn test_set_miter_limit() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_miter_limit(10.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("10 M"));
}

#[test]
fn test_set_dash_pattern() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_dash_pattern(vec![3.0, 2.0], 0.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("[3 2] 0 d"));
}

#[test]
fn test_set_solid_line() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_solid_line();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("[] 0 d"));
}

#[test]
fn test_set_fill_color_space() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_fill_color_space("DeviceRGB");

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("/DeviceRGB cs"));
}

#[test]
fn test_set_stroke_color_space() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_stroke_color_space("DeviceCMYK");

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("/DeviceCMYK CS"));
}

#[test]
fn test_set_fill_color_n() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_fill_color_n(vec![0.1, 0.2, 0.3]);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("0.1 0.2 0.3 scn"));
}

#[test]
fn test_set_stroke_color_n() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_stroke_color_n(vec![0.4, 0.5]);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("0.4 0.5 SCN"));
}

#[test]
fn test_set_fill_color_cmyk() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_fill_color_cmyk(0.0, 1.0, 1.0, 0.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("0 1 1 0 k"));
}

#[test]
fn test_set_stroke_color_cmyk() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_stroke_color_cmyk(1.0, 0.0, 0.0, 0.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("1 0 0 0 K"));
}

#[test]
fn test_set_fill_pattern() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_fill_pattern("P1", vec![]);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("/P1 scn"));
}

#[test]
fn test_set_stroke_pattern() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_stroke_pattern("P2", vec![0.5]);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("0.5 /P2 SCN"));
}

#[test]
fn test_paint_shading() {
    let mut builder = ContentStreamBuilder::new();
    builder.paint_shading("Sh1");

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("/Sh1 sh"));
}

#[test]
fn test_draw_gradient_rect() {
    let mut builder = ContentStreamBuilder::new();
    builder.draw_gradient_rect("Sh0", 10.0, 20.0, 200.0, 100.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("q\n")); // save
    assert!(content.contains("10 20 200 100 re"));
    assert!(content.contains("W\n")); // clip
    assert!(content.contains("n\n")); // end path
    assert!(content.contains("/Sh0 sh"));
    assert!(content.contains("Q\n")); // restore
}

#[test]
fn test_paint_xobject() {
    let mut builder = ContentStreamBuilder::new();
    builder.op(ContentStreamOp::PaintXObject("Img0".to_string()));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("/Img0 Do"));
}

#[test]
fn test_close_stroke() {
    let mut builder = ContentStreamBuilder::new();
    builder.op(ContentStreamOp::CloseStroke);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("s\n"));
}

#[test]
fn test_close_fill_stroke_even_odd() {
    let mut builder = ContentStreamBuilder::new();
    builder.op(ContentStreamOp::CloseFillStrokeEvenOdd);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("b*\n"));
}

#[test]
fn test_set_fill_color_gray() {
    let mut builder = ContentStreamBuilder::new();
    builder.op(ContentStreamOp::SetFillColorGray(0.5));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("0.5 g"));
}

#[test]
fn test_set_stroke_color_gray() {
    let mut builder = ContentStreamBuilder::new();
    builder.op(ContentStreamOp::SetStrokeColorGray(0.75));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("0.75 G"));
}

#[test]
fn test_set_character_spacing() {
    let mut builder = ContentStreamBuilder::new();
    builder.op(ContentStreamOp::SetCharacterSpacing(2.0));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("2 Tc"));
}

#[test]
fn test_set_word_spacing() {
    let mut builder = ContentStreamBuilder::new();
    builder.op(ContentStreamOp::SetWordSpacing(5.0));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("5 Tw"));
}

#[test]
fn test_set_text_leading() {
    let mut builder = ContentStreamBuilder::new();
    builder.op(ContentStreamOp::SetTextLeading(14.0));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("14 TL"));
}

#[test]
fn test_next_line() {
    let mut builder = ContentStreamBuilder::new();
    builder.op(ContentStreamOp::NextLine);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("T*"));
}

#[test]
fn test_move_text() {
    let mut builder = ContentStreamBuilder::new();
    builder.op(ContentStreamOp::MoveText(10.0, -14.0));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("10 -14 Td"));
}

#[test]
fn test_set_text_matrix() {
    let mut builder = ContentStreamBuilder::new();
    builder.op(ContentStreamOp::SetTextMatrix(1.0, 0.0, 0.0, 1.0, 72.0, 720.0));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("1 0 0 1 72 720 Tm"));
}

#[test]
fn test_show_hex_text() {
    let mut builder = ContentStreamBuilder::new();
    builder.begin_text();
    builder.op(ContentStreamOp::ShowHexText("<0041004200>".to_string()));
    builder.end_text();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("<0041004200> Tj"));
}

#[test]
fn test_show_text_array() {
    let mut builder = ContentStreamBuilder::new();
    builder.begin_text();
    builder.op(ContentStreamOp::ShowTextArray(vec![
        TextArrayItem::Text("Hello".to_string()),
        TextArrayItem::Adjustment(-10.0),
        TextArrayItem::Text("World".to_string()),
    ]));
    builder.end_text();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("[(Hello) -10 (World) ] TJ"));
}

#[test]
fn test_show_text_array_with_hex() {
    let mut builder = ContentStreamBuilder::new();
    builder.begin_text();
    builder.op(ContentStreamOp::ShowTextArray(vec![
        TextArrayItem::HexText("<0041>".to_string()),
        TextArrayItem::Adjustment(-50.0),
        TextArrayItem::HexText("<0042>".to_string()),
    ]));
    builder.end_text();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("<0041>"));
    assert!(content.contains("<0042>"));
    assert!(content.contains("TJ"));
}

#[test]
fn test_raw_operator() {
    let mut builder = ContentStreamBuilder::new();
    builder.op(ContentStreamOp::Raw("% custom comment".to_string()));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("% custom comment"));
}

#[test]
fn test_draw_image() {
    let mut builder = ContentStreamBuilder::new();
    builder.draw_image("Im1", 100.0, 200.0, 300.0, 400.0);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("q\n"));
    assert!(content.contains("300 0 0 400 100 200 cm"));
    assert!(content.contains("/Im1 Do"));
    assert!(content.contains("Q\n"));
}

#[test]
fn test_hex_text_method() {
    let mut builder = ContentStreamBuilder::new();
    builder.begin_text();
    builder.set_font("F1", 12.0);
    builder.hex_text("<00410042>", 72.0, 720.0);
    builder.end_text();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("<00410042> Tj"));
}

#[test]
fn test_begin_text_idempotent() {
    let mut builder = ContentStreamBuilder::new();
    builder.begin_text();
    builder.begin_text(); // Should not add another BT
    builder.end_text();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    let bt_count = content.matches("BT\n").count();
    assert_eq!(bt_count, 1);
}

#[test]
fn test_end_text_idempotent() {
    let mut builder = ContentStreamBuilder::new();
    builder.end_text(); // Not in text -- should be no-op
    builder.begin_text();
    builder.end_text();
    builder.end_text(); // Should be no-op

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    let et_count = content.matches("ET\n").count();
    assert_eq!(et_count, 1);
}

#[test]
fn test_set_font_caching() {
    let mut builder = ContentStreamBuilder::new();
    builder.begin_text();
    builder.set_font("Helvetica", 12.0);
    builder.set_font("Helvetica", 12.0); // Same font, should not emit again
    builder.set_font("Helvetica", 14.0); // Different size, should emit
    builder.end_text();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    // Should have 2 Tf operations (not 3)
    let tf_count = content.matches("Tf\n").count();
    assert_eq!(tf_count, 2);
}

#[test]
fn test_ops_method() {
    let mut builder = ContentStreamBuilder::new();
    builder.ops(vec![
        ContentStreamOp::SaveState,
        ContentStreamOp::SetLineWidth(2.0),
        ContentStreamOp::RestoreState,
    ]);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("q\n"));
    assert!(content.contains("2 w\n"));
    assert!(content.contains("Q\n"));
}

#[test]
fn test_add_elements() {
    let text1 = TextContent {
        artifact_type: None,
        text: "First".to_string(),
        bbox: Rect::new(72.0, 720.0, 50.0, 12.0),
        font: FontSpec::new("Helvetica", 12.0),
        style: TextStyle::default(),
        reading_order: Some(0),
        origin: None,
        rotation_degrees: None,
        matrix: None,
    };
    let text2 = TextContent {
        artifact_type: None,
        text: "Second".to_string(),
        bbox: Rect::new(72.0, 700.0, 50.0, 12.0),
        font: FontSpec::new("Helvetica", 12.0),
        style: TextStyle::default(),
        reading_order: Some(1),
        origin: None,
        rotation_degrees: None,
        matrix: None,
    };

    let mut builder = ContentStreamBuilder::new();
    builder.add_elements(&[ContentElement::Text(text1), ContentElement::Text(text2)]);

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("(First) Tj"));
    assert!(content.contains("(Second) Tj"));
}

#[test]
fn test_escaped_special_chars() {
    let mut builder = ContentStreamBuilder::new();
    builder
        .begin_text()
        .set_font("Helvetica", 12.0)
        .text("line1\nline2\rtab\there", 72.0, 720.0)
        .end_text();

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("\\n"));
    assert!(content.contains("\\r"));
    assert!(content.contains("\\t"));
}

#[test]
fn test_font_mapping_sans_serif() {
    let builder = ContentStreamBuilder::new();
    assert_eq!(builder.map_font_name("sans-serif", false), "Helvetica");
}

#[test]
fn test_font_mapping_serif() {
    let builder = ContentStreamBuilder::new();
    assert_eq!(builder.map_font_name("serif", false), "Times-Roman");
    // Standard-14 bold serif is "Times-Bold": the old
    // "Times-Roman-Bold" was not a real Base-14 name and selected no
    // embedded resource, so bold serif text rendered as regular.
    assert_eq!(builder.map_font_name("serif", true), "Times-Bold");
}

#[test]
fn test_font_mapping_monospace() {
    let builder = ContentStreamBuilder::new();
    assert_eq!(builder.map_font_name("monospace", false), "Courier");
    assert_eq!(builder.map_font_name("monospace", true), "Courier-Bold");
}

#[test]
fn test_font_mapping_unknown() {
    let builder = ContentStreamBuilder::new();
    assert_eq!(builder.map_font_name("Unknown Font", false), "Helvetica");
    assert_eq!(builder.map_font_name("Unknown Font", true), "Helvetica-Bold");
}

#[test]
fn test_blend_mode_names() {
    assert_eq!(BlendMode::Normal.as_pdf_name(), "Normal");
    assert_eq!(BlendMode::Multiply.as_pdf_name(), "Multiply");
    assert_eq!(BlendMode::Screen.as_pdf_name(), "Screen");
    assert_eq!(BlendMode::Overlay.as_pdf_name(), "Overlay");
    assert_eq!(BlendMode::Darken.as_pdf_name(), "Darken");
    assert_eq!(BlendMode::Lighten.as_pdf_name(), "Lighten");
    assert_eq!(BlendMode::ColorDodge.as_pdf_name(), "ColorDodge");
    assert_eq!(BlendMode::ColorBurn.as_pdf_name(), "ColorBurn");
    assert_eq!(BlendMode::HardLight.as_pdf_name(), "HardLight");
    assert_eq!(BlendMode::SoftLight.as_pdf_name(), "SoftLight");
    assert_eq!(BlendMode::Difference.as_pdf_name(), "Difference");
    assert_eq!(BlendMode::Exclusion.as_pdf_name(), "Exclusion");
}

#[test]
fn test_blend_mode_default() {
    let mode = BlendMode::default();
    assert_eq!(mode.as_pdf_name(), "Normal");
}

#[test]
fn test_line_cap_default() {
    let cap = LineCap::default();
    assert_eq!(cap as u8, 0);
}

#[test]
fn test_line_join_default() {
    let join = LineJoin::default();
    assert_eq!(join as u8, 0);
}

#[test]
fn test_path_content_stroke_and_fill() {
    use crate::elements::PathContent;

    let path = PathContent {
        operations: vec![
            PathOperation::MoveTo(0.0, 0.0),
            PathOperation::LineTo(100.0, 0.0),
            PathOperation::LineTo(100.0, 100.0),
            PathOperation::ClosePath,
        ],
        stroke_color: Some(Color::black()),
        fill_color: Some(Color {
            r: 1.0,
            g: 0.0,
            b: 0.0,
        }),
        stroke_width: 2.0,
        bbox: Rect::new(0.0, 0.0, 100.0, 100.0),
        line_cap: Default::default(),
        line_join: Default::default(),
        dash_pattern: None,
        miter_limit: 10.0,
        even_odd_fill: false,
        matrix: None,
        reading_order: None,
        artifact_type: None,
        layer: None,
        clip_box: None,
    };

    let mut builder = ContentStreamBuilder::new();
    builder.add_element(&ContentElement::Path(path));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("B\n")); // FillStroke
}

#[test]
fn test_path_content_stroke_only() {
    use crate::elements::PathContent;

    let path = PathContent {
        operations: vec![
            PathOperation::MoveTo(0.0, 0.0),
            PathOperation::LineTo(100.0, 100.0),
        ],
        stroke_color: Some(Color::black()),
        fill_color: None,
        stroke_width: 1.0,
        bbox: Rect::new(0.0, 0.0, 100.0, 100.0),
        line_cap: Default::default(),
        line_join: Default::default(),
        dash_pattern: None,
        miter_limit: 10.0,
        even_odd_fill: false,
        matrix: None,
        reading_order: None,
        artifact_type: None,
        layer: None,
        clip_box: None,
    };

    let mut builder = ContentStreamBuilder::new();
    builder.add_element(&ContentElement::Path(path));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("S\n")); // Stroke only
}

#[test]
fn test_path_content_fill_only() {
    use crate::elements::PathContent;

    let path = PathContent {
        operations: vec![PathOperation::Rectangle(0.0, 0.0, 100.0, 100.0)],
        stroke_color: None,
        fill_color: Some(Color {
            r: 0.0,
            g: 0.0,
            b: 1.0,
        }),
        stroke_width: 0.0,
        bbox: Rect::new(0.0, 0.0, 100.0, 100.0),
        line_cap: Default::default(),
        line_join: Default::default(),
        dash_pattern: None,
        miter_limit: 10.0,
        even_odd_fill: false,
        matrix: None,
        reading_order: None,
        artifact_type: None,
        layer: None,
        clip_box: None,
    };

    let mut builder = ContentStreamBuilder::new();
    builder.add_element(&ContentElement::Path(path));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("f\n")); // Fill only
}

#[test]
fn test_path_content_no_stroke_no_fill() {
    use crate::elements::PathContent;

    let path = PathContent {
        operations: vec![
            PathOperation::MoveTo(0.0, 0.0),
            PathOperation::CurveTo(10.0, 20.0, 30.0, 40.0, 50.0, 60.0),
        ],
        stroke_color: None,
        fill_color: None,
        stroke_width: 0.0,
        bbox: Rect::new(0.0, 0.0, 50.0, 60.0),
        line_cap: Default::default(),
        line_join: Default::default(),
        dash_pattern: None,
        miter_limit: 10.0,
        even_odd_fill: false,
        matrix: None,
        reading_order: None,
        artifact_type: None,
        layer: None,
        clip_box: None,
    };

    let mut builder = ContentStreamBuilder::new();
    builder.add_element(&ContentElement::Path(path));

    let bytes = builder.build().unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(content.contains("n\n")); // EndPath
}

#[test]
fn test_empty_build() {
    let builder = ContentStreamBuilder::new();
    let bytes = builder.build().unwrap();
    assert!(bytes.is_empty());
}
