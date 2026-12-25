use super::*;

#[test]
fn test_header_version_must_be_a_defined_one() {
    for bad in ["abc", "2", "", "1.8", "1.7\n", "1.77", "2.0\n", "2.1"] {
        let mut writer = PdfWriter::with_config(PdfWriterConfig {
            version: bad.to_string(),
            ..PdfWriterConfig::default()
        });
        writer.add_letter_page().finish();
        assert!(writer.finish().is_err(), "{bad:?}");
    }
    let mut writer = PdfWriter::with_config(PdfWriterConfig {
        version: "1.4".to_string(),
        ..PdfWriterConfig::default()
    });
    writer.add_letter_page().finish();
    assert!(writer.finish().unwrap().starts_with(b"%PDF-1.4\n"));
    let mut writer = PdfWriter::with_config(PdfWriterConfig {
        version: "2.0".to_string(),
        ..PdfWriterConfig::default()
    });
    writer.add_letter_page().finish();
    assert!(writer.finish().unwrap().starts_with(b"%PDF-2.0\n"));
}

#[test]
fn test_object_streams_hold_at_most_the_group_size_and_cover_every_object() {
    let count = 2 * super::super::object_streams::OBJECTS_PER_OBJECT_STREAM + 1;
    let emitted: Vec<(u32, Object)> = (1..=count as u32)
        .map(|id| (id, Object::Integer(i64::from(id))))
        .collect();
    let mut output = b"%PDF-1.7\n".to_vec();
    let mut next_obj_id = count as u32 + 1;
    // Ids 1..=count are the documents; the catalog and info are among them.
    write_with_object_streams(
        &mut output,
        &emitted,
        &mut next_obj_id,
        (1, 2),
        false,
        &ObjectSerializer::compact(),
    )
    .expect("write");
    let text = String::from_utf8_lossy(&output).into_owned();
    assert_eq!(
        text.matches("/Type /ObjStm")
            .count()
            .max(text.matches("/Type/ObjStm").count()),
        3
    );
    // Three object streams and one cross-reference stream took the next ids.
    assert_eq!(next_obj_id, count as u32 + 1 + 3 + 1);
}

#[test]
fn test_xref_check_rejects_a_missing_or_repeated_object() {
    assert!(check_xref_covers_every_id([1, 2, 3].into_iter(), 4).is_ok());
    assert!(check_xref_covers_every_id(std::iter::empty(), 1).is_ok());
    // Object 2 allocated but never written.
    assert!(check_xref_covers_every_id([1, 3].into_iter(), 4).is_err());
    // The last allocated object never written.
    assert!(check_xref_covers_every_id([1, 2].into_iter(), 4).is_err());
    // The same object written twice.
    assert!(check_xref_covers_every_id([1, 2, 2].into_iter(), 4).is_err());
}

#[test]
fn test_tagged_document_without_language_fails_to_finish() {
    let mut writer = PdfWriter::with_config(PdfWriterConfig::default().tagged_pdf_ua1());
    writer.add_letter_page().finish();
    let err = writer.finish().expect_err("PDF/UA needs a language");
    assert!(err.to_string().contains("natural language"), "{err}");

    let mut writer = PdfWriter::with_config(
        PdfWriterConfig::default()
            .tagged_pdf_ua1()
            .with_language("de"),
    );
    writer.add_letter_page().finish();
    let (bytes, warnings) = writer.finish_with_warnings().unwrap();
    assert!(warnings.is_empty());
    assert!(String::from_utf8_lossy(&bytes).contains("/Lang (de)"));
}

#[test]
fn test_create_empty_pdf() {
    let writer = PdfWriter::new();
    let mut writer = writer;
    writer.add_letter_page().finish();
    let bytes = writer.finish().unwrap();

    let content = String::from_utf8_lossy(&bytes);
    assert!(content.starts_with("%PDF-1.7"));
    assert!(content.contains("/Type /Catalog"));
    assert!(content.contains("/Type /Pages"));
    assert!(content.contains("/Type /Page"));
    assert!(content.contains("%%EOF"));
}

#[test]
fn test_pdf_with_text() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.add_text("Hello, World!", 72.0, 720.0, "Helvetica", 12.0);
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Type /Font"));
    assert!(content.contains("/BaseFont /Helvetica"));
    assert!(content.contains("BT"));
    assert!(content.contains("(Hello, World!) Tj"));
    assert!(content.contains("ET"));
}

#[test]
fn test_pdf_with_metadata() {
    let config = PdfWriterConfig::default()
        .with_title("Test Document")
        .with_author("Test Author");

    let mut writer = PdfWriter::with_config(config);
    writer.add_letter_page().finish();

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Title (Test Document)"));
    assert!(content.contains("/Author (Test Author)"));
}

#[test]
fn test_multiple_pages() {
    let mut writer = PdfWriter::new();
    writer.add_letter_page().finish();
    writer.add_a4_page().finish();

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Count 2"));
    // Two MediaBox entries for different page sizes
    assert!(content.contains("[0 0 612 792]")); // Letter
    assert!(content.contains("[0 0 595 842]")); // A4
}

#[test]
fn test_page_builder() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.add_text("Line 1", 72.0, 720.0, "Helvetica", 12.0);
        page.add_text("Line 2", 72.0, 700.0, "Helvetica", 12.0);
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    assert!(!bytes.is_empty());
}

#[test]
fn test_pdf_with_link_annotation() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.add_text("Click here to visit Rust", 72.0, 720.0, "Helvetica", 12.0);
        page.link(Rect::new(72.0, 720.0, 150.0, 12.0), "https://www.rust-lang.org");
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Verify annotation structure
    assert!(content.contains("/Type /Annot"));
    assert!(content.contains("/Subtype /Link"));
    assert!(content.contains("/Annots"));
    assert!(content.contains("rust-lang.org"));
}

#[test]
fn test_pdf_with_internal_link() {
    let mut writer = PdfWriter::new();

    // Page 1 with link to page 2
    {
        let mut page = writer.add_letter_page();
        page.add_text("Go to page 2", 72.0, 720.0, "Helvetica", 12.0);
        page.internal_link(Rect::new(72.0, 720.0, 100.0, 12.0), 1);
        page.finish();
    }

    // Page 2 (target)
    {
        let mut page = writer.add_letter_page();
        page.add_text("This is page 2", 72.0, 720.0, "Helvetica", 12.0);
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Type /Annot"));
    assert!(content.contains("/Subtype /Link"));
    assert!(content.contains("/Dest")); // Destination for internal link
    assert!(content.contains("/Fit")); // Fit mode
}

#[test]
fn test_pdf_with_multiple_annotations() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.link(Rect::new(72.0, 720.0, 100.0, 12.0), "https://example1.com");
        page.link(Rect::new(72.0, 700.0, 100.0, 12.0), "https://example2.com");
        page.link(Rect::new(72.0, 680.0, 100.0, 12.0), "https://example3.com");
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Count occurrences of /Type /Annot
    let annot_count = content.matches("/Type /Annot").count();
    assert_eq!(annot_count, 3, "Expected 3 annotations");
}

#[test]
fn test_pdf_with_highlight() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.add_text("Important text to highlight", 72.0, 720.0, "Helvetica", 12.0);
        page.highlight_rect(Rect::new(72.0, 720.0, 150.0, 12.0));
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Type /Annot"));
    assert!(content.contains("/Subtype /Highlight"));
    assert!(content.contains("/QuadPoints"));
    assert!(content.contains("/Annots"));
}

#[test]
fn test_pdf_with_all_text_markup_types() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        // Add all four text markup types
        page.highlight_rect(Rect::new(72.0, 720.0, 100.0, 12.0));
        page.underline_rect(Rect::new(72.0, 700.0, 100.0, 12.0));
        page.strikeout_rect(Rect::new(72.0, 680.0, 100.0, 12.0));
        page.squiggly_rect(Rect::new(72.0, 660.0, 100.0, 12.0));
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Highlight"));
    assert!(content.contains("/Subtype /Underline"));
    assert!(content.contains("/Subtype /StrikeOut"));
    assert!(content.contains("/Subtype /Squiggly"));

    // Should have 4 annotations
    let annot_count = content.matches("/Type /Annot").count();
    assert_eq!(annot_count, 4, "Expected 4 text markup annotations");
}

#[test]
fn test_pdf_with_mixed_annotations() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        // Mix link and text markup annotations
        page.link(Rect::new(72.0, 720.0, 100.0, 12.0), "https://example.com");
        page.highlight_rect(Rect::new(72.0, 700.0, 100.0, 12.0));
        page.underline_rect(Rect::new(72.0, 680.0, 100.0, 12.0));
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Should have 3 annotations total
    let annot_count = content.matches("/Type /Annot").count();
    assert_eq!(annot_count, 3, "Expected 3 mixed annotations");

    assert!(content.contains("/Subtype /Link"));
    assert!(content.contains("/Subtype /Highlight"));
    assert!(content.contains("/Subtype /Underline"));
}

#[test]
fn test_pdf_with_sticky_note() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.add_text("Document with a note", 72.0, 720.0, "Helvetica", 12.0);
        page.sticky_note(Rect::new(72.0, 700.0, 24.0, 24.0), "This is an important note!");
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Type /Annot"));
    assert!(content.contains("/Subtype /Text"));
    assert!(content.contains("/Name /Note"));
    assert!(content.contains("/Annots"));
    assert!(content.contains("important note"));
}

#[test]
fn test_pdf_with_comment_annotation() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.comment(Rect::new(72.0, 720.0, 24.0, 24.0), "Review comment here");
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Type /Annot"));
    assert!(content.contains("/Subtype /Text"));
    assert!(content.contains("/Name /Comment"));
}

#[test]
fn test_pdf_with_text_note_icons() {
    use crate::annotation_types::TextAnnotationIcon;

    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        // Add notes with different icons
        page.text_note_with_icon(
            Rect::new(72.0, 720.0, 24.0, 24.0),
            "Help note",
            TextAnnotationIcon::Help,
        );
        page.text_note_with_icon(
            Rect::new(100.0, 720.0, 24.0, 24.0),
            "Key note",
            TextAnnotationIcon::Key,
        );
        page.text_note_with_icon(
            Rect::new(128.0, 720.0, 24.0, 24.0),
            "Insert note",
            TextAnnotationIcon::Insert,
        );
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Name /Help"));
    assert!(content.contains("/Name /Key"));
    assert!(content.contains("/Name /Insert"));

    // Should have 3 text annotations
    let annot_count = content.matches("/Subtype /Text").count();
    assert_eq!(annot_count, 3, "Expected 3 text annotations with different icons");
}

#[test]
fn test_pdf_with_all_annotation_types() {
    use crate::annotation_types::TextAnnotationIcon;

    let mut writer = PdfWriter::new();

    // Page 1 with link to page 2
    {
        let mut page = writer.add_letter_page();
        page.add_text("Comprehensive annotation test", 72.0, 750.0, "Helvetica", 14.0);

        // Link annotation
        page.link(Rect::new(72.0, 720.0, 100.0, 12.0), "https://example.com");

        // Text markup annotations
        page.highlight_rect(Rect::new(72.0, 700.0, 100.0, 12.0));
        page.underline_rect(Rect::new(72.0, 680.0, 100.0, 12.0));
        page.strikeout_rect(Rect::new(72.0, 660.0, 100.0, 12.0));
        page.squiggly_rect(Rect::new(72.0, 640.0, 100.0, 12.0));

        // Text annotations (sticky notes)
        page.sticky_note(Rect::new(200.0, 720.0, 24.0, 24.0), "A sticky note");
        page.comment(Rect::new(200.0, 680.0, 24.0, 24.0), "A comment");
        page.text_note_with_icon(
            Rect::new(200.0, 640.0, 24.0, 24.0),
            "Help text",
            TextAnnotationIcon::Help,
        );

        // Internal link
        page.internal_link(Rect::new(72.0, 600.0, 100.0, 12.0), 1);

        page.finish();
    }

    // Page 2 (target)
    {
        let mut page = writer.add_letter_page();
        page.add_text("Page 2", 72.0, 720.0, "Helvetica", 12.0);
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Verify all annotation types are present
    assert!(content.contains("/Subtype /Link"));
    assert!(content.contains("/Subtype /Highlight"));
    assert!(content.contains("/Subtype /Underline"));
    assert!(content.contains("/Subtype /StrikeOut"));
    assert!(content.contains("/Subtype /Squiggly"));
    assert!(content.contains("/Subtype /Text"));

    // Should have 9 annotations on page 1:
    // 2 links + 4 text markup + 3 sticky notes = 9
    let annot_count = content.matches("/Type /Annot").count();
    assert_eq!(annot_count, 9, "Expected 9 annotations total");
}

#[test]
fn test_pdf_with_textbox() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.add_text("Document with text box", 72.0, 750.0, "Helvetica", 14.0);
        page.textbox(Rect::new(72.0, 650.0, 200.0, 80.0), "This is a text box annotation");
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Type /Annot"));
    assert!(content.contains("/Subtype /FreeText"));
    assert!(content.contains("/DA")); // Default Appearance
    assert!(content.contains("/Annots"));
}

#[test]
fn test_pdf_with_styled_textbox() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.textbox_styled(
            Rect::new(72.0, 600.0, 250.0, 60.0),
            "Styled text content",
            "Courier",
            14.0,
        );
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /FreeText"));
    assert!(content.contains("/Cour")); // Courier font
    assert!(content.contains("14")); // Font size
}

#[test]
fn test_pdf_with_centered_textbox() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.textbox_centered(Rect::new(100.0, 500.0, 200.0, 40.0), "Centered text");
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /FreeText"));
    assert!(content.contains("/Q 1")); // Center alignment
}

#[test]
fn test_pdf_with_callout() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        // Callout with leader line from (50, 550) to (72, 600)
        page.callout(
            Rect::new(72.0, 600.0, 150.0, 50.0),
            "Callout annotation",
            vec![50.0, 550.0, 72.0, 600.0],
        );
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /FreeText"));
    assert!(content.contains("/IT /FreeTextCallout")); // Intent
    assert!(content.contains("/CL")); // Callout line
}

#[test]
fn test_pdf_with_typewriter() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.typewriter(Rect::new(72.0, 500.0, 300.0, 20.0), "Typewriter text");
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /FreeText"));
    assert!(content.contains("/IT /FreeTextTypeWriter")); // Intent
}

#[test]
fn test_pdf_with_multiple_freetext_types() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.textbox(Rect::new(72.0, 700.0, 150.0, 40.0), "Basic text box");
        page.textbox_centered(Rect::new(72.0, 640.0, 150.0, 40.0), "Centered box");
        page.typewriter(Rect::new(72.0, 580.0, 200.0, 20.0), "Typewriter");
        page.callout(
            Rect::new(300.0, 700.0, 150.0, 40.0),
            "Callout",
            vec![250.0, 680.0, 300.0, 720.0],
        );
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Should have 4 FreeText annotations
    let freetext_count = content.matches("/Subtype /FreeText").count();
    assert_eq!(freetext_count, 4, "Expected 4 FreeText annotations");
}

#[test]
fn test_pdf_with_line_annotation() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.line((100.0, 100.0), (300.0, 100.0));
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Line"));
    assert!(content.contains("/L ")); // Line coordinates
}

#[test]
fn test_pdf_with_arrow_annotation() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.arrow((100.0, 200.0), (300.0, 200.0));
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Line"));
    assert!(content.contains("/LE")); // Line endings
    assert!(content.contains("/OpenArrow"));
}

#[test]
fn test_pdf_with_rectangle_annotation() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.rectangle(Rect::new(100.0, 400.0, 150.0, 100.0));
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Square"));
}

#[test]
fn test_pdf_with_circle_annotation() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.circle(Rect::new(300.0, 400.0, 100.0, 100.0));
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Circle"));
}

#[test]
fn test_pdf_with_filled_shapes() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.rectangle_filled(
            Rect::new(100.0, 300.0, 100.0, 80.0),
            (0.0, 0.0, 1.0), // Blue stroke
            (0.8, 0.8, 1.0), // Light blue fill
        );
        page.circle_filled(
            Rect::new(250.0, 300.0, 80.0, 80.0),
            (1.0, 0.0, 0.0), // Red stroke
            (1.0, 0.8, 0.8), // Light red fill
        );
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Square"));
    assert!(content.contains("/Subtype /Circle"));
    assert!(content.contains("/IC")); // Interior color
}

#[test]
fn test_pdf_with_polygon() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        // Triangle
        page.polygon(vec![(100.0, 100.0), (150.0, 200.0), (50.0, 200.0)]);
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Polygon"));
    assert!(content.contains("/Vertices"));
}

#[test]
fn test_pdf_with_polyline() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.polyline(vec![
            (100.0, 500.0),
            (200.0, 550.0),
            (300.0, 500.0),
            (400.0, 550.0),
        ]);
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /PolyLine"));
    assert!(content.contains("/Vertices"));
}

#[test]
fn test_pdf_with_all_shape_types() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        // Line
        page.line((72.0, 750.0), (200.0, 750.0));
        // Arrow
        page.arrow((72.0, 700.0), (200.0, 700.0));
        // Rectangle
        page.rectangle(Rect::new(72.0, 600.0, 100.0, 50.0));
        // Circle
        page.circle(Rect::new(200.0, 600.0, 50.0, 50.0));
        // Polygon
        page.polygon(vec![(300.0, 600.0), (350.0, 650.0), (250.0, 650.0)]);
        // Polyline
        page.polyline(vec![(72.0, 500.0), (150.0, 550.0), (250.0, 500.0)]);
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Verify all shape types
    assert!(content.contains("/Subtype /Line"));
    assert!(content.contains("/Subtype /Square"));
    assert!(content.contains("/Subtype /Circle"));
    assert!(content.contains("/Subtype /Polygon"));
    assert!(content.contains("/Subtype /PolyLine"));

    // Should have 6 shape annotations
    let annot_count = content.matches("/Type /Annot").count();
    assert_eq!(annot_count, 6, "Expected 6 shape annotations");
}

#[test]
fn test_pdf_with_ink_annotation() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.ink(vec![(100.0, 100.0), (150.0, 120.0), (200.0, 100.0)]);
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Type /Annot"));
    assert!(content.contains("/Subtype /Ink"));
    assert!(content.contains("/InkList"));
}

#[test]
fn test_pdf_with_freehand_multiple_strokes() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.freehand(vec![
            vec![(100.0, 100.0), (150.0, 120.0), (200.0, 100.0)],
            vec![(100.0, 200.0), (200.0, 200.0)],
            vec![(150.0, 150.0), (150.0, 250.0)],
        ]);
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Ink"));
    assert!(content.contains("/InkList"));
    // Should have 1 ink annotation
    let ink_count = content.matches("/Subtype /Ink").count();
    assert_eq!(ink_count, 1, "Expected 1 Ink annotation");
}

#[test]
fn test_pdf_with_styled_ink() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.ink_styled(
            vec![(100.0, 300.0), (200.0, 350.0), (300.0, 300.0)],
            (1.0, 0.0, 0.0), // Red
            3.0,             // 3pt line width
        );
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Ink"));
    assert!(content.contains("/C")); // Color
    assert!(content.contains("/BS")); // Border style
}

#[test]
fn test_pdf_with_multiple_ink_annotations() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        // Add multiple separate ink annotations
        page.ink(vec![(100.0, 100.0), (150.0, 120.0)]);
        page.ink(vec![(200.0, 100.0), (250.0, 120.0)]);
        page.ink_styled(
            vec![(300.0, 100.0), (350.0, 120.0)],
            (0.0, 0.0, 1.0), // Blue
            2.0,
        );
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Should have 3 ink annotations
    let ink_count = content.matches("/Subtype /Ink").count();
    assert_eq!(ink_count, 3, "Expected 3 Ink annotations");
}

#[test]
fn test_pdf_with_ink_and_other_annotations() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        // Mix ink with other annotations
        page.ink(vec![(100.0, 100.0), (200.0, 150.0)]);
        page.highlight_rect(Rect::new(72.0, 700.0, 100.0, 12.0));
        page.sticky_note(Rect::new(300.0, 700.0, 24.0, 24.0), "Note");
        page.line((72.0, 600.0), (200.0, 600.0));
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Ink"));
    assert!(content.contains("/Subtype /Highlight"));
    assert!(content.contains("/Subtype /Text"));
    assert!(content.contains("/Subtype /Line"));

    // Should have 4 annotations
    let annot_count = content.matches("/Type /Annot").count();
    assert_eq!(annot_count, 4, "Expected 4 mixed annotations");
}

#[test]
fn test_pdf_with_approved_stamp() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.stamp_approved(Rect::new(400.0, 700.0, 150.0, 50.0));
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Type /Annot"));
    assert!(content.contains("/Subtype /Stamp"));
    assert!(content.contains("/Name /Approved"));
}

#[test]
fn test_pdf_with_draft_stamp() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.stamp_draft(Rect::new(400.0, 650.0, 120.0, 40.0));
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Stamp"));
    assert!(content.contains("/Name /Draft"));
}

#[test]
fn test_pdf_with_confidential_stamp() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.stamp_confidential(Rect::new(400.0, 600.0, 150.0, 50.0));
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Stamp"));
    assert!(content.contains("/Name /Confidential"));
}

#[test]
fn test_pdf_with_custom_stamp() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.stamp_custom(Rect::new(400.0, 550.0, 150.0, 50.0), "ReviewPending");
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Stamp"));
    assert!(content.contains("/Name /ReviewPending"));
}

#[test]
fn test_pdf_with_multiple_stamps() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.stamp_approved(Rect::new(400.0, 700.0, 100.0, 40.0));
        page.stamp_draft(Rect::new(400.0, 650.0, 100.0, 40.0));
        page.stamp_final(Rect::new(400.0, 600.0, 100.0, 40.0));
        page.stamp_for_comment(Rect::new(400.0, 550.0, 100.0, 40.0));
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Should have 4 stamp annotations
    let stamp_count = content.matches("/Subtype /Stamp").count();
    assert_eq!(stamp_count, 4, "Expected 4 Stamp annotations");

    assert!(content.contains("/Name /Approved"));
    assert!(content.contains("/Name /Draft"));
    assert!(content.contains("/Name /Final"));
    assert!(content.contains("/Name /ForComment"));
}

#[test]
fn test_pdf_with_stamp_and_other_annotations() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.stamp_approved(Rect::new(400.0, 700.0, 150.0, 50.0));
        page.highlight_rect(Rect::new(72.0, 700.0, 100.0, 12.0));
        page.sticky_note(Rect::new(200.0, 700.0, 24.0, 24.0), "Note");
        page.line((72.0, 600.0), (200.0, 600.0));
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Stamp"));
    assert!(content.contains("/Subtype /Highlight"));
    assert!(content.contains("/Subtype /Text"));
    assert!(content.contains("/Subtype /Line"));

    // Should have 4 annotations
    let annot_count = content.matches("/Type /Annot").count();
    assert_eq!(annot_count, 4, "Expected 4 mixed annotations");
}

// ============ Special Annotations Tests ============

#[test]
fn test_pdf_with_popup_annotation() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.popup(Rect::new(200.0, 600.0, 200.0, 100.0), true);
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Type /Annot"));
    assert!(content.contains("/Subtype /Popup"));
    assert!(content.contains("/Rect"));
    assert!(content.contains("/Open true"));
}

#[test]
fn test_pdf_with_caret_annotation() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.caret(Rect::new(100.0, 700.0, 20.0, 20.0));
        page.caret_paragraph(Rect::new(100.0, 650.0, 20.0, 20.0));
        page.caret_with_comment(Rect::new(100.0, 600.0, 20.0, 20.0), "Insert new paragraph here");
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    let caret_count = content.matches("/Subtype /Caret").count();
    assert_eq!(caret_count, 3, "Expected 3 Caret annotations");

    assert!(content.contains("/Sy /None"));
    assert!(content.contains("/Sy /P"));
    assert!(content.contains("Insert new paragraph here"));
}

#[test]
fn test_pdf_with_file_attachment_annotation() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.file_attachment(Rect::new(50.0, 700.0, 24.0, 24.0), "document.pdf");
        page.file_attachment_paperclip(Rect::new(50.0, 650.0, 24.0, 24.0), "notes.txt");
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    let attach_count = content.matches("/Subtype /FileAttachment").count();
    assert_eq!(attach_count, 2, "Expected 2 FileAttachment annotations");

    assert!(content.contains("/Name /PushPin"));
    assert!(content.contains("/Name /Paperclip"));
    assert!(content.contains("document.pdf"));
    assert!(content.contains("notes.txt"));
}

#[test]
fn test_pdf_with_redact_annotation() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.redact(Rect::new(100.0, 700.0, 200.0, 20.0));
        page.redact_with_text(Rect::new(100.0, 650.0, 200.0, 20.0), "REDACTED");
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    let redact_count = content.matches("/Subtype /Redact").count();
    assert_eq!(redact_count, 2, "Expected 2 Redact annotations");

    assert!(content.contains("REDACTED"));
}

#[test]
fn test_pdf_with_mixed_special_annotations() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        page.popup(Rect::new(200.0, 700.0, 150.0, 80.0), false);
        page.caret(Rect::new(100.0, 650.0, 20.0, 20.0));
        page.file_attachment(Rect::new(50.0, 600.0, 24.0, 24.0), "report.pdf");
        page.redact(Rect::new(100.0, 550.0, 200.0, 20.0));
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("/Subtype /Popup"));
    assert!(content.contains("/Subtype /Caret"));
    assert!(content.contains("/Subtype /FileAttachment"));
    assert!(content.contains("/Subtype /Redact"));

    let annot_count = content.matches("/Type /Annot").count();
    assert_eq!(annot_count, 4, "Expected 4 special annotations");
}

#[test]
fn test_pdf_with_complete_annotation_coverage() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_letter_page();
        // Link
        page.link(Rect::new(72.0, 750.0, 100.0, 20.0), "https://example.com");
        // Text markup
        page.highlight_rect(Rect::new(72.0, 720.0, 100.0, 12.0));
        page.underline_rect(Rect::new(72.0, 700.0, 100.0, 12.0));
        // Sticky note
        page.sticky_note(Rect::new(200.0, 720.0, 24.0, 24.0), "Note");
        // FreeText
        page.textbox(Rect::new(72.0, 660.0, 150.0, 30.0), "Comment here");
        // Shapes
        page.line((72.0, 620.0), (200.0, 620.0));
        page.rectangle(Rect::new(72.0, 570.0, 50.0, 50.0));
        page.circle(Rect::new(140.0, 570.0, 50.0, 50.0));
        // Ink
        page.ink(vec![(72.0, 520.0), (100.0, 540.0), (130.0, 520.0)]);
        // Stamp
        page.stamp_approved(Rect::new(400.0, 700.0, 100.0, 40.0));
        // Special
        page.popup(Rect::new(400.0, 600.0, 150.0, 80.0), false);
        page.caret(Rect::new(400.0, 550.0, 20.0, 20.0));
        page.file_attachment(Rect::new(400.0, 500.0, 24.0, 24.0), "data.xlsx");
        page.redact(Rect::new(400.0, 450.0, 150.0, 20.0));
        page.finish();
    }

    let bytes = writer.finish().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    // Verify all annotation types are present
    assert!(content.contains("/Subtype /Link"));
    assert!(content.contains("/Subtype /Highlight"));
    assert!(content.contains("/Subtype /Underline"));
    assert!(content.contains("/Subtype /Text"));
    assert!(content.contains("/Subtype /FreeText"));
    assert!(content.contains("/Subtype /Line"));
    assert!(content.contains("/Subtype /Square"));
    assert!(content.contains("/Subtype /Circle"));
    assert!(content.contains("/Subtype /Ink"));
    assert!(content.contains("/Subtype /Stamp"));
    assert!(content.contains("/Subtype /Popup"));
    assert!(content.contains("/Subtype /Caret"));
    assert!(content.contains("/Subtype /FileAttachment"));
    assert!(content.contains("/Subtype /Redact"));

    let annot_count = content.matches("/Type /Annot").count();
    assert_eq!(annot_count, 14, "Expected 14 different annotation types");
}

// ── image rendering regression tests ───────────────────────

fn make_png_bytes(width: u32, height: u32, pixels_rgb: &[u8]) -> Vec<u8> {
    use image::RgbImage;
    let img =
        RgbImage::from_raw(width, height, pixels_rgb.to_vec()).expect("pixel buffer size mismatch");
    let mut buf = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
        .expect("encode PNG");
    buf
}

fn make_jpeg_bytes(width: u32, height: u32, pixels_rgb: &[u8]) -> Vec<u8> {
    use image::RgbImage;
    let img =
        RgbImage::from_raw(width, height, pixels_rgb.to_vec()).expect("pixel buffer size mismatch");
    let mut buf = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Jpeg)
        .expect("encode JPEG");
    buf
}

/// `ImageContent::new()` with raw PNG file bytes must produce an XObject
/// whose Width/Height come from the PNG header, not from the caller-
/// supplied width/height parameters (bug 2).
#[test]
fn test_image_content_raw_png_bytes_decoded_correctly() {
    use crate::elements::{ImageContent, ImageFormat};
    use crate::geometry::Rect;

    let png = make_png_bytes(4, 3, &[128u8; 4 * 3 * 3]); // 4×3 solid grey
    let content = ImageContent::new(
        Rect::new(0.0, 0.0, 100.0, 100.0),
        ImageFormat::Png,
        png,
        99, // wrong width — should be overridden by PNG header
        99, // wrong height — should be overridden by PNG header
    );

    let (image_data, _soft_mask) = image_content_to_xobject_stream(&content);
    assert_eq!(image_data.width, 4, "width must come from PNG header (4), not user arg (99)");
    assert_eq!(image_data.height, 3, "height must come from PNG header (3), not user arg (99)");

    // XObject dict must have FlateDecode + Predictor=15 (not raw PNG bytes).
    use crate::object::Object;
    let dict = image_data.build_xobject_dict();
    assert_eq!(dict["Filter"], Object::Name("FlateDecode".to_string()));
    let parms = match dict.get("DecodeParms") {
        Some(Object::Dictionary(d)) => d,
        _ => panic!("DecodeParms missing"),
    };
    assert_eq!(parms["Predictor"], Object::Integer(15));
}

/// `ImageContent::new()` with raw JPEG file bytes must produce an XObject
/// whose Width/Height come from the JPEG header, not from the caller-
/// supplied width/height (bug 3 — "zoomed in" JPEG).
#[test]
fn test_image_content_raw_jpeg_bytes_uses_real_dimensions() {
    use crate::elements::{ImageContent, ImageFormat};
    use crate::geometry::Rect;

    // Encode a 6×5 JPEG.
    let jpeg = make_jpeg_bytes(6, 5, &[200u8; 6 * 5 * 3]);
    let content = ImageContent::new(
        Rect::new(0.0, 0.0, 200.0, 380.0),
        ImageFormat::Jpeg,
        jpeg,
        200, // wrong — should be 6
        380, // wrong — should be 5
    );

    let (image_data, _soft_mask) = image_content_to_xobject_stream(&content);
    assert_eq!(image_data.width, 6, "width must come from JPEG header (6), not user arg (200)");
    assert_eq!(
        image_data.height, 5,
        "height must come from JPEG header (5), not user arg (380)"
    );

    // XObject dict must use DCTDecode.
    use crate::object::Object;
    let dict = image_data.build_xobject_dict();
    assert_eq!(dict["Filter"], Object::Name("DCTDecode".to_string()));
}

/// End-to-end: `image_from_bytes()` with a real PNG must produce a PDF
/// that contains a properly-formed FlateDecode+Predictor=15 image stream
/// (bug 1 — colour loss).
#[test]
fn test_image_from_bytes_png_produces_valid_flate_stream() {
    use crate::geometry::Rect;
    use crate::writer::document_builder::DocumentBuilder;

    let png = make_png_bytes(2, 2, &[255u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0]);

    let mut builder = DocumentBuilder::new();
    let _ = builder
        .letter_page()
        .image_from_bytes(&png, Rect::new(0.0, 0.0, 100.0, 100.0))
        .expect("image_from_bytes failed")
        .done();

    let pdf_bytes = builder.build().expect("build failed");

    // The PDF must contain FlateDecode and Predictor 15 (for PNG images).
    let pdf_text = String::from_utf8_lossy(&pdf_bytes);
    assert!(pdf_text.contains("/FlateDecode"), "must use FlateDecode");
    assert!(pdf_text.contains("/Predictor 15"), "must declare Predictor 15");
    // Must NOT use DCTDecode for a PNG source.
    assert!(!pdf_text.contains("/DCTDecode"), "must not use DCTDecode for PNG");
}

/// A PNG and a JPEG placed on a page through either builder path —
/// `image_from_bytes()` and an `ImageContent` element — come out as four
/// images at their source size, each where its rectangle says. The
/// element path once drew the PNG blank and stretched the JPEG; the
/// images are generated here, so the test runs everywhere.
#[test]
fn test_png_and_jpeg_place_alike_through_either_builder_path() {
    use crate::elements::{ContentElement, ImageContent, ImageFormat};
    use crate::geometry::Rect;
    use crate::writer::document_builder::DocumentBuilder;

    let (w, h) = (40u32, 30u32);
    let picture =
        image::RgbImage::from_fn(w, h, |x, y| image::Rgb([(x * 6) as u8, (y * 8) as u8, 120]));
    let encode = |format: image::ImageFormat| -> Vec<u8> {
        let mut out = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(picture.clone())
            .write_to(&mut out, format)
            .expect("encode test image");
        out.into_inner()
    };
    let (png, jpg) = (encode(image::ImageFormat::Png), encode(image::ImageFormat::Jpeg));
    let rects = [
        Rect::new(50.0, 450.0, 280.0, 380.0),
        Rect::new(380.0, 450.0, 200.0, 380.0),
        Rect::new(50.0, 50.0, 280.0, 380.0),
        Rect::new(380.0, 50.0, 200.0, 380.0),
    ];

    let mut document_builder = DocumentBuilder::new();
    let page_builder = document_builder
        .a4_page()
        .image_from_bytes(&png, rects[0])
        .unwrap()
        .image_from_bytes(&jpg, rects[1])
        .unwrap()
        .element(ContentElement::Image(ImageContent::new(
            rects[2],
            ImageFormat::Png,
            png.clone(),
            w,
            h,
        )))
        .element(ContentElement::Image(ImageContent::new(
            rects[3],
            ImageFormat::Jpeg,
            jpg.clone(),
            w,
            h,
        )));
    let _ = page_builder.done();
    let pdf = document_builder.build().unwrap();

    let doc = crate::document::PdfDocument::from_bytes(pdf).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(images.len(), 4, "four images placed");
    for rect in &rects {
        let image = images
            .iter()
            .find(|i| {
                i.bbox().is_some_and(|b| {
                    (b.x - rect.x).abs() < 1.0
                        && (b.y - rect.y).abs() < 1.0
                        && (b.width - rect.width).abs() < 1.0
                        && (b.height - rect.height).abs() < 1.0
                })
            })
            .unwrap_or_else(|| {
                panic!(
                    "no image at {rect:?}: {:?}",
                    images.iter().map(|i| i.bbox()).collect::<Vec<_>>()
                )
            });
        assert_eq!((image.width(), image.height()), (w, h), "source size at {rect:?}");
    }
}

/// The distinct image XObjects the first page of `pdf` names, each with
/// the soft mask it points at.
fn first_page_images(pdf: Vec<u8>) -> Vec<(ObjectRef, Option<ObjectRef>)> {
    let doc = crate::document::PdfDocument::from_bytes(pdf).expect("parse");
    let page = doc.get_page(0).expect("page 0");
    let resources = doc
        .resolve_object(
            page.as_dict()
                .expect("page dict")
                .get("Resources")
                .expect("Resources"),
        )
        .expect("resolve Resources");
    let xobjects = doc
        .resolve_object(
            resources
                .as_dict()
                .expect("Resources dict")
                .get("XObject")
                .expect("XObject"),
        )
        .expect("resolve XObject");
    let ids: std::collections::BTreeSet<(u32, u16)> = xobjects
        .as_dict()
        .expect("XObject dict")
        .values()
        .filter_map(|o| o.as_reference())
        .map(|r| (r.id, r.gen))
        .collect();
    ids.into_iter()
        .map(|(id, gen)| {
            let r = ObjectRef::new(id, gen);
            let image = doc.load_object(r).expect("image XObject");
            let mask = image
                .as_dict()
                .and_then(|d| d.get("SMask"))
                .and_then(|o| o.as_reference());
            (r, mask)
        })
        .collect()
}

/// An 8 x 8 black RGBA PNG whose only content is its alpha channel.
fn black_png_with_alpha(alpha: impl Fn(u32, u32) -> u8) -> Vec<u8> {
    let img = image::RgbaImage::from_fn(8, 8, |x, y| image::Rgba([0, 0, 0, alpha(x, y)]));
    let mut buf = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
        .expect("encode PNG");
    buf
}

/// Two black icons whose shape lives only in the alpha channel have the
/// same colour bytes; each must keep its own XObject and its own soft
/// mask, or the second draws with the first one's shape.
#[test]
fn test_images_with_same_colour_and_different_alpha_keep_separate_masks() {
    use crate::geometry::Rect;
    use crate::writer::document_builder::DocumentBuilder;

    let left_half = black_png_with_alpha(|x, _| if x < 4 { 255 } else { 0 });
    let top_half = black_png_with_alpha(|_, y| if y < 4 { 255 } else { 0 });

    let mut builder = DocumentBuilder::new();
    let _ = builder
        .a4_page()
        .image_from_bytes(&left_half, Rect::new(50.0, 450.0, 100.0, 100.0))
        .expect("first icon")
        .image_from_bytes(&top_half, Rect::new(300.0, 450.0, 100.0, 100.0))
        .expect("second icon")
        .done();
    let images = first_page_images(builder.build().expect("build"));

    assert_eq!(images.len(), 2, "two different icons, two image XObjects: {images:?}");
    let masks: Vec<ObjectRef> = images
        .iter()
        .map(|(_, m)| m.expect("each icon has a soft mask"))
        .collect();
    assert_ne!(masks[0], masks[1], "each icon keeps its own soft mask");
}

/// The same pixel bytes read at another width and height are another
/// image; they must not share one XObject.
#[test]
fn test_images_with_same_bytes_and_different_size_are_not_shared() {
    use crate::geometry::Rect;
    use crate::writer::document_builder::DocumentBuilder;
    use crate::writer::image_handler::{ColorSpace, ImageData};

    let pixels = vec![0u8; 12];
    let square = ImageData::new(2, 2, ColorSpace::DeviceRGB, pixels.clone());
    let strip = ImageData::new(4, 1, ColorSpace::DeviceRGB, pixels);

    let mut builder = DocumentBuilder::new();
    let _ = builder
        .a4_page()
        .image_with(square, Rect::new(50.0, 450.0, 100.0, 100.0))
        .image_with(strip, Rect::new(300.0, 450.0, 100.0, 25.0))
        .done();
    let images = first_page_images(builder.build().expect("build"));

    assert_eq!(images.len(), 2, "a 2 x 2 and a 4 x 1 image are two XObjects: {images:?}");
}

/// The same image placed twice is still written once.
#[test]
fn test_identical_images_with_alpha_still_share_one_xobject() {
    use crate::geometry::Rect;
    use crate::writer::document_builder::DocumentBuilder;

    let icon = black_png_with_alpha(|x, y| if x == y { 255 } else { 0 });
    let mut builder = DocumentBuilder::new();
    let _ = builder
        .a4_page()
        .image_from_bytes(&icon, Rect::new(50.0, 450.0, 100.0, 100.0))
        .expect("first placement")
        .image_from_bytes(&icon, Rect::new(300.0, 450.0, 100.0, 100.0))
        .expect("second placement")
        .done();
    let images = first_page_images(builder.build().expect("build"));

    assert_eq!(images.len(), 1, "one image placed twice is one XObject: {images:?}");
    assert!(images[0].1.is_some(), "the shared image keeps its soft mask");
}

/// The dedup key separates a missing soft mask from an empty one and
/// reads the dictionary in key order, not insertion order.
#[test]
fn test_image_dedup_key_separates_mask_presence_and_ignores_key_order() {
    let mut a: HashMap<String, Object> = HashMap::new();
    a.insert("Width".to_string(), Object::Integer(2));
    a.insert("Height".to_string(), Object::Integer(3));
    let mut b: HashMap<String, Object> = HashMap::new();
    b.insert("Height".to_string(), Object::Integer(3));
    b.insert("Width".to_string(), Object::Integer(2));
    let empty: HashMap<String, Object> = HashMap::new();

    assert_eq!(image_dedup_key(&a, b"px", None), image_dedup_key(&b, b"px", None));
    assert_ne!(
        image_dedup_key(&a, b"px", None),
        image_dedup_key(&a, b"px", Some((&empty, b"")))
    );
    // Length prefixes keep the data/mask boundary from sliding.
    assert_ne!(
        image_dedup_key(&a, b"pxm", Some((&empty, b""))),
        image_dedup_key(&a, b"px", Some((&empty, b"m")))
    );
}

/// Visual verification PDF for an earlier report.
///
/// Run with:
///   cargo test -p pdf_oxide --lib -- write_issue_425_visual_verification --nocapture --ignored
///
/// Opens `output/issue_425_images.pdf` — check all 4 images display correctly.
#[test]
#[ignore]
fn write_issue_425_visual_verification() {
    use crate::elements::{ImageContent, ImageFormat as EImageFormat};
    use crate::geometry::Rect;
    use crate::writer::document_builder::DocumentBuilder;

    std::fs::create_dir_all("output").unwrap();

    // Build vivid test images so it's immediately obvious if colours are wrong.
    // 100×100 solid red PNG
    let red_png = make_png_bytes(100, 100, &[255u8, 0, 0].repeat(100 * 100));
    // 100×100 solid blue PNG
    let blue_png = make_png_bytes(100, 100, &[0u8, 0, 255].repeat(100 * 100));
    // 100×100 solid green JPEG
    let green_jpg = make_jpeg_bytes(100, 100, &[0u8, 180, 0].repeat(100 * 100));
    // 100×100 purple JPEG (for ImageContent path)
    let purple_jpg = make_jpeg_bytes(100, 100, &[160u8, 0, 160].repeat(100 * 100));

    let mut builder = DocumentBuilder::new();
    let page = builder.letter_page();

    // Row 1 labels & images via image_from_bytes() ----------------------
    //   Col 1: red PNG  (bug 1 — colour loss before fix)
    //   Col 2: green JPEG
    let page = page
        .font("Helvetica", 10.0)
        .at(50.0, 700.0)
        .text("image_from_bytes() — PNG (should be solid RED):")
        .at(50.0, 580.0)
        .text("image_from_bytes() — JPEG (should be solid GREEN):")
        .image_from_bytes(&red_png, Rect::new(50.0, 450.0, 200.0, 200.0))
        .unwrap()
        .image_from_bytes(&green_jpg, Rect::new(300.0, 450.0, 200.0, 200.0))
        .unwrap();

    // Row 2 labels & images via ImageContent::new() ----------------------
    //   Col 1: blue PNG  (bug 2 — blank before fix)
    //   Col 2: purple JPEG (bug 3 — wrong dimensions / zoom before fix)
    let page = page
        .at(50.0, 420.0)
        .text("ImageContent::new() — PNG (should be solid BLUE):")
        .at(50.0, 300.0)
        .text("ImageContent::new() — JPEG (should be solid PURPLE):");

    let blue_content = ImageContent::new(
        Rect::new(50.0, 170.0, 200.0, 200.0),
        EImageFormat::Png,
        blue_png,
        100,
        100,
    );
    let purple_content = ImageContent::new(
        Rect::new(300.0, 170.0, 200.0, 200.0),
        EImageFormat::Jpeg,
        purple_jpg,
        999, // deliberately wrong pixel dims — fix must use real JPEG dims
        999,
    );

    use crate::elements::ContentElement;
    let _ = page
        .element(ContentElement::Image(blue_content))
        .element(ContentElement::Image(purple_content))
        .done();

    let pdf_bytes = builder.build().unwrap();
    let path = "output/issue_425_images.pdf";
    std::fs::write(path, &pdf_bytes).unwrap();
    println!("\n✓ Written: {}", std::fs::canonicalize(path).unwrap().display());
    println!("  Open in any PDF viewer and check:");
    println!("  Top-left  → solid RED   (image_from_bytes PNG)");
    println!("  Top-right → solid GREEN (image_from_bytes JPEG)");
    println!("  Bot-left  → solid BLUE  (ImageContent::new PNG)");
    println!("  Bot-right → solid PURPLE (ImageContent::new JPEG)");
}

#[test]
fn test_a_control_character_in_a_title_leaves_the_pdf_ua_packet_well_formed() {
    let packet = String::from_utf8(build_pdfua_xmp("A\u{1}<B>", "C\u{2}", "en")).unwrap();
    // The same packet as for the text with U+FFFD in their place.
    let replaced = build_pdfua_xmp("A\u{FFFD}<B>", "C\u{FFFD}", "en");
    assert_eq!(packet, String::from_utf8(replaced).unwrap());
    let title = "   <dc:title><rdf:Alt><rdf:li xml:lang=\"en\">\
                 A\u{FFFD}&lt;B&gt;</rdf:li></rdf:Alt></dc:title>";
    assert_eq!(packet.lines().filter(|line| *line == title).count(), 1, "{packet}");
}
