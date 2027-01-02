use crate::document::PdfDocument;

/// A page that shows `content` in a font whose glyphs are all half an em wide.
fn page(content: &str) -> PdfDocument {
    let widths = "500 ".repeat(95);
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] /Contents 4 0 R \
         /Resources << /Font << /F 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Made /Encoding /WinAnsiEncoding \
             /FirstChar 32 /LastChar 126 /Widths [{widths}] >>"
        ),
    ];
    let mut file = b"%PDF-1.7\n".to_vec();
    for (i, body) in objects.iter().enumerate() {
        file.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    file.extend(b"trailer\n<< /Root 1 0 R >>\n%%EOF\n");
    PdfDocument::from_bytes(file).expect("opened")
}

/// Each run's text with where its box begins and ends, in whole points.
fn runs(content: &str) -> Vec<(String, i32, i32)> {
    let spans = page(content).extract_spans(0).expect("spans");
    spans
        .into_iter()
        .map(|span| {
            let (from, to) = (span.bbox.x, span.bbox.x + span.bbox.width);
            (span.text, from.round() as i32, to.round() as i32)
        })
        .collect()
}

/// §9.4.3: a `TJ` number moves the pen, and the glyphs drawn before it stay where they
/// are: the box of the run has them all.
#[test]
fn test_a_run_reaches_over_the_glyphs_the_pen_went_back_over() {
    let run = |content: &str| {
        let content = format!("BT /F 20 Tf 100 200 Td {content} ET");
        let found = runs(&content);
        let text: String = found.iter().map(|(text, ..)| text.as_str()).collect();
        let from = found.iter().map(|run| run.1).min().expect("a run");
        let to = found.iter().map(|run| run.2).max().expect("a run");
        (text, from, to)
    };
    let whole = |from, to| ("abcdef*".to_string(), from, to);
    assert_eq!(run("[(abcdef) 0 (*)] TJ"), whole(100, 170));
    // To the start of the run, before it, and with nothing drawn there.
    assert_eq!(run("[(abcdef) 3000 (*)] TJ"), whole(100, 160));
    assert_eq!(run("[(abcdef) 4500 (*)] TJ"), ("*abcdef".to_string(), 70, 160));
    assert_eq!(run("[(abcdef*) 9000] TJ"), whole(100, 170));
    // Over a part of a glyph, as kerns go.
    assert_eq!(run("[(abcdef) 100 (*)] TJ"), whole(100, 168));
}

/// A blank leaves no mark: a run that ends with one, and takes the pen back over
/// it to where the next run begins, ends where its words do.
#[test]
fn test_a_run_ends_before_a_blank_the_pen_went_back_over() {
    let run = |text: &str, from, to| vec![(text.to_string(), from, to)];
    let first = |content: &str| {
        let content = format!("BT /F 20 Tf 100 200 Td {content} ET");
        let mut found = runs(&content);
        found.truncate(1);
        found
    };
    assert_eq!(first("[(Name ) 500] TJ"), run("Name ", 100, 140));
    assert_eq!(first("[(Name ) 620] TJ"), run("Name ", 100, 138));
    assert_eq!(first("[(Name  ) 1000] TJ"), run("Name  ", 100, 140));
    // Words after the blank count, and so does all before them.
    assert_eq!(first("[(Name of ) 2500] TJ"), run("Name of ", 100, 170));
}

/// Many producers close each run by taking the pen back over its last glyph. Such a run
/// ends where the pen does, as rows and columns are told apart by; one glyph alone, or
/// more than one gone over, are in the box.
#[test]
fn test_a_run_closed_by_a_step_back_over_its_last_glyph_ends_at_the_pen() {
    let run = |content: &str| runs(&format!("BT /F 20 Tf 100 200 Td {content} ET"));
    let found = |text: &str, from, to| vec![(text.to_string(), from, to)];
    assert_eq!(run("[(Name) 510] TJ"), found("Name", 100, 130));
    assert_eq!(run("[(Name) 1010] TJ"), found("Name", 100, 140));
    assert_eq!(run("[(N) 510] TJ"), found("N", 100, 110));
}

/// The box around what `content` shows in a vertical font of size 10 from (200, 700),
/// whose glyphs advance by an em (§9.7.4.3), as left, bottom, right and top.
fn vertical_box(content: &str) -> [i32; 4] {
    let content = format!("BT /F 10 Tf 200 700 Td {content} ET");
    let to_unicode = "1 begincodespacerange <0000> <FFFF> endcodespacerange \
                      1 beginbfrange <0001> <0020> <4E00> endbfrange";
    let stream = |data: &str| format!("<< /Length {} >>\nstream\n{data}\nendstream", data.len());
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 800] /Contents 4 0 R \
         /Resources << /Font << /F 5 0 R >> >> >>"
            .to_string(),
        stream(&content),
        "<< /Type /Font /Subtype /Type0 /BaseFont /Made /Encoding /Identity-V \
         /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Made /DW 1000 \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> >>"
            .to_string(),
        stream(to_unicode),
    ];
    let mut file = b"%PDF-1.7\n".to_vec();
    for (i, body) in objects.iter().enumerate() {
        file.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    file.extend(b"trailer\n<< /Root 1 0 R >>\n%%EOF\n");
    let doc = PdfDocument::from_bytes(file).expect("opened");
    let spans = doc.extract_spans(0).expect("spans");
    let mut around = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    for bbox in spans.iter().map(|span| span.bbox) {
        around[0] = around[0].min(bbox.x);
        around[1] = around[1].min(bbox.y);
        around[2] = around[2].max(bbox.x + bbox.width);
        around[3] = around[3].max(bbox.y + bbox.height);
    }
    around.map(|edge| edge.round() as i32)
}

/// The pen of vertical writing goes down the page, by negative advances: that is not
/// back, and the box hangs from the start of the run, or from the glyph above it.
#[test]
fn test_a_vertical_run_reaches_from_its_highest_glyph_to_its_lowest() {
    let five = "<00010002000300040005>";
    assert_eq!(vertical_box(&format!("{five} Tj")), [195, 650, 205, 700]);
    assert_eq!(vertical_box(&format!("1 Tc {five} Tj")), [195, 655, 205, 700]);
    // The pen ends above the start, with nothing drawn there and with a glyph.
    assert_eq!(vertical_box("[<00010002> -5000] TJ"), [195, 680, 205, 700]);
    assert_eq!(vertical_box("[<00010002> -5000 <0003>] TJ"), [195, 680, 205, 730]);
    // The pen ends within what was drawn.
    assert_eq!(vertical_box(&format!("[{five} -3000] TJ")), [195, 650, 205, 700]);
}

/// The content of the forms being read is bounded together: one too many is left out.
#[test]
fn test_a_form_within_too_much_content_is_left_out() {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] /Contents 4 0 R \
         /Resources << /Font << /F 5 0 R >> /XObject << /X 6 0 R >> >> >>",
        "<< /Length 5 >>\nstream\n/X Do\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>",
        "<< /Type /XObject /Subtype /Form /BBox [0 0 400 400] /Length 40 >>\nstream\n\
         BT /F 20 Tf 100 200 Td (within) Tj ET   \nendstream",
    ];
    let mut file = b"%PDF-1.7\n".to_vec();
    for (i, body) in objects.iter().enumerate() {
        file.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    file.extend(b"trailer\n<< /Root 1 0 R >>\n%%EOF\n");
    let document = PdfDocument::from_bytes(file).expect("opened");
    let resources =
        document.get_page(0).expect("page").as_dict().expect("dict")["Resources"].clone();
    let read = |held: usize| {
        crate::extractors::warnings::drain_global_warnings();
        let mut extractor = super::TextExtractor::new();
        extractor.set_document(&document);
        extractor.set_resources(resources.clone());
        document
            .load_fonts(&resources, &mut extractor)
            .expect("fonts");
        extractor.open_form_content = held;
        let spans = extractor.extract_text_spans(b"/X Do").expect("spans");
        let text: String = spans.into_iter().map(|span| span.text).collect();
        let warnings = crate::extractors::warnings::drain_global_warnings();
        let messages: Vec<_> = warnings.into_iter().map(|w| w.message).collect();
        (text, messages)
    };
    let most = crate::limits::MAX_OPEN_FORM_CONTENT;
    assert_eq!(read(most - 40), ("within".to_string(), vec![]));
    let refused = "form XObjects drawn within one another have more than 536870912 bytes of \
                   content; the innermost are left out";
    assert_eq!(read(most - 39), (String::new(), vec![refused.to_string()]));
}

/// The glyphs the pen went back over are told of beside the box, which may not have the last.
#[test]
fn test_glyphs_past_the_pen_are_told_of_beside_the_box() {
    let past = |content: &str| {
        let doc = page(&format!("BT /F 20 Tf {content} ET"));
        let spans = doc.extract_spans(0).expect("spans");
        let boxes = spans.iter().flat_map(|span| &span.past_pen);
        boxes
            .map(|glyph| {
                [glyph.x, glyph.y, glyph.width, glyph.height].map(|edge| edge.round() as i32)
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(past("100 200 Td [(Name) 510] TJ"), [[130, 200, 10, 20]]);
    assert_eq!(past("100 200 Td [(Name) 500] TJ"), [[130, 200, 10, 20]]);
    assert_eq!(past("100 200 Td [(Name ) 510] TJ"), [[140, 200, 10, 20]]);
    assert_eq!(past("100 200 Td [(Name ) 1010] TJ"), [[130, 200, 10, 20], [140, 200, 10, 20]]);
    assert_eq!(past("0 1 -1 0 100 200 Tm [(Name) 510] TJ"), [[100, 230, 10, 20]]);
    // Also those the box has: more than the last glyph gone over, and one with more text
    // after it.
    assert_eq!(past("100 200 Td [(Name) 1010] TJ"), [[120, 200, 10, 20], [130, 200, 10, 20]]);
    assert_eq!(past("100 200 Td [(Name) 510 (s)] TJ"), [[130, 200, 10, 20]]);
    // A number that takes the pen to the start ends the run before it. Kerns, and letters
    // set closer than they are wide, go back over no glyph.
    for shown in [
        "[(N) 500] TJ",
        "[(Name) 200] TJ",
        "-1 Tc (Name) Tj",
        "(Name) Tj",
    ] {
        assert_eq!(past(&format!("100 200 Td {shown}")), [[0; 4]; 0], "{shown}");
    }
}

/// A mark drawn twice in one place and then again a little beside, as some producers make text
/// bold, is read as the mark it is: the pen goes back over each, and the run has no width.
#[test]
fn test_a_mark_made_bold_by_drawing_it_twice_in_one_run_is_read_once() {
    let content = "BT /F 20 Tf 100 200 Td (rosa) Tj 40 0 Td -10.5 Tc (,,) Tj 0 0.3 Td (,,) Tj \
                   -0.3 -0.3 Td 0.3 Tc (, ) Tj 0 Tc 22 0 Td (Deputy) Tj ET";
    assert_eq!(page(content).extract_text(0).expect("text"), "rosa, Deputy");
}

/// Glyphs that lie one over the other are told of beside their box, which ends at the pen.
/// Glyphs side by side that the pen went back over are no such pile.
#[test]
fn test_glyphs_drawn_one_over_the_other_are_told_of_beside_the_box() {
    let of = |content: &str| {
        let doc = page(&format!("BT /F 20 Tf {content} ET"));
        let spans = doc.extract_spans(0).expect("spans");
        let whole = |r: &crate::geometry::Rect| [r.x, r.y, r.width, r.height].map(f32::round);
        let past = spans.iter().flat_map(|span| &span.past_pen);
        (whole(&spans[0].bbox), past.map(whole).collect::<Vec<_>>())
    };
    let at_start = [100.0, 200.0, 10.0, 20.0];
    assert_eq!(
        of("100 200 Td -10 Tc (ab) Tj"),
        ([100.0, 200.0, 0.0, 20.0], vec![at_start, at_start])
    );
    assert_eq!(
        of("0 1 -1 0 100 200 Tm -10 Tc (ab) Tj"),
        ([100.0, 200.0, 0.0, 20.0], vec![at_start, at_start])
    );
    // Each stands before the one drawn before it.
    assert_eq!(of("100 200 Td -20 Tc (ab) Tj").0, [90.0, 200.0, 20.0, 20.0]);
}
