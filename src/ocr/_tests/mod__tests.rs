use super::*;

#[test]
fn test_ocr_module_compiles() {
    let _ = OcrConfig::default();
}

/// No resolution is assumed: the options carry none until the caller
/// gives one.
#[test]
fn test_ocr_extract_options_default() {
    let options = OcrExtractOptions::default();
    assert_eq!(options.scale, 0.0);
    assert!(options.fallback_to_native);
}

#[test]
fn test_ocr_extract_options_with_dpi() {
    let options = OcrExtractOptions::with_dpi(200.0);
    assert!((options.scale - 200.0 / 72.0).abs() < 0.01);
}

#[test]
fn test_page_type_enum() {
    assert_eq!(PageType::NativeText, PageType::NativeText);
    assert_ne!(PageType::NativeText, PageType::ScannedPage);
    assert_ne!(PageType::ScannedPage, PageType::HybridPage);
}

fn span(text: &str, x: f32, y: f32, w: f32, h: f32) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        bbox: Rect::new(x, y, w, h),
        font_size: h * 0.75,
        ..Default::default()
    }
}

fn recognised_line(text: &str, left: f32, top: f32, right: f32, bottom: f32) -> OcrSpan {
    OcrSpan {
        text: text.to_string(),
        polygon: [[left, top], [right, top], [right, bottom], [left, bottom]],
        confidence: 0.9,
        char_confidences: vec![],
    }
}

/// An invisible text layer over the scan it was made from is not
/// said twice: native text over the box that reads the same.
#[test]
fn test_recognised_text_over_native_text_that_reads_the_same_is_a_duplicate() {
    let native = vec![span("Hello   World", 100.0, 500.0, 120.0, 12.0)];
    let found = vec![span("hello world", 102.0, 499.0, 118.0, 14.0)];
    assert!(spans_not_in_native(found, &native).is_empty());
}

/// "Figure 3" inside an image is content even when the body text says
/// "Figure 3": the words elsewhere do not make it a duplicate.
#[test]
fn test_the_same_words_elsewhere_on_the_page_do_not_drop_image_text() {
    let native = vec![span(
        "see Figure 3 for the details",
        72.0,
        700.0,
        250.0,
        12.0,
    )];
    let found = vec![span("Figure 3", 100.0, 300.0, 60.0, 14.0)];
    let kept = spans_not_in_native(found, &native);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].text, "Figure 3");
}

/// Native text over the box that reads something else leaves the
/// image text: a label on a chart is not the chart's own text.
#[test]
fn test_native_text_over_image_text_that_reads_differently_leaves_it() {
    let native = vec![span("Draft", 100.0, 300.0, 60.0, 14.0)];
    let found = vec![span("Revenue", 100.0, 300.0, 60.0, 14.0)];
    assert_eq!(spans_not_in_native(found, &native).len(), 1);
}

#[test]
fn test_degenerate_native_spans_do_not_stop_the_comparison() {
    let mut broken = span("Total", 100.0, 300.0, 60.0, 14.0);
    broken.bbox.y = f32::NAN;
    let native = vec![broken, span("elsewhere", 10.0, 10.0, 50.0, 10.0)];
    let found = vec![span("Total", 100.0, 300.0, 60.0, 14.0)];
    assert_eq!(spans_not_in_native(found, &native).len(), 1);
}

#[test]
fn test_page_order_numbers_the_spans_in_reading_order() {
    // Page space: y grows up, so the span with the larger y is first.
    let spans = vec![
        span("lower", 72.0, 100.0, 100.0, 12.0),
        span("upper right", 300.0, 400.0, 100.0, 12.0),
        span("upper left", 72.0, 401.0, 100.0, 12.0),
    ];
    let (ordered, text) = page_order(spans);
    assert_eq!(
        ordered
            .iter()
            .map(|s| (s.sequence, s.text.as_str()))
            .collect::<Vec<_>>(),
        vec![(0, "upper left"), (1, "upper right"), (2, "lower")]
    );
    assert_eq!(text, "upper left upper right\nlower");
}

fn unplaced_image() -> Recognised {
    Recognised {
        width: 1000,
        height: 500,
        matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        placement: None,
        output: OcrOutput {
            spans: vec![recognised_line("hello", 100.0, 50.0, 300.0, 100.0)],
            total_confidence: 0.9,
        },
    }
}

/// Without a placement the resolution is not guessed: the default
/// options place nothing, and an explicit scale places by exactly it.
#[test]
fn test_an_unplaced_image_is_not_placed_at_an_assumed_resolution() {
    let image = unplaced_image();
    assert!(image.page_spans(&OcrExtractOptions::default()).is_none());

    for dpi in [150.0f32, 300.0, 600.0] {
        let spans = image
            .page_spans(&OcrExtractOptions::with_dpi(dpi))
            .expect("scaled");
        let scale = dpi / 72.0;
        assert!((spans[0].bbox.x - 100.0 / scale).abs() < 1e-3, "{dpi} dpi");
        assert!((spans[0].bbox.width - 200.0 / scale).abs() < 1e-3, "{dpi} dpi");
    }
}

#[test]
fn test_an_unplaced_image_is_an_error_for_spans_and_loose_text_for_text() {
    let page = PageRecognition {
        images: vec![unplaced_image()],
        skipped: 0,
    };
    let options = OcrExtractOptions::default();
    assert!(page.spans(&options).is_err());
    assert!(page.figures(&options).is_empty(), "no placement, no figure");
    assert_eq!(page.text(&options), "hello", "the text is not lost");
    assert!(page.confidence().is_some());
}

fn placed_image() -> Recognised {
    Recognised {
        width: 1000,
        height: 500,
        matrix: [500.0, 0.0, 0.0, 250.0, 50.0, 100.0],
        placement: Some(Rect::new(50.0, 100.0, 500.0, 250.0)),
        output: OcrOutput {
            spans: vec![recognised_line("placed words", 100.0, 50.0, 300.0, 100.0)],
            total_confidence: 0.9,
        },
    }
}

/// One image without a placement does not take the figures of the
/// images that have one down with it.
#[test]
fn test_an_unplaced_image_leaves_the_placed_figures_of_the_page() {
    let page = PageRecognition {
        images: vec![placed_image(), unplaced_image(), placed_image()],
        skipped: 0,
    };
    let figures = page.figures(&OcrExtractOptions::default());
    assert_eq!(figures.len(), 2);
    assert!(figures
        .iter()
        .all(|f| f.spans.iter().all(|s| s.text == "placed words")));
    // Given a scale the unplaced image still has no extent to anchor a figure.
    assert_eq!(page.figures(&OcrExtractOptions::with_dpi(144.0)).len(), 2);
}

fn recognised_with_confidence(texts_and_confidences: &[(&str, f32)]) -> Vec<OcrSpan> {
    texts_and_confidences
        .iter()
        .map(|(text, confidence)| OcrSpan {
            confidence: *confidence,
            ..recognised_line(text, 0.0, 0.0, 10.0, 10.0)
        })
        .collect()
}

/// Over the limit the boxes kept are the most confident, in their own
/// order, not whichever the recogniser listed first.
#[test]
fn test_boxes_beyond_the_limit_keep_the_most_confident_in_order() {
    let mut spans = recognised_with_confidence(&[
        ("weak a", 0.30),
        ("sure b", 0.95),
        ("weak c", 0.35),
        ("sure d", 0.90),
        ("unknown e", f32::NAN),
        ("sure f", 0.99),
    ]);
    keep_most_confident(&mut spans, 3);
    let kept: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(kept, vec!["sure b", "sure d", "sure f"]);
    // Within the limit nothing is dropped.
    let mut few = recognised_with_confidence(&[("a", 0.1), ("b", 0.2)]);
    keep_most_confident(&mut few, 2);
    assert_eq!(few.len(), 2);
}

/// A page of grey images, `(width, height, grey)` each, painted one
/// above the other.
fn page_of_images(images: &[(u32, u32, u8)]) -> PdfDocument {
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
    ];
    let mut xobjects = String::new();
    let mut content = String::new();
    for (n, _) in images.iter().enumerate() {
        xobjects.push_str(&format!("/Im{n} {} 0 R ", 5 + n));
        content.push_str(&format!("q 50 0 0 50 10 {} cm /Im{n} Do Q\n", 10 + 60 * n));
    }
    objects.push(
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /XObject << {xobjects}>> >> /Contents 4 0 R >>"
        )
        .into_bytes(),
    );
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(content.as_bytes());
    stream.extend_from_slice(b"\nendstream");
    objects.push(stream);
    for &(w, h, grey) in images {
        let mut obj = format!(
            "<< /Type /XObject /Subtype /Image /Width {w} /Height {h} \
                 /ColorSpace /DeviceGray /BitsPerComponent 8 /Length {} >>\nstream\n",
            w * h
        )
        .into_bytes();
        obj.resize(obj.len() + (w * h) as usize, grey);
        obj.extend_from_slice(b"\nendstream");
        objects.push(obj);
    }
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (n, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", n + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    PdfDocument::from_bytes(pdf).expect("open")
}

/// A page whose content stream is `content` and which has no resources.
fn page_with_content(content: &[u8]) -> PdfDocument {
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_vec(),
    ];
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(content);
    stream.extend_from_slice(b"\nendstream");
    objects.push(stream);
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (n, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", n + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).expect("open")
}

/// A recogniser that finds nothing and remembers the size of each image
/// it was handed.
struct Looking(std::sync::Mutex<Vec<(u32, u32)>>);

impl ImageOcr for Looking {
    fn ocr_image(&self, image: &image::DynamicImage) -> error::OcrResult<OcrOutput> {
        self.0.lock().unwrap().push((image.width(), image.height()));
        Ok(OcrOutput {
            spans: vec![],
            total_confidence: 0.0,
        })
    }
}

fn looking() -> Looking {
    Looking(std::sync::Mutex::new(Vec::new()))
}

const SMALL: Limits = Limits {
    images: 3,
    image_samples: 1000,
    decoded_samples: 600,
    reading_samples: u64::MAX,
    boxes: 10,
};

/// Past the limits an image is not decoded or read: not the one over
/// the size, not those beyond the page's total, and the count of those
/// refused is kept.
#[test]
fn test_images_beyond_the_page_limits_are_not_read() {
    let doc = page_of_images(&[(16, 16, 10), (400, 400, 40), (16, 16, 20), (16, 16, 30)]);
    let engine = looking();
    let page = PageRecognition::run_within(&doc, 0, &engine, &SMALL, fingerprint).expect("run");
    // 400 x 400 is over the size; of the three of 256 samples only two
    // fit in 600.
    assert_eq!(*engine.0.lock().unwrap(), vec![(16, 16), (16, 16)]);
    assert_eq!(page.skipped, 2);
    assert_eq!(page.images.len(), 2);
}

/// The readings of all the images of a page share one budget.
#[test]
fn test_the_readings_of_a_page_share_one_budget() {
    let doc = page_of_images(&[(16, 16, 10), (16, 16, 20), (16, 16, 30)]);
    let engine = looking();
    let limits = Limits {
        decoded_samples: u64::MAX,
        reading_samples: 600,
        ..SMALL
    };
    let page = PageRecognition::run_within(&doc, 0, &engine, &limits, fingerprint).expect("run");
    assert_eq!(engine.0.lock().unwrap().len(), 2, "the third has no budget left");
    assert_eq!(page.skipped, 1);
}

/// Images drawn inline in the content stream count against the page's
/// limits like any other: a page of thousands of distinct small ones
/// does not reach the recogniser thousands of times.
#[test]
fn test_inline_images_beyond_the_count_are_not_read() {
    let mut content = Vec::new();
    for n in 0..6u8 {
        content.extend_from_slice(
            format!("q 50 0 0 50 10 {} cm\nBI /W 8 /H 8 /CS /G /BPC 8 ID ", 10 + 60 * u32::from(n))
                .as_bytes(),
        );
        content.extend(std::iter::repeat_n(0x80 + n, 64));
        content.extend_from_slice(b"\nEI Q\n");
    }
    let doc = page_with_content(&content);
    let engine = looking();
    let limits = Limits {
        decoded_samples: u64::MAX,
        ..SMALL
    };
    let page = PageRecognition::run_within(&doc, 0, &engine, &limits, fingerprint).expect("run");
    assert_eq!(engine.0.lock().unwrap().len(), 3, "the count limit is 3");
    assert_eq!(page.skipped, 3);
}

/// With nothing recovered the page's native text is the text; with
/// lines recovered and an assembly that cannot place them, they
/// follow the native text, never dropped.
#[test]
fn test_text_with_extra_spans_never_loses_the_recovered_lines() {
    let doc = page_of_images(&[(16, 16, 10)]);
    assert_eq!(text_with_extra_spans(&doc, 0, "native text", Vec::new()), "native text");
    let extra = vec![span("recovered line", 100.0, 300.0, 120.0, 12.0)];
    let text = text_with_extra_spans(&doc, 0, "native text", extra);
    assert!(text.contains("recovered line"), "{text:?}");
}

fn collide(_: &ImageData) -> u64 {
    0
}

/// The hash only finds candidates: images that collide in it but differ
/// are each read, and one that is really repeated is read once.
#[test]
fn test_images_that_collide_in_the_hash_are_compared_before_a_reading_is_reused() {
    let doc = page_of_images(&[(16, 16, 10), (16, 16, 20), (16, 16, 10)]);
    let engine = looking();
    let limits = Limits {
        decoded_samples: u64::MAX,
        ..SMALL
    };
    let page = PageRecognition::run_within(&doc, 0, &engine, &limits, collide).expect("run");
    assert_eq!(engine.0.lock().unwrap().len(), 2, "two different images, one repeated");
    assert_eq!(page.images.len(), 3);
}

#[test]
fn test_a_page_without_images_is_empty_and_has_no_confidence() {
    let page = PageRecognition {
        images: vec![],
        skipped: 0,
    };
    assert!(page.is_empty());
    assert_eq!(page.confidence(), None);
}
