//! ISO 32000-1:2008 sets no limit on how often a form draws another or an
//! image is painted (Annex C leaves limits to the implementation), so a page of
//! a kilobyte could ask for millions of draws. The work repeated content asks
//! for is bounded and the cut is reported; ordinary content is read whole.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// One page of `content` with `resources`, and `objects` numbered from 5.
fn page(content: &str, resources: &str, objects: &[Vec<u8>]) -> PdfDocument {
    page_of(content, resources, "", "", objects)
}

fn page_of(
    content: &str,
    resources: &str,
    page: &str,
    catalog: &str,
    objects: &[Vec<u8>],
) -> PdfDocument {
    let mut all: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, format!("<< /Type /Catalog /Pages 2 0 R {catalog} >>").into_bytes()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R {page} \
                 /Resources << {resources} >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
    ];
    for (n, body) in (5..).zip(objects) {
        all.push((n, 0, body.clone()));
    }
    PdfDocument::from_bytes(common::build_pdf_from_objects(&all)).expect("the file opens")
}

/// `depth` forms, each drawing the next `fan` times at places of its own; the
/// last paints `leaf`.
fn forms(depth: usize, fan: usize, leaf: &str) -> PdfDocument {
    let objects: Vec<Vec<u8>> = (0..depth)
        .map(|i| {
            let (body, resources) = if i + 1 == depth {
                (leaf.to_string(), String::new())
            } else {
                let step = 1.5 * (fan as f32).powi(i as i32);
                let body: String = (0..fan)
                    .map(|k| format!("q 1 0 0 1 {} 0 cm /F Do Q ", k as f32 * step))
                    .collect();
                (body, format!("/XObject << /F {} 0 R >>", 6 + i))
            };
            common::stream_body(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 9999 9999] \
                     /Resources << {resources} >>"
                ),
                body.as_bytes(),
            )
        })
        .collect();
    page("/F Do", "/XObject << /F 5 0 R >>", &objects)
}

fn says(doc: &PdfDocument, what: &str) -> bool {
    doc.take_structured_warnings()
        .iter()
        .any(|w| w.message.contains(what))
}

const AGAIN: &str = "drawn again";

#[test]
fn test_paths_of_forms_that_draw_one_another_are_bounded_and_the_cut_is_reported() {
    let doc = forms(8, 2, "0 0 5 5 re f");
    assert_eq!(doc.extract_paths(0).unwrap().len(), 128);
    assert!(!says(&doc, AGAIN));

    let doc = forms(20, 2, "0 0 5 5 re f");
    let paths = doc.extract_paths(0).unwrap().len();
    assert!((1..=250_000).contains(&paths), "{paths}");
    assert!(says(&doc, AGAIN));
}

#[test]
fn test_images_of_forms_that_draw_one_another_are_bounded_and_the_cut_is_reported() {
    let image = "q 9 0 0 9 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /G ID a EI Q";
    let doc = forms(5, 2, image);
    assert_eq!(doc.page_image_handles(0).unwrap().len(), 16);
    assert_eq!(doc.extract_images(0).unwrap().len(), 16);
    assert!(!says(&doc, AGAIN));

    let doc = forms(20, 2, image);
    assert!(doc.page_image_handles(0).unwrap().len() <= 62_500);
    assert!(says(&doc, AGAIN));
    let doc = forms(20, 2, image);
    assert!(doc.extract_images(0).unwrap().len() <= 100_001);
    assert!(says(&doc, AGAIN));
    let doc = forms(20, 2, image);
    doc.extract_text(0).unwrap();
    assert!(says(&doc, AGAIN));
}

#[test]
fn test_copies_of_one_image_are_bounded_by_their_pixels_and_the_cut_is_reported() {
    let image = |side: usize| {
        common::stream_body(
            &format!(
                "/Type /XObject /Subtype /Image /Width {side} /Height {side} \
                 /BitsPerComponent 1 /ColorSpace /DeviceGray"
            ),
            &vec![0; side.div_ceil(8) * side],
        )
    };
    let doc = page(&"/I Do ".repeat(200), "/XObject << /I 5 0 R >>", &[image(64)]);
    assert_eq!(doc.extract_images(0).unwrap().len(), 200);
    assert!(!says(&doc, AGAIN));

    let doc = page(&"/I Do ".repeat(300), "/XObject << /I 5 0 R >>", &[image(1000)]);
    assert_eq!(doc.extract_images(0).unwrap().len(), 251, "one, and 250 megapixels more");
    assert!(says(&doc, AGAIN));
}

/// A form's first drawing, and the page's own draws, are never cut.
#[test]
fn test_a_page_drawing_a_small_form_many_times_is_read_whole() {
    let form =
        common::stream_body("/Type /XObject /Subtype /Form /BBox [0 0 9 9]", b"0 0 5 5 re f");
    let content: String = (0..3000)
        .map(|k| format!("q 1 0 0 1 {} {} cm /F Do Q ", k % 60 * 10, k / 60 * 10))
        .collect();
    let doc = page(&content, "/XObject << /F 5 0 R >>", &[form]);
    assert_eq!(doc.extract_paths(0).unwrap().len(), 3000);
    assert!(!says(&doc, AGAIN));
}

/// A ruled table whose one cell holds more characters than the widest field
/// the formatting machinery writes.
#[test]
fn test_a_table_cell_of_seventy_thousand_characters_is_written_whole() {
    let mut content = String::from("0.5 w ");
    for r in 0..=4 {
        content += &format!("20 {0} m 580 {0} l S ", 780 - r * 100);
    }
    for x in [20, 200, 400, 580] {
        content += &format!("{x} 380 m {x} 780 l S ");
    }
    let long = "x".repeat(70_000);
    for r in 0..4 {
        for (k, x) in [22, 202, 402].into_iter().enumerate() {
            let (size, scale, text) = if r == 1 && k == 0 {
                (3.0, 0.13, long.as_str())
            } else {
                (9.0, 100.0, "v")
            };
            content += &format!(
                "BT {scale} Tz /F {size} Tf 1 0 0 1 {x} {} Tm ({text}) Tj ET ",
                730 - r * 100
            );
        }
    }
    let font = b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_vec();
    let doc = page(&content, "/Font << /F 5 0 R >>", &[font]);
    let text = doc.extract_text(0).unwrap();
    assert!(text.chars().filter(|&c| c == 'x').count() >= 70_000);
    assert!(text.len() < 90_000, "the rows beside it are not padded to it: {}", text.len());
}

/// A tagged table of two rows of headers over one of values. The first header
/// is one cell of `text` spanning `span` columns.
fn tagged(text: &str, span: usize) -> PdfDocument {
    let element = |s: &str, parent: u32, rest: &str| {
        format!("<< /Type /StructElem /S /{s} /P {parent} 0 R /Pg 3 0 R {rest} >>").into_bytes()
    };
    let objects = [
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_vec(),
        b"<< /Type /StructTreeRoot /K 7 0 R /ParentTree 8 0 R >>".to_vec(),
        element("Table", 6, "/K [9 0 R 10 0 R]"),
        b"<< /Nums [0 [12 0 R 13 0 R 14 0 R 15 0 R 16 0 R]] >>".to_vec(),
        element("THead", 7, "/K [17 0 R 18 0 R]"),
        element("TR", 7, "/K [15 0 R 16 0 R]"),
        b"null".to_vec(),
        element("TH", 17, &format!("/K 0 /A << /O /Table /ColSpan {span} >>")),
        element("TH", 18, "/K 1"),
        element("TH", 18, "/K 2"),
        element("TD", 10, "/K 3"),
        element("TD", 10, "/K 4"),
        element("TR", 9, "/K [12 0 R]"),
        element("TR", 9, "/K [13 0 R 14 0 R]"),
    ];
    let content: String = [
        (20, 700, text),
        (20, 680, "ab"),
        (300, 680, "cd"),
        (20, 660, "ef"),
        (300, 660, "gh"),
    ]
    .iter()
    .enumerate()
    .map(|(i, (x, y, t))| {
        format!("/P << /MCID {i} >> BDC BT /F 0.05 Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET EMC ")
    })
    .collect();
    page_of(
        &content,
        "/Font << /F 5 0 R >>",
        "/StructParents 0",
        "/MarkInfo << /Marked true >> /StructTreeRoot 6 0 R",
        &objects,
    )
}

#[test]
fn test_a_spanning_header_is_repeated_only_while_that_stays_small() {
    let options = ConversionOptions::default();
    let markdown = tagged("Totals", 2).to_markdown(0, &options).unwrap();
    assert!(markdown.contains("| Totals ab | Totals cd |"), "{markdown}");

    let long = "H".repeat(5_000);
    let markdown = tagged(&long, 1000).to_markdown(0, &options).unwrap();
    assert!(markdown.contains(&long));
    assert!(markdown.len() < 100_000, "{}", markdown.len());
}

/// Objects without `endobj` and no cross-reference table: each was read on
/// over every object after it.
#[test]
fn test_opening_a_file_of_unended_objects_reads_it_a_few_times_not_once_per_object() {
    use std::io::{Cursor, Read, Seek, SeekFrom};
    use std::sync::atomic::{AtomicUsize, Ordering};
    static READ: AtomicUsize = AtomicUsize::new(0);
    struct Counted(Cursor<Vec<u8>>);
    impl Read for Counted {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.0.read(buf)?;
            READ.fetch_add(n, Ordering::Relaxed);
            Ok(n)
        }
    }
    impl Seek for Counted {
        fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
            self.0.seek(to)
        }
    }
    let mut data = b"%PDF-1.7\n".to_vec();
    for n in 10..1010 {
        data.extend(format!("{n} 0 obj\n").bytes());
    }
    data.extend(vec![b'\n'; 60_000]);
    let length = data.len();
    let _ = pdf_oxide::xref_reconstruction::reconstruct_xref(&mut Counted(Cursor::new(data)));
    let read = READ.load(Ordering::Relaxed);
    assert!(read > 0);
    // Each object may still fill one read buffer (8 KiB) in each scan.
    assert!(read < 40 * length + 3 * 1000 * 8192, "{read} bytes read of {length}");
}

/// A form's content is replayed at each of its draws whatever it paints, and
/// also when the page itself draws it again.
#[test]
fn test_a_long_form_the_page_draws_again_and_again_is_bounded() {
    let form = common::stream_body(
        "/Type /XObject /Subtype /Form /BBox [0 0 1 1]",
        "0 0 1 1 re n BT ET\n".repeat(50_000).as_bytes(),
    );
    let content: String = (0..1_000)
        .map(|k| format!("q 1 0 0 1 {k} 0 cm /F Do Q "))
        .collect();
    let open = || page(&content, "/XObject << /F 5 0 R >>", std::slice::from_ref(&form));
    let walks: [(&str, fn(&PdfDocument)); 3] = [
        ("paths", |doc| drop(doc.extract_paths(0).unwrap())),
        ("handles", |doc| drop(doc.page_image_handles(0).unwrap())),
        ("images", |doc| drop(doc.extract_images(0).unwrap())),
    ];
    for (name, walk) in walks {
        let doc = open();
        walk(&doc);
        // A walk that never reads such a form has nothing to cut.
        assert!(says(&doc, AGAIN) || name != "paths", "{name}");
    }
    #[cfg(feature = "rendering")]
    {
        let doc = open();
        let options = pdf_oxide::rendering::RenderOptions::with_dpi(36);
        pdf_oxide::rendering::render_page(&doc, 0, &options).unwrap();
        assert!(says(&doc, AGAIN));
    }
}

/// What is listed does not depend on what was read before.
#[test]
fn test_the_images_of_a_form_are_the_same_on_every_call() {
    const SIDE: usize = 4_000;
    const IMAGES: usize = 20;
    let content: String = (0..IMAGES)
        .map(|k| format!("q 9 0 0 9 {} 0 cm /I{k} Do Q ", k * 10))
        .collect();
    let names: String = (0..IMAGES)
        .map(|k| format!("/I{k} {} 0 R ", 6 + k))
        .collect();
    let mut objects = vec![common::stream_body(
        &format!(
            "/Type /XObject /Subtype /Form /BBox [0 0 612 792] \
             /Resources << /XObject << {names} >> >>"
        ),
        content.as_bytes(),
    )];
    // 16 million pixels each, as a scan's.
    let samples = vec![0; SIDE / 8 * SIDE];
    objects.extend((0..IMAGES).map(|_| {
        common::stream_body(
            &format!(
                "/Type /XObject /Subtype /Image /Width {SIDE} /Height {SIDE} \
                 /BitsPerComponent 1 /ColorSpace /DeviceGray"
            ),
            &samples,
        )
    }));
    let doc = page("/F Do", "/XObject << /F 5 0 R >>", &objects);
    for call in 0..2 {
        assert_eq!(doc.extract_images(0).unwrap().len(), IMAGES, "call {call}");
        assert!(!says(&doc, AGAIN), "call {call}");
    }
}
