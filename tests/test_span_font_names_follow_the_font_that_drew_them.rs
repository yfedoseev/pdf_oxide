//! A span is named by the `/BaseFont` of the font that drew it, read in the
//! resource scope where the `Tf` ran, as `extract_chars` names its glyphs.
//!
//! ISO 32000-1:2008 §7.8.3: the scope of a resource name is local to its
//! content stream. So a form XObject's `/F7` can be a font the page does not
//! have, or a different font from the page's `/F7`. `/BaseFont` is the
//! PostScript name of the font (Table 111).
//!
//! Each test builds a small synthetic PDF of one shape and checks the font
//! name of the spans holding each run; the shapes are listed on the tests.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn content_stream(dict: &str, body: &str) -> String {
    format!("<< {dict}/Length {} >>\nstream\n{body}\nendstream", body.len())
}

fn form(resources: &str, body: &str) -> String {
    content_stream(&format!("/Type /XObject /Subtype /Form /BBox [0 0 400 30] {resources}"), body)
}

fn type1(base_font: &str) -> String {
    format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base_font} >>")
}

/// A PDF whose objects are `objects`, numbered from 1; object 1 is the
/// catalog and object 2 the page tree.
fn pdf_from_objects(objects: &[String]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for offset in offsets {
        pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

fn page(contents: u32, resources: &str) -> String {
    format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {contents} 0 R \
         /Resources << {resources} >> >>"
    )
}

/// Checks that on `page` every span holding each run is named by its font,
/// in `extract_spans` and `extract_words`; `extract_chars` is the control.
fn assert_runs_named(doc: &PdfDocument, page: usize, runs: &[(&str, &str)]) {
    let spans = doc.extract_spans(page).unwrap();
    let words = doc.extract_words(page).unwrap();
    let chars = doc.extract_chars(page).unwrap();
    for &(run, font) in runs {
        let span_fonts: Vec<&str> = spans
            .iter()
            .filter(|s| s.text.contains(run))
            .map(|s| s.font_name.as_str())
            .collect();
        assert!(!span_fonts.is_empty(), "page {page}: no span holds {run:?}");
        assert!(
            span_fonts.iter().all(|f| *f == font),
            "page {page} spans: {run:?} in {span_fonts:?}, want {font}"
        );
        let word_fonts: Vec<&str> = words
            .iter()
            .filter(|w| w.text.contains(run))
            .map(|w| w.dominant_font.as_str())
            .collect();
        assert!(!word_fonts.is_empty(), "page {page}: no word holds {run:?}");
        assert!(
            word_fonts.iter().all(|f| *f == font),
            "page {page} words: {run:?} in {word_fonts:?}, want {font}"
        );
        // Control: the glyphs of the run's first letter carry the same name.
        let first = run.chars().next().unwrap();
        assert!(
            chars.iter().any(|c| c.char == first && c.font_name == font),
            "page {page} chars: no {first:?} in {font}"
        );
    }
}

/// An outer form defines `/F7` as Times-Roman and draws a nested form that
/// defines its own `/F7` as Courier; the page has no `/F7`.
#[test]
fn test_nested_forms_reusing_a_resource_name_each_name_their_own_font() {
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        page(4, "/XObject << /Fo 5 0 R >>"),
        content_stream("", "q 1 0 0 1 72 650 cm /Fo Do Q"),
        form(
            "/Resources << /Font << /F7 7 0 R >> /XObject << /Fi 6 0 R >> >> ",
            "BT /F7 12 Tf 0 10 Td (Outerrun) Tj ET q 1 0 0 1 200 10 cm /Fi Do Q",
        ),
        form(
            "/Resources << /Font << /F7 8 0 R >> >> ",
            "BT /F7 12 Tf 0 0 Td (Innerrun) Tj ET",
        ),
        type1("Times-Roman"),
        type1("Courier"),
    ]))
    .unwrap();
    assert_runs_named(&doc, 0, &[("Outerrun", "Times-Roman"), ("Innerrun", "Courier")]);
}

/// The page draws in its `/F7` (Helvetica), then a form whose own `/F7` is
/// Courier at the same size, then more page text without a new `Tf`.
#[test]
fn test_page_and_form_sharing_a_resource_name_each_name_their_own_font() {
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        page(4, "/Font << /F7 6 0 R >> /XObject << /Fm 5 0 R >>"),
        content_stream(
            "",
            "BT /F7 12 Tf 72 700 Td (Pagerun) Tj ET q 1 0 0 1 72 600 cm /Fm Do Q \
             BT 72 500 Td (Tailrun) Tj ET",
        ),
        form("/Resources << /Font << /F7 7 0 R >> >> ", "BT /F7 12 Tf 0 0 Td (Formrun) Tj ET"),
        type1("Helvetica"),
        type1("Courier"),
    ]))
    .unwrap();
    assert_runs_named(
        &doc,
        0,
        &[
            ("Pagerun", "Helvetica"),
            ("Formrun", "Courier"),
            ("Tailrun", "Helvetica"),
        ],
    );
}

/// A form with no `/Resources` of its own draws with the page's `/F2`.
#[test]
fn test_form_without_resources_is_named_by_the_page_font_it_inherits() {
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        page(4, "/Font << /F2 6 0 R >> /XObject << /Fm 5 0 R >>"),
        content_stream("", "q 1 0 0 1 72 600 cm /Fm Do Q"),
        form("", "BT /F2 12 Tf 0 0 Td (Inheritrun) Tj ET"),
        type1("Times-Italic"),
    ]))
    .unwrap();
    assert_runs_named(&doc, 0, &[("Inheritrun", "Times-Italic")]);
}

/// Two sibling forms give `/F5` different fonts. Two pages share one content
/// stream, so the second page replays both forms from the form cache.
#[test]
fn test_sibling_forms_giving_one_name_different_fonts_on_a_walk_and_a_replay() {
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".into(),
        page(5, "/XObject << /Fa 6 0 R /Fb 7 0 R >>"),
        page(5, "/XObject << /Fa 6 0 R /Fb 7 0 R >>"),
        content_stream("", "q 1 0 0 1 72 650 cm /Fa Do Q q 1 0 0 1 72 550 cm /Fb Do Q"),
        form(
            "/Resources << /Font << /F5 8 0 R >> >> ",
            "BT /F5 12 Tf 0 0 Td (Siblingone) Tj ET",
        ),
        form(
            "/Resources << /Font << /F5 9 0 R >> >> ",
            "BT /F5 12 Tf 0 0 Td (Siblingtwo) Tj ET",
        ),
        type1("Courier"),
        type1("Times-Bold"),
    ]))
    .unwrap();
    for page in 0..2 {
        assert_runs_named(&doc, page, &[("Siblingone", "Courier"), ("Siblingtwo", "Times-Bold")]);
    }
}

/// Two pages share one content stream that draws in `/F7` and then draws a
/// form whose own `/F7` is Courier; the pages give `/F7` different fonts.
/// The second page replays the form from the cache.
#[test]
fn test_form_replayed_on_a_page_whose_fonts_differ_keeps_its_own_font() {
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".into(),
        page(5, "/Font << /F7 7 0 R >> /XObject << /Fm 6 0 R >>"),
        page(5, "/Font << /F7 8 0 R >> /XObject << /Fm 6 0 R >>"),
        content_stream("", "BT /F7 12 Tf 72 700 Td (Ownrun) Tj ET q 1 0 0 1 72 600 cm /Fm Do Q"),
        form(
            "/Resources << /Font << /F7 9 0 R >> >> ",
            "BT /F7 12 Tf 0 0 Td (Cachedrun) Tj ET",
        ),
        type1("Helvetica"),
        type1("Times-Roman"),
        type1("Courier"),
    ]))
    .unwrap();
    assert_runs_named(&doc, 0, &[("Ownrun", "Helvetica"), ("Cachedrun", "Courier")]);
    assert_runs_named(&doc, 1, &[("Ownrun", "Times-Roman"), ("Cachedrun", "Courier")]);
}

/// A page shows `/F7` without defining it, after a form that defines its own
/// `/F7`: the page's run keeps the resource name rather than borrow the
/// form's font.
#[test]
fn test_page_showing_an_undefined_name_does_not_borrow_a_forms_font() {
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        page(4, "/XObject << /Fm 5 0 R >>"),
        content_stream("", "q 1 0 0 1 72 650 cm /Fm Do Q BT /F7 12 Tf 72 500 Td (Strayrun) Tj ET"),
        form("/Resources << /Font << /F7 6 0 R >> >> ", "BT /F7 12 Tf 0 0 Td (Formrun) Tj ET"),
        type1("Courier"),
    ]))
    .unwrap();
    assert_runs_named(&doc, 0, &[("Formrun", "Courier")]);
    let stray: Vec<String> = doc
        .extract_spans(0)
        .unwrap()
        .into_iter()
        .filter(|s| s.text.contains("Strayrun"))
        .map(|s| s.font_name)
        .collect();
    assert_eq!(stray, ["F7"]);
}

/// The page's `/F1` and a form's `/F2` are two font objects with one
/// `/BaseFont` (different encodings); both runs report it.
#[test]
fn test_two_font_objects_sharing_a_base_font_both_report_it() {
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        page(4, "/Font << /F1 6 0 R >> /XObject << /Fm 5 0 R >>"),
        content_stream("", "BT /F1 12 Tf 72 700 Td (Firstrun) Tj ET q 1 0 0 1 72 600 cm /Fm Do Q"),
        form(
            "/Resources << /Font << /F2 7 0 R >> >> ",
            "BT /F2 12 Tf 0 0 Td (Secondrun) Tj ET",
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /MacRomanEncoding >>".into(),
    ]))
    .unwrap();
    assert_runs_named(&doc, 0, &[("Firstrun", "Helvetica"), ("Secondrun", "Helvetica")]);
}

/// The page's `/F7` is Helvetica and a form's own `/F7`, at the same size, is
/// Helvetica-Bold. Markdown and HTML style the form's run bold and the page's
/// run plain.
#[test]
fn test_markdown_and_html_bold_follow_the_font_that_drew_the_run() {
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        page(4, "/Font << /F7 6 0 R >> /XObject << /Fm 5 0 R >>"),
        content_stream(
            "",
            "BT /F7 12 Tf 72 700 Td (Plainwords stay plain) Tj ET \
             q 1 0 0 1 72 600 cm /Fm Do Q",
        ),
        form(
            "/Resources << /Font << /F7 7 0 R >> >> ",
            "BT /F7 12 Tf 0 0 Td (Strongwords are bold) Tj ET",
        ),
        type1("Helvetica"),
        type1("Helvetica-Bold"),
    ]))
    .unwrap();
    assert_runs_named(
        &doc,
        0,
        &[
            ("Plainwords", "Helvetica"),
            ("Strongwords", "Helvetica-Bold"),
        ],
    );

    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let line = |word: &str| {
        md.lines()
            .find(|l| l.contains(word))
            .unwrap_or_default()
            .to_string()
    };
    assert!(line("Strongwords").contains("**"), "form run not bold in markdown:\n{md}");
    assert!(!line("Plainwords").contains("**"), "page run bold in markdown:\n{md}");

    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    let before = |word: &str| {
        let at = html
            .find(word)
            .unwrap_or_else(|| panic!("{word} not in html:\n{html}"));
        html[html[..at]
            .rfind('>')
            .map_or(0, |gt| html[..gt].rfind('<').unwrap_or(0))..at]
            .to_string()
    };
    let bold = |tag: &str| tag.contains("<strong") || tag.contains("<b>") || tag.contains("bold");
    assert!(bold(&before("Strongwords")), "form run not bold in html:\n{html}");
    assert!(!bold(&before("Plainwords")), "page run bold in html:\n{html}");
}

/// The first page draws a form first, so its run is the page's first span;
/// the second page draws its own `/F7` run first and then replays the form
/// from the cache. The replayed span must not be taken for the page's first
/// span: each keeps its own font.
#[test]
fn test_a_replayed_form_span_numbered_like_a_pages_own_keeps_both_fonts() {
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".into(),
        page(5, "/Font << /F7 8 0 R >> /XObject << /Fm 7 0 R >>"),
        page(6, "/Font << /F7 9 0 R >> /XObject << /Fm 7 0 R >>"),
        content_stream("", "q 1 0 0 1 72 600 cm /Fm Do Q BT /F7 12 Tf 72 700 Td (Firstpage) Tj ET"),
        content_stream(
            "",
            "BT /F7 12 Tf 72 700 Td (Secondpage) Tj ET q 1 0 0 1 72 600 cm /Fm Do Q",
        ),
        form(
            "/Resources << /Font << /F7 10 0 R >> >> ",
            "BT /F7 12 Tf 0 10 Td (Cachedrun) Tj ET",
        ),
        type1("Times-Roman"),
        type1("Helvetica"),
        type1("Courier"),
    ]))
    .unwrap();
    assert_runs_named(&doc, 0, &[("Firstpage", "Times-Roman"), ("Cachedrun", "Courier")]);
    assert_runs_named(&doc, 1, &[("Secondpage", "Helvetica"), ("Cachedrun", "Courier")]);
}

/// The page selects its `/F7` (Helvetica) and draws a form whose own `/F7`
/// is Courier. The form draws a run in its `/F7` inside `q ... Q`, then
/// shows text without a `Tf`: `Q` puts back the font object in effect at
/// `q`, the page's Helvetica, not the form's font of that name.
#[test]
fn test_q_q_inside_a_form_keeps_the_font_object_in_effect() {
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        page(4, "/Font << /F7 6 0 R >> /XObject << /Fm 5 0 R >>"),
        content_stream("", "BT /F7 12 Tf 72 700 Td (Pagerun) Tj ET q 1 0 0 1 72 600 cm /Fm Do Q"),
        form(
            "/Resources << /Font << /F7 7 0 R >> >> ",
            "q BT /F7 10 Tf 0 20 Td (Ownrun) Tj ET Q BT 200 0 Td (Keptrun) Tj ET",
        ),
        type1("Helvetica"),
        type1("Courier"),
    ]))
    .unwrap();
    assert_runs_named(
        &doc,
        0,
        &[
            ("Pagerun", "Helvetica"),
            ("Ownrun", "Courier"),
            ("Keptrun", "Helvetica"),
        ],
    );
}

/// The form's own fonts have no `/F7`; it draws in its `/F9` inside
/// `q ... Q`, then shows text without a `Tf`: the run is drawn with the
/// page's Helvetica and named by it.
#[test]
fn test_q_q_inside_a_form_without_the_name_keeps_the_font_object_in_effect() {
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        page(4, "/Font << /F7 6 0 R >> /XObject << /Fm 5 0 R >>"),
        content_stream("", "BT /F7 12 Tf 72 700 Td (Pagerun) Tj ET q 1 0 0 1 72 600 cm /Fm Do Q"),
        form(
            "/Resources << /Font << /F9 7 0 R >> >> ",
            "q BT /F9 10 Tf 0 20 Td (Ownrun) Tj ET Q BT 200 0 Td (Keptrun) Tj ET",
        ),
        type1("Helvetica"),
        type1("Courier"),
    ]))
    .unwrap();
    assert_runs_named(&doc, 0, &[("Pagerun", "Helvetica"), ("Keptrun", "Helvetica")]);
}

/// The page selects its `/F7` (Helvetica); a form whose own `/F7` is
/// Helvetica-Bold shows text without a `Tf`. The run is drawn with the
/// page's plain font: named Helvetica and not bold.
#[test]
fn test_an_inherited_font_gives_the_run_its_weight_not_a_forms_font_of_that_name() {
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        page(4, "/Font << /F7 6 0 R >> /XObject << /Fm 5 0 R >>"),
        content_stream("", "BT /F7 12 Tf 72 700 Td (Pagerun) Tj ET q 1 0 0 1 72 600 cm /Fm Do Q"),
        form("/Resources << /Font << /F7 7 0 R >> >> ", "BT 0 10 Td (Inheritedrun) Tj ET"),
        type1("Helvetica"),
        type1("Helvetica-Bold"),
    ]))
    .unwrap();
    assert_runs_named(&doc, 0, &[("Inheritedrun", "Helvetica")]);
    let weights: Vec<_> = doc
        .extract_spans(0)
        .unwrap()
        .into_iter()
        .filter(|s| s.text.contains("Inheritedrun"))
        .map(|s| s.font_weight)
        .collect();
    assert!(
        weights.iter().all(|w| !w.is_bold()),
        "inherited plain font reported bold: {weights:?}"
    );
}

/// A form whose own `/F7` is Courier leaves a `q` open. Its end restores
/// the state of the `Do`, so the page's later text is drawn with the
/// page's `/F7`, Times-Roman.
#[test]
fn test_a_form_leaving_a_q_open_does_not_leak_its_font_to_the_page() {
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        page(4, "/Font << /F7 6 0 R >> /XObject << /Fm 5 0 R >>"),
        content_stream("", "BT /F7 12 Tf ET /Fm Do BT 72 700 Td (Afterrun) Tj ET"),
        form(
            "/Resources << /Font << /F7 7 0 R >> >> ",
            "BT /F7 12 Tf 0 10 Td (Formrun) Tj ET q 0 g",
        ),
        type1("Times-Roman"),
        type1("Courier"),
    ]))
    .unwrap();
    assert_runs_named(&doc, 0, &[("Formrun", "Courier"), ("Afterrun", "Times-Roman")]);
}

/// A form with two stray `Q`s cannot restore the page's own `q`: after the
/// form the font in effect is the one at its `Do`, Helvetica.
#[test]
fn test_stray_q_in_a_form_does_not_restore_the_pages_saved_state() {
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        page(4, "/Font << /F7 6 0 R /F8 7 0 R >> /XObject << /Fm 5 0 R >>"),
        content_stream(
            "",
            "BT /F7 12 Tf ET q BT /F8 12 Tf ET /Fm Do BT 72 700 Td (Afterrun) Tj ET Q",
        ),
        form(
            "/Resources << /Font << /F9 8 0 R >> >> ",
            "Q Q BT /F9 12 Tf 0 10 Td (Formrun) Tj ET",
        ),
        type1("Times-Roman"),
        type1("Helvetica"),
        type1("Courier"),
    ]))
    .unwrap();
    assert_runs_named(&doc, 0, &[("Formrun", "Courier"), ("Afterrun", "Helvetica")]);
}

/// A page's spans come out in the same order, with the same sequence
/// numbers, whether or not an earlier page that drew the same form was
/// extracted first (the second page then replays the form from the cache).
#[test]
fn test_a_pages_span_order_does_not_depend_on_earlier_pages_being_read() {
    let pdf = pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".into(),
        page(5, "/Font << /F7 7 0 R >> /XObject << /Fm 6 0 R >>"),
        page(5, "/Font << /F7 7 0 R >> /XObject << /Fm 6 0 R >>"),
        content_stream(
            "",
            "BT /F7 12 Tf 72 700 Td (Firstrun) Tj ET q 1 0 0 1 72 600 cm /Fm Do Q \
             BT /F7 12 Tf 300 610 Td (Lastrun) Tj ET",
        ),
        form(
            "/Resources << /Font << /F7 8 0 R >> >> ",
            "BT /F7 12 Tf 0 10 Td (Cachedrun) Tj ET",
        ),
        type1("Helvetica"),
        type1("Courier"),
    ]);
    let order = |doc: &PdfDocument| -> Vec<(String, usize)> {
        doc.extract_spans(1)
            .unwrap()
            .into_iter()
            .map(|s| (s.text, s.sequence))
            .collect()
    };
    let fresh = PdfDocument::from_bytes(pdf.clone()).unwrap();
    let alone = order(&fresh);
    let after_first = PdfDocument::from_bytes(pdf).unwrap();
    after_first.extract_spans(0).unwrap();
    assert_eq!(order(&after_first), alone);
}

/// Every span carries the mapping provenance of the font that drew it,
/// whether the page or a form drew it and whatever name it now reports: the
/// page's font maps through a /ToUnicode CMap, the form's font of the same
/// resource name through its encoding, and each run reports its own.
#[test]
fn test_spans_carry_the_mapping_provenance_of_the_font_that_drew_them() {
    use pdf_oxide::fonts::MappingProvenance;
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
                /CMapName /Synthetic def 1 begincodespacerange <00> <FF> endcodespacerange \
                1 beginbfrange <20> <7E> <0020> endbfrange endcmap \
                CMapName currentdict /CMap defineresource pop end end";
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        page(4, "/Font << /F7 6 0 R >> /XObject << /Fm 5 0 R >>"),
        content_stream("", "BT /F7 12 Tf 72 700 Td (Pagerun) Tj ET q 1 0 0 1 72 600 cm /Fm Do Q"),
        form(
            "/Resources << /Font << /F7 7 0 R >> >> ",
            "BT /F7 12 Tf 0 10 Td (Formrun) Tj ET",
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 8 0 R >>".into(),
        type1("Courier"),
        content_stream("", cmap),
    ]))
    .unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let provenance_of = |run: &str| -> Vec<Option<MappingProvenance>> {
        spans
            .iter()
            .filter(|s| s.text.contains(run))
            .map(|s| s.provenance)
            .collect()
    };
    assert_eq!(provenance_of("Pagerun"), vec![Some(MappingProvenance::ToUnicode)]);
    let form = provenance_of("Formrun");
    assert_eq!(form.len(), 1, "one span holds the form's run");
    // A simple font with no /ToUnicode maps through its encoding's glyph
    // names, not through the page font's CMap.
    assert_eq!(form[0], Some(MappingProvenance::EncodingName), "{form:?}");
}

/// A form that leaves its text object open still owns its last run: drawn
/// on two pages at one position, walked on the first and replayed from the
/// form cache on the second, it shows the run on both, named by the form's
/// own font.
#[test]
fn test_a_run_a_form_leaves_open_is_the_forms_on_every_draw() {
    let draw = "BT /F7 12 Tf 72 700 Td (Pagerun) Tj ET q 1 0 0 1 72 600 cm /Fm Do Q";
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R 9 0 R] /Count 2 >>".into(),
        page(4, "/Font << /F7 6 0 R >> /XObject << /Fm 5 0 R >>"),
        content_stream("", draw),
        form("/Resources << /Font << /F7 7 0 R >> >> ", "BT /F7 12 Tf 0 10 Td (Openrun) Tj"),
        type1("Helvetica"),
        type1("Courier"),
        content_stream("", draw),
        page(8, "/Font << /F7 6 0 R >> /XObject << /Fm 5 0 R >>"),
    ]))
    .unwrap();
    for page_index in 0..2 {
        let spans = doc.extract_spans(page_index).unwrap();
        let open: Vec<_> = spans
            .iter()
            .filter(|s| s.text.contains("Openrun"))
            .collect();
        assert_eq!(
            open.len(),
            1,
            "page {page_index}: {:?}",
            spans
                .iter()
                .map(|s| (&s.text, &s.font_name))
                .collect::<Vec<_>>()
        );
        assert_eq!(open[0].font_name, "Courier", "page {page_index}");
    }
}

/// A run a form leaves open is clipped to the form's bounding box like any
/// other run the form draws: drawn above the box, it is not on the page.
#[test]
fn test_a_run_a_form_leaves_open_is_clipped_to_the_forms_box() {
    let doc = PdfDocument::from_bytes(pdf_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        page(4, "/Font << /F7 6 0 R >> /XObject << /Fm 5 0 R >>"),
        content_stream("", "BT /F7 12 Tf 72 700 Td (Pagerun) Tj ET q 1 0 0 1 72 600 cm /Fm Do Q"),
        form(
            "/Resources << /Font << /F7 7 0 R >> >> ",
            "BT /F7 12 Tf 0 10 Td (Inside) Tj ET BT /F7 12 Tf 0 80 Td (Outside) Tj",
        ),
        type1("Helvetica"),
        type1("Courier"),
    ]))
    .unwrap();
    // A clipped run stays in the spans, flagged, and out of the text.
    let spans = doc.extract_spans(0).unwrap();
    let shown = |w: &str| spans.iter().any(|s| s.text.contains(w) && !s.clipped);
    assert!(shown("Inside"), "{spans:?}");
    assert!(!shown("Outside"), "{spans:?}");
    assert!(!doc.extract_text(0).unwrap().contains("Outside"));
}
