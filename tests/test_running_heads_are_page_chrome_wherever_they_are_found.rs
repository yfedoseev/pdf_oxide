//! Running heads and folios are page chrome, whether the file declares them
//! or only their place on the page shows them (ISO 32000-1:2008 §14.8.2.2.2,
//! Table 330).
//!
//! - A `/Pagination` artifact that names no `/Subtype` takes its role from
//!   `/Attached`, and, when that names no single edge, from where it stands
//!   on the page: one wholly in the upper half is a header, one wholly in
//!   the lower half a footer.
//! - The same declaration is the same chrome in a tagged and an untagged
//!   file, on every surface, under one `include_artifacts` option.
//! - An undeclared line of constant text at one place at the page edge, on
//!   most pages, is a running line on every page it stands at that place,
//!   the first one included; a first appearance elsewhere on the page (a
//!   title page) is content. Chrome is never a heading.
//! - A phrase repeated in the body, and a shared form drawn in the body on
//!   every page, are not chrome.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::extractors::text::{ArtifactType, PaginationSubtype};
use pdf_oxide::PdfDocument;

/// A PDF of `pages` content streams on 612 x 792 pages. `tagged` adds a
/// structure tree whose one `/P` per page claims the page's MCID 0.
/// `form` is the content of a Form XObject `/Fm1` every page may draw.
fn pdf(pages: &[String], tagged: bool, form: Option<&str>) -> Vec<u8> {
    pdf_rotated(pages, tagged, form, 0)
}

/// [`pdf`] with every page turned by `/Rotate rotate`.
fn pdf_rotated(pages: &[String], tagged: bool, form: Option<&str>, rotate: i32) -> Vec<u8> {
    let n = pages.len();
    // 1 catalog, 2 pages, 3 font, 4 form, then a page and its content each,
    // then the structure tree.
    let page_id = |i: usize| 5 + 2 * i;
    let root = 5 + 2 * n;
    let mut objects: Vec<String> = Vec::new();
    objects.push(if tagged {
        format!(
            "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> \
             /StructTreeRoot {root} 0 R >>"
        )
    } else {
        "<< /Type /Catalog /Pages 2 0 R >>".to_string()
    });
    let kids: Vec<String> = (0..n).map(|i| format!("{} 0 R", page_id(i))).collect();
    objects.push(format!("<< /Type /Pages /Kids [{}] /Count {n} >>", kids.join(" ")));
    objects.push(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    );
    let form = form.unwrap_or("");
    objects.push(format!(
        "<< /Type /XObject /Subtype /Form /BBox [0 0 200 40] \
         /Resources << /Font << /F1 3 0 R >> >> /Length {} >>\nstream\n{form}\nendstream",
        form.len() + 1
    ));
    for (i, content) in pages.iter().enumerate() {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /StructParents {i} \
             /Rotate {rotate} /Contents {} 0 R /Resources << /Font << /F1 3 0 R >> \
             /XObject << /Fm1 4 0 R >> >> >>",
            page_id(i) + 1
        ));
        objects.push(format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len() + 1));
    }
    if tagged {
        let doc = root + 1;
        let paras: Vec<String> = (0..n).map(|i| format!("{} 0 R", doc + 1 + i)).collect();
        objects.push(format!("<< /Type /StructTreeRoot /K {doc} 0 R >>"));
        objects.push(format!(
            "<< /Type /StructElem /S /Document /P {root} 0 R /K [{}] >>",
            paras.join(" ")
        ));
        for i in 0..n {
            objects.push(format!(
                "<< /Type /StructElem /S /P /P {doc} 0 R /Pg {} 0 R /K 0 >>",
                page_id(i)
            ));
        }
    }
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let size = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

/// The body of page `i`: two paragraphs well inside the page.
fn body(i: usize) -> String {
    format!(
        "BT /F1 11 Tf 72 600 Td (The first paragraph of page {i} begins here.) Tj ET \
         BT /F1 11 Tf 72 586 Td (It goes on to a second line of plain prose.) Tj ET \
         BT /F1 11 Tf 72 400 Td (A later paragraph on page {i}.) Tj ET"
    )
}

fn artifact_of(doc: &PdfDocument, page: usize, text: &str) -> Option<ArtifactType> {
    doc.extract_spans(page)
        .expect("spans")
        .into_iter()
        .find(|s| s.text.contains(text))
        .unwrap_or_else(|| panic!("no span holds {text:?} on page {page}"))
        .artifact_type
}

fn options(include_artifacts: bool) -> ConversionOptions {
    ConversionOptions {
        include_artifacts,
        ..Default::default()
    }
}

/// Whether `text` comes out of page `page` as a heading in Markdown or HTML.
fn is_a_heading(doc: &PdfDocument, page: usize, text: &str) -> bool {
    let md = doc.to_markdown(page, &options(true)).expect("markdown");
    let html = doc.to_html(page, &options(true)).expect("html");
    md.lines()
        .any(|l| l.trim_start().starts_with('#') && l.contains(text))
        || html.split("<h").skip(1).any(|h| {
            h.starts_with(|c: char| c.is_ascii_digit())
                && h.split("</h").next().unwrap_or("").contains(text)
        })
}

/// Page content with a header and a footer each marked `/Pagination`.
/// `header` and `footer` are the property lists after `/Type /Pagination`.
fn declared_page(i: usize, header: &str, footer: &str, tagged: bool) -> String {
    let body = if tagged {
        format!("/P << /MCID 0 >> BDC {} EMC", body(i))
    } else {
        body(i)
    };
    format!(
        "/Artifact << /Type /Pagination {header} >> BDC \
         BT /F1 9 Tf 72 760 Td (Part 42 running head) Tj ET EMC \
         {body} \
         /Artifact << /Type /Pagination {footer} >> BDC \
         BT /F1 9 Tf 72 30 Td (Form line revision C) Tj ET EMC"
    )
}

#[test]
fn test_a_pagination_artifact_without_a_subtype_takes_its_role_from_its_edge_or_its_place() {
    for tagged in [false, true] {
        // /Attached names the edge.
        let pages: Vec<String> = (0..3)
            .map(|i| declared_page(i, "/Attached [/Top]", "/Attached [/Bottom]", tagged))
            .collect();
        let doc = PdfDocument::from_bytes(pdf(&pages, tagged, None)).expect("open");
        assert_eq!(
            artifact_of(&doc, 1, "running head"),
            Some(ArtifactType::Pagination(PaginationSubtype::Header)),
            "tagged: {tagged}"
        );
        assert_eq!(
            artifact_of(&doc, 1, "Form line"),
            Some(ArtifactType::Pagination(PaginationSubtype::Footer)),
            "tagged: {tagged}"
        );
        // Neither /Subtype nor /Attached: the place on the page decides.
        let pages: Vec<String> = (0..3).map(|i| declared_page(i, "", "", tagged)).collect();
        let doc = PdfDocument::from_bytes(pdf(&pages, tagged, None)).expect("open");
        assert_eq!(
            artifact_of(&doc, 1, "running head"),
            Some(ArtifactType::Pagination(PaginationSubtype::Header)),
            "tagged: {tagged}"
        );
        assert_eq!(
            artifact_of(&doc, 1, "Form line"),
            Some(ArtifactType::Pagination(PaginationSubtype::Footer)),
            "tagged: {tagged}"
        );
    }
}

#[test]
fn test_a_pagination_artifact_across_the_middle_of_the_page_keeps_no_single_role() {
    // A side-margin line running from the foot to the head of the page
    // stands in neither half.
    let pages: Vec<String> = (0..3)
        .map(|i| {
            format!(
                "/Artifact << /Type /Pagination >> BDC \
                 BT /F1 9 Tf 0 1 -1 0 30 300 Tm (Side margin line drawn up the page edge) Tj ET \
                 EMC {}",
                body(i)
            )
        })
        .collect();
    let doc = PdfDocument::from_bytes(pdf(&pages, false, None)).expect("open");
    assert_eq!(
        artifact_of(&doc, 1, "Side margin"),
        Some(ArtifactType::Pagination(PaginationSubtype::Other))
    );
}

#[test]
fn test_declared_pagination_is_the_same_chrome_tagged_or_untagged_on_every_surface() {
    for tagged in [false, true] {
        let pages: Vec<String> = (0..3)
            .map(|i| declared_page(i, "/Subtype /Header", "", tagged))
            .collect();
        let doc = PdfDocument::from_bytes(pdf(&pages, tagged, None)).expect("open");
        for page in 0..3 {
            let wanted = format!("first paragraph of page {page}");
            // Default: chrome kept on every surface, and never a heading.
            let text = doc.extract_text(page).expect("text");
            let plain = doc.to_plain_text(page, &options(true)).expect("plain");
            let md = doc.to_markdown(page, &options(true)).expect("md");
            let html = doc.to_html(page, &options(true)).expect("html");
            for (surface, out) in [
                ("text", &text),
                ("plain", &plain),
                ("md", &md),
                ("html", &html),
            ] {
                assert!(out.contains(&wanted), "{surface}, tagged {tagged}: {out}");
                assert!(out.contains("running head"), "{surface}, tagged {tagged}: {out}");
                assert!(out.contains("Form line"), "{surface}, tagged {tagged}: {out}");
            }
            assert!(!is_a_heading(&doc, page, "running head"), "tagged {tagged}");
            // Opt-out: chrome left out of every surface.
            let plain = doc.to_plain_text(page, &options(false)).expect("plain");
            let md = doc.to_markdown(page, &options(false)).expect("md");
            let html = doc.to_html(page, &options(false)).expect("html");
            for (surface, out) in [("plain", &plain), ("md", &md), ("html", &html)] {
                assert!(out.contains(&wanted), "{surface}, tagged {tagged}: {out}");
                assert!(!out.contains("running head"), "{surface}, tagged {tagged}: {out}");
                assert!(!out.contains("Form line"), "{surface}, tagged {tagged}: {out}");
            }
        }
    }
}

/// A constant undeclared head at (55, 756) in 14 pt on every page.
fn constant_head_page(i: usize) -> String {
    format!("BT /F1 14 Tf 55 756 Td (Product Brief) Tj ET {}", body(i))
}

#[test]
fn test_a_constant_running_head_is_chrome_on_every_page_it_stands_at_its_place() {
    let pages: Vec<String> = (0..4).map(constant_head_page).collect();
    let doc = PdfDocument::from_bytes(pdf(&pages, false, None)).expect("open");
    for page in 0..4 {
        assert!(
            artifact_of(&doc, page, "Product Brief").is_some(),
            "page {page}: the running head at its place is chrome"
        );
        assert!(!is_a_heading(&doc, page, "Product Brief"), "page {page}");
        // Kept by default, left out on request, on every surface.
        assert!(doc
            .extract_text(page)
            .expect("text")
            .contains("Product Brief"));
        for out in [
            doc.to_plain_text(page, &options(false)).expect("plain"),
            doc.to_markdown(page, &options(false)).expect("md"),
            doc.to_html(page, &options(false)).expect("html"),
        ] {
            assert!(!out.contains("Product Brief"), "page {page}: {out}");
            assert!(out.contains("first paragraph"), "page {page}: {out}");
        }
    }
}

#[test]
fn test_a_title_page_keeps_its_title_and_the_running_heads_after_it_are_chrome() {
    // The title stands large in the middle of the first page; the same
    // words run at the head of the pages after it.
    let mut pages = vec![format!(
        "BT /F1 24 Tf 150 500 Td (Product Brief) Tj ET {}",
        body(0)
    )];
    pages.extend((1..4).map(constant_head_page));
    let doc = PdfDocument::from_bytes(pdf(&pages, false, None)).expect("open");
    assert_eq!(artifact_of(&doc, 0, "Product Brief"), None, "the title is content");
    // Content, so it stays on every surface when page chrome is left out.
    for out in [
        doc.extract_text(0).expect("text"),
        doc.to_plain_text(0, &options(false)).expect("plain"),
        doc.to_markdown(0, &options(false)).expect("md"),
        doc.to_html(0, &options(false)).expect("html"),
    ] {
        assert!(out.contains("Product Brief"), "the title page lost its title: {out}");
    }
    for page in 1..4 {
        assert!(
            artifact_of(&doc, page, "Product Brief").is_some(),
            "page {page}: the running head is chrome"
        );
        assert!(!is_a_heading(&doc, page, "Product Brief"), "page {page}");
    }
}

#[test]
fn test_a_running_head_that_alternates_between_facing_pages_is_chrome_on_both() {
    let pages: Vec<String> = (0..6)
        .map(|i| {
            let x = if i % 2 == 0 { 55 } else { 440 };
            format!("BT /F1 10 Tf {x} 756 Td (Field Guide Volume) Tj ET {}", body(i))
        })
        .collect();
    let doc = PdfDocument::from_bytes(pdf(&pages, false, None)).expect("open");
    for page in 0..6 {
        assert!(
            artifact_of(&doc, page, "Field Guide").is_some(),
            "page {page}: the running head is chrome"
        );
    }
}

#[test]
fn test_a_phrase_repeated_in_the_body_or_a_shared_form_in_the_body_is_not_chrome() {
    let form = "BT /F1 12 Tf 10 10 Td (Sealed Unit Mark) Tj ET";
    let pages: Vec<String> = (0..4)
        .map(|i| {
            format!(
                "BT /F1 11 Tf 72 300 Td (Keep the unit away from heat) Tj ET \
                 q 1 0 0 1 300 200 cm /Fm1 Do Q {}",
                body(i)
            )
        })
        .collect();
    let doc = PdfDocument::from_bytes(pdf(&pages, false, Some(form))).expect("open");
    for page in 0..4 {
        assert_eq!(artifact_of(&doc, page, "away from heat"), None, "page {page}");
        assert_eq!(artifact_of(&doc, page, "Sealed Unit Mark"), None, "page {page}");
    }
}

#[test]
fn test_a_pagination_artifact_that_gives_its_extent_is_placed_by_it() {
    // The run is drawn high on the page, but the artifact declares its
    // extent at the foot: the declaration places it.
    let pages: Vec<String> = (0..3)
        .map(|i| {
            format!(
                "/Artifact << /Type /Pagination /BBox [72 20 540 40] >> BDC \
                 BT /F1 9 Tf 72 760 Td (Declared extent line) Tj ET EMC {}",
                body(i)
            )
        })
        .collect();
    let doc = PdfDocument::from_bytes(pdf(&pages, false, None)).expect("open");
    assert_eq!(
        artifact_of(&doc, 1, "Declared extent"),
        Some(ArtifactType::Pagination(PaginationSubtype::Footer))
    );
}

#[test]
fn test_a_pagination_artifact_attached_to_a_side_edge_keeps_no_single_role() {
    let pages: Vec<String> = (0..3)
        .map(|i| {
            format!(
                "/Artifact << /Type /Pagination /Attached [/Left] >> BDC \
                 BT /F1 9 Tf 20 760 Td (Side edge line) Tj ET EMC {}",
                body(i)
            )
        })
        .collect();
    let doc = PdfDocument::from_bytes(pdf(&pages, false, None)).expect("open");
    assert_eq!(
        artifact_of(&doc, 1, "Side edge line"),
        Some(ArtifactType::Pagination(PaginationSubtype::Other))
    );
}

#[test]
fn test_a_pagination_artifact_on_a_turned_page_is_placed_as_the_page_is_displayed() {
    // Turned a quarter clockwise, the left edge of the page is its
    // displayed head and the right edge its foot.
    let pages: Vec<String> = (0..3)
        .map(|i| {
            format!(
                "/Artifact << /Type /Pagination >> BDC \
                 BT /F1 9 Tf 0 -1 1 0 20 600 Tm (Head on the left edge) Tj ET EMC \
                 /Artifact << /Type /Pagination >> BDC \
                 BT /F1 9 Tf 0 -1 1 0 590 600 Tm (Foot on the right edge) Tj ET EMC {}",
                body(i)
            )
        })
        .collect();
    let doc = PdfDocument::from_bytes(pdf_rotated(&pages, false, None, 90)).expect("open");
    assert_eq!(
        artifact_of(&doc, 1, "Head on the left"),
        Some(ArtifactType::Pagination(PaginationSubtype::Header))
    );
    assert_eq!(
        artifact_of(&doc, 1, "Foot on the right"),
        Some(ArtifactType::Pagination(PaginationSubtype::Footer))
    );
}

#[test]
fn test_the_page_text_leaves_declared_chrome_out_when_asked() {
    for tagged in [false, true] {
        let pages: Vec<String> = (0..3)
            .map(|i| declared_page(i, "/Subtype /Header", "", tagged))
            .collect();
        let doc = PdfDocument::from_bytes(pdf(&pages, tagged, None)).expect("open");
        let text = doc
            .extract_text_with_options(1, &options(false))
            .expect("text");
        assert!(text.contains("first paragraph of page 1"), "tagged {tagged}: {text}");
        assert!(!text.contains("running head"), "tagged {tagged}: {text}");
        assert!(!text.contains("Form line"), "tagged {tagged}: {text}");
    }
}

#[test]
fn test_unclaimed_chrome_of_a_tagged_page_reads_at_the_page_edges() {
    let pages: Vec<String> = (0..3)
        .map(|i| declared_page(i, "/Attached [/Top]", "/Attached [/Bottom]", true))
        .collect();
    let doc = PdfDocument::from_bytes(pdf(&pages, true, None)).expect("open");
    let text = doc.extract_text(1).expect("text");
    let md = doc.to_markdown(1, &options(true)).expect("md");
    let html = doc.to_html(1, &options(true)).expect("html");
    for (surface, out) in [("text", &text), ("md", &md), ("html", &html)] {
        let head = out.find("running head").expect("head");
        let body = out.find("first paragraph").expect("body");
        let foot = out.find("Form line").expect("foot");
        assert!(head < body && body < foot, "{surface}:\n{out}");
    }
}

/// Pages that draw a form at the head of the page whose optional-content
/// group declares it a header or footer page element (Table 102, `/HF`).
fn header_footer_form_pdf(pages: usize) -> Vec<u8> {
    // 1 catalog, 2 pages, 3 font, 4 form, 5 group, then a page and its
    // content each.
    let kids: Vec<String> = (0..pages).map(|i| format!("{} 0 R", 6 + 2 * i)).collect();
    let form = "BT /F1 9 Tf 0 0 Td (Group declared running line) Tj ET";
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [5 0 R] /D << /ON [5 0 R] >> >> >>"
            .to_string(),
        format!("<< /Type /Pages /Kids [{}] /Count {pages} >>", kids.join(" ")),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 -4 300 12] /OC 5 0 R \
             /Resources << /Font << /F1 3 0 R >> >> /Length {} >>\nstream\n{form}\nendstream",
            form.len() + 1
        ),
        "<< /Type /OCG /Name (Headers and footers) /Usage << /PageElement << /Subtype /HF >> >> >>"
            .to_string(),
    ];
    for i in 0..pages {
        let content = format!("q 1 0 0 1 72 760 cm /Fm1 Do Q {}", body(i));
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
             /Resources << /Font << /F1 3 0 R >> /XObject << /Fm1 4 0 R >> >> >>",
            7 + 2 * i
        ));
        objects.push(format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len() + 1));
    }
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let size = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_a_form_its_group_declares_a_header_or_footer_is_placed_as_one() {
    let doc = PdfDocument::from_bytes(header_footer_form_pdf(3)).expect("open");
    assert_eq!(
        artifact_of(&doc, 1, "Group declared running line"),
        Some(ArtifactType::Pagination(PaginationSubtype::Header))
    );
    let md = doc.to_markdown(1, &options(false)).expect("md");
    assert!(!md.contains("Group declared"), "{md}");
    assert!(md.contains("first paragraph of page 1"), "{md}");
}

#[test]
fn test_a_running_head_never_shares_a_paragraph_with_the_body_under_it() {
    // A tagged page: a two-line declared head, and a caption set close
    // under it, the first content the tree claims.
    let pages: Vec<String> = (0..3)
        .map(|i| {
            format!(
                "/Artifact << /Type /Pagination /Subtype /Header >> BDC \
                 BT /F1 12 Tf 72 776 Td ( ) Tj ET \
                 BT /F1 12 Tf 72 760 Td (Photograph Exhibit) Tj ET \
                 BT /F1 12 Tf 72 746 Td (Model Unit Nine) Tj ET EMC \
                 /P << /MCID 0 >> BDC BT /F1 12 Tf 72 730 Td (Caption of view {i}) Tj ET EMC"
            )
        })
        .collect();
    let doc = PdfDocument::from_bytes(pdf(&pages, true, None)).expect("open");
    let md = doc.to_markdown(1, &options(true)).expect("md");
    let html = doc.to_html(1, &options(true)).expect("html");
    let plain = doc.to_plain_text(1, &options(true)).expect("plain");
    assert!(
        md.lines()
            .all(|l| !(l.contains("Model Unit Nine") && l.contains("Caption of view"))),
        "md:\n{md}"
    );
    assert!(
        html.split("</p>")
            .all(|p| !(p.contains("Model Unit Nine") && p.contains("Caption of view"))),
        "html:\n{html}"
    );
    assert!(
        plain
            .lines()
            .all(|l| !(l.contains("Model Unit Nine") && l.contains("Caption of view"))),
        "plain:\n{plain}"
    );
    // A run of white space in the head is no line of chrome: the page's text
    // does not open with a blank line.
    let text = doc.extract_text(1).expect("text");
    assert!(text.starts_with("Photograph Exhibit"), "text:\n{text:?}");
}

#[test]
fn test_a_running_value_beside_its_label_stays_on_the_label_line() {
    // At the head of each page a label, the same on every page, and beside
    // it a date that changes from page to page: the date is running
    // furniture, the label is not, and the two are one line.
    let pages: Vec<String> = (0..4)
        .map(|i| {
            format!(
                "BT /F1 9 Tf 72 760 Td (Recorded at:) Tj ET \
                 BT /F1 9 Tf 140 760 Td (2024-06-1{i}, 10:0{i}) Tj ET {}",
                body(i)
            )
        })
        .collect();
    let doc = PdfDocument::from_bytes(pdf(&pages, false, None)).expect("open");
    for page in 1..4 {
        let stamp = format!("2024-06-1{page}, 10:0{page}");
        let md = doc.to_markdown(page, &options(true)).expect("md");
        let html = doc.to_html(page, &options(true)).expect("html");
        let plain = doc.to_plain_text(page, &options(true)).expect("plain");
        assert!(
            md.lines()
                .any(|l| l.contains("Recorded at:") && l.contains(&stamp)),
            "md:\n{md}"
        );
        assert!(
            html.split("</p>")
                .any(|p| p.contains("Recorded at:") && p.contains(&stamp)),
            "html:\n{html}"
        );
        assert!(
            plain
                .lines()
                .any(|l| l.contains("Recorded at:") && l.contains(&stamp)),
            "plain:\n{plain}"
        );
    }
}

#[test]
fn test_the_lines_of_a_running_foot_are_not_run_together() {
    // A tagged page's foot: two lines set close, the second indented, a run
    // of white space between them in the artifact.
    let pages: Vec<String> = (0..3)
        .map(|i| {
            format!(
                "/P << /MCID 0 >> BDC {} EMC \
                 /Artifact << /Type /Pagination /Subtype /Footer >> BDC \
                 BT /F1 9 Tf 72 40 Td (Copies only with the written approval of the lab) Tj ET \
                 BT /F1 9 Tf 72 34 Td ( ) Tj ET \
                 BT /F1 9 Tf 100 31 Td (Phone 555 0100) Tj ET EMC",
                body(i)
            )
        })
        .collect();
    let doc = PdfDocument::from_bytes(pdf(&pages, true, None)).expect("open");
    let text = doc.extract_text(1).expect("text");
    assert!(!text.contains("labPhone"), "text:\n{text}");
    assert!(text.contains("approval of the lab"), "text:\n{text}");
    assert!(text.contains("Phone 555 0100"), "text:\n{text}");
}

#[test]
fn test_a_block_marked_pagination_in_the_middle_of_the_page_is_not_moved_to_its_head() {
    // A tagged page whose producer marks a block of the page body as a
    // pagination artifact of no role; it stands in the upper half, below
    // the head band, and the tree claims the first paragraph above it.
    let pages: Vec<String> = (0..3)
        .map(|i| {
            format!(
                "/P << /MCID 0 >> BDC BT /F1 11 Tf 72 700 Td (Opening paragraph of page {i}.) Tj ET EMC \
                 /Artifact << /Type /Pagination >> BDC \
                 BT /F1 10 Tf 72 520 Td (Marked block first line) Tj ET \
                 BT /F1 10 Tf 72 506 Td (Marked block second line) Tj ET EMC"
            )
        })
        .collect();
    let doc = PdfDocument::from_bytes(pdf(&pages, true, None)).expect("open");
    let text = doc.extract_text(1).expect("text");
    let opening = text.find("Opening paragraph").expect("opening");
    let block = text.find("Marked block first line").expect("block");
    assert!(opening < block, "text:\n{text}");
}
