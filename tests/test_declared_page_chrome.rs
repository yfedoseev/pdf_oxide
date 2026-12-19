//! Page chrome the file declares itself: a pagination artifact (marked
//! content, tagged or not) and an optional-content group whose usage names
//! it a page element. Declared chrome takes the same output policy on every
//! surface: left out when artifacts are not wanted, and never a heading or a
//! body paragraph when they are.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::extractors::text::{ArtifactType, PaginationSubtype};
use pdf_oxide::PdfDocument;

/// Assemble a multi-page untagged document. Page `i` has content `pages[i]`;
/// object 3 is Helvetica, 4 is Helvetica-Bold. `catalog_extra` and
/// `resources_extra` add entries to the catalog and the page resources;
/// `objects` are numbered from 10 up by the caller.
fn build(
    pages: &[String],
    catalog_extra: &str,
    resources_extra: &str,
    objects: &[(usize, String)],
) -> Vec<u8> {
    let n = pages.len();
    let first_page = 20usize;
    let mut objs: Vec<(usize, String)> = Vec::new();
    let kids: Vec<String> = (0..n)
        .map(|i| format!("{} 0 R", first_page + 2 * i))
        .collect();
    objs.push((1, format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>")));
    objs.push((2, format!("<< /Type /Pages /Kids [{}] /Count {n} >>", kids.join(" "))));
    objs.push((
        3,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
    ));
    objs.push((
        4,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .into(),
    ));
    objs.extend(objects.iter().cloned());
    for (i, content) in pages.iter().enumerate() {
        let page = first_page + 2 * i;
        objs.push((
            page,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 3 0 R /F2 4 0 R >> {resources_extra} >> \
                 /Contents {} 0 R >>",
                page + 1
            ),
        ));
        objs.push((
            page + 1,
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        ));
    }
    let max = objs.iter().map(|(id, _)| *id).max().unwrap();
    let mut off = vec![None; max + 1];
    let mut buf: Vec<u8> = b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec();
    for (id, body) in &objs {
        off[*id] = Some(buf.len());
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", max + 1).as_bytes());
    for o in off.iter().skip(1) {
        match o {
            Some(o) => buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes()),
            None => buf.extend_from_slice(b"0000000000 65535 f \n"),
        }
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", max + 1)
            .as_bytes(),
    );
    buf
}

/// Six unique ten-point body lines, so the page's body size is ten points.
fn body(page: usize) -> String {
    let mut s = String::from("BT /F1 10 Tf 14 TL 72 640 Td\n");
    for line in 0..6 {
        s.push_str(&format!(
            "(Body sentence {page} {line} carries ordinary words about the subject.) Tj T*\n"
        ));
    }
    s.push_str("ET\n");
    s
}

fn without_artifacts() -> ConversionOptions {
    ConversionOptions {
        include_artifacts: false,
        ..ConversionOptions::default()
    }
}

/// All three surfaces for one page.
fn surfaces(
    doc: &PdfDocument,
    page: usize,
    opts: &ConversionOptions,
) -> [(&'static str, String); 3] {
    [
        ("text", doc.to_plain_text(page, opts).unwrap()),
        ("markdown", doc.to_markdown(page, opts).unwrap()),
        ("html", doc.to_html(page, opts).unwrap()),
    ]
}

fn heading_lines(md: &str) -> Vec<&str> {
    md.lines().filter(|l| l.starts_with('#')).collect()
}

// ---- optional-content page elements ----------------------------------

fn ocg_document(header_subtype: &str, art_subtype: &str) -> Vec<u8> {
    let content = format!(
        "/OC /Hd BDC BT /F2 18 Tf 72 740 Td (Running Title Words) Tj ET EMC\n\
         /OC /Bg BDC BT /F2 30 Tf 200 400 Td (Faint Backdrop Words) Tj ET EMC\n{}",
        body(0)
    );
    build(
        &[content],
        "/OCProperties << /OCGs [10 0 R 11 0 R] /D << /Order [10 0 R 11 0 R] >> >>",
        "/Properties << /Hd 10 0 R /Bg 11 0 R >>",
        &[
            (
                10,
                format!(
                    "<< /Type /OCG /Name (Layer A) \
                     /Usage << /PageElement << /Subtype /{header_subtype} >> >> >>"
                ),
            ),
            (
                11,
                format!(
                    "<< /Type /OCG /Name (Layer B) \
                     /Usage << /PageElement << /Subtype /{art_subtype} >> >> >>"
                ),
            ),
        ],
    )
}

#[test]
fn test_a_group_declared_as_a_header_is_left_out_with_artifacts() {
    let doc = PdfDocument::from_bytes(ocg_document("HF", "BG")).unwrap();
    for (what, out) in surfaces(&doc, 0, &without_artifacts()) {
        assert!(out.contains("Body sentence 0 0"), "{what}: {out:?}");
        assert!(!out.contains("Running Title Words"), "{what} kept the declared header: {out:?}");
        assert!(
            !out.contains("Faint Backdrop Words"),
            "{what} kept the declared backdrop: {out:?}"
        );
    }
}

#[test]
fn test_a_group_declared_as_a_header_is_never_a_heading() {
    let doc = PdfDocument::from_bytes(ocg_document("HF", "BG")).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(
        heading_lines(&md)
            .iter()
            .all(|h| !h.contains("Running Title") && !h.contains("Backdrop")),
        "declared chrome promoted to a heading: {md:?}"
    );
}

#[test]
fn test_a_group_declared_as_a_header_is_a_pagination_artifact_in_the_spans() {
    let doc = PdfDocument::from_bytes(ocg_document("HF", "BG")).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let head = spans
        .iter()
        .find(|s| s.text.contains("Running Title"))
        .unwrap();
    assert!(
        matches!(head.artifact_type, Some(ArtifactType::Pagination(_))),
        "{:?}",
        head.artifact_type
    );
    let back = spans
        .iter()
        .find(|s| s.text.contains("Faint Backdrop"))
        .unwrap();
    assert!(back.artifact_type.is_some(), "{:?}", back.artifact_type);
    let body = spans
        .iter()
        .find(|s| s.text.contains("Body sentence"))
        .unwrap();
    assert!(body.artifact_type.is_none());
}

#[test]
fn test_a_group_with_no_page_element_usage_is_body_text() {
    // Guard: a group that declares nothing about page elements is ordinary
    // content.
    let content = format!(
        "/OC /Hd BDC BT /F1 10 Tf 72 700 Td (Ordinary layer words) Tj ET EMC\n{}",
        body(0)
    );
    let pdf = build(
        &[content],
        "/OCProperties << /OCGs [10 0 R] /D << /Order [10 0 R] >> >>",
        "/Properties << /Hd 10 0 R >>",
        &[(10, "<< /Type /OCG /Name (Layer A) >>".into())],
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    for (what, out) in surfaces(&doc, 0, &without_artifacts()) {
        assert!(out.contains("Ordinary layer words"), "{what}: {out:?}");
    }
}

// ---- pagination artifacts in an untagged file ---------------------------

fn untagged_artifact_page(props: &str) -> Vec<u8> {
    let content = format!(
        "/Artifact {props} BDC BT /F2 18 Tf 72 750 Td (Folio Line Words) Tj ET EMC\n{}",
        body(0)
    );
    build(&[content], "", "", &[])
}

#[test]
fn test_an_untagged_pagination_artifact_is_left_out_on_every_surface() {
    let doc =
        PdfDocument::from_bytes(untagged_artifact_page("<</Type /Pagination /Subtype /Header>>"))
            .unwrap();
    for (what, out) in surfaces(&doc, 0, &without_artifacts()) {
        assert!(out.contains("Body sentence 0 0"), "{what}: {out:?}");
        assert!(!out.contains("Folio Line Words"), "{what} kept the artifact: {out:?}");
    }
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Body sentence 0 0"), "{text:?}");
}

#[test]
fn test_a_pagination_artifact_is_never_a_heading() {
    let doc =
        PdfDocument::from_bytes(untagged_artifact_page("<</Type /Pagination /Subtype /Header>>"))
            .unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(
        heading_lines(&md).iter().all(|h| !h.contains("Folio Line")),
        "a pagination artifact became a heading: {md:?}"
    );
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(
        !html.contains("<h1>Folio") && !html.contains("<h2>Folio") && !html.contains("<h3>Folio"),
        "a pagination artifact became a heading: {html:?}"
    );
}

#[test]
fn test_a_pagination_artifact_without_subtype_takes_it_from_the_edge_it_is_attached_to() {
    let top =
        PdfDocument::from_bytes(untagged_artifact_page("<</Type /Pagination /Attached [/Top]>>"))
            .unwrap();
    let s = top.extract_spans(0).unwrap();
    let head = s.iter().find(|s| s.text.contains("Folio Line")).unwrap();
    assert_eq!(
        head.artifact_type,
        Some(ArtifactType::Pagination(PaginationSubtype::Header)),
        "{:?}",
        head.artifact_type
    );
    let bottom = PdfDocument::from_bytes(untagged_artifact_page(
        "<</Type /Pagination /Attached [/Bottom]>>",
    ))
    .unwrap();
    let s = bottom.extract_spans(0).unwrap();
    let foot = s.iter().find(|s| s.text.contains("Folio Line")).unwrap();
    assert_eq!(
        foot.artifact_type,
        Some(ArtifactType::Pagination(PaginationSubtype::Footer)),
        "{:?}",
        foot.artifact_type
    );
}

#[test]
fn test_a_pagination_artifact_with_both_edges_attached_stays_unclassified() {
    // Guard: two edges name no single side; the subtype stays "other".
    let doc = PdfDocument::from_bytes(untagged_artifact_page(
        "<</Type /Pagination /Attached [/Top /Bottom]>>",
    ))
    .unwrap();
    let s = doc.extract_spans(0).unwrap();
    let span = s.iter().find(|s| s.text.contains("Folio Line")).unwrap();
    assert_eq!(span.artifact_type, Some(ArtifactType::Pagination(PaginationSubtype::Other)));
}

// ---- a constant running header in an untagged file -----------------------

fn datasheet(pages: usize, header_on: impl Fn(usize) -> bool) -> Vec<u8> {
    let contents: Vec<String> = (0..pages)
        .map(|p| {
            let head = if header_on(p) {
                "BT /F2 18 Tf 54 740 Td (Data Sheet) Tj ET\n"
            } else {
                ""
            };
            format!("{head}{}", body(p))
        })
        .collect();
    build(&contents, "", "", &[])
}

#[test]
fn test_a_header_repeated_at_one_place_on_every_page_is_chrome_without_a_marker() {
    let doc = PdfDocument::from_bytes(datasheet(10, |_| true)).unwrap();
    for page in 1..10 {
        for (what, out) in surfaces(&doc, page, &without_artifacts()) {
            assert!(out.contains(&format!("Body sentence {page} 0")), "{what} p{page}: {out:?}");
            assert!(!out.contains("Data Sheet"), "{what} p{page} kept the header: {out:?}");
        }
        let md = doc
            .to_markdown(page, &ConversionOptions::default())
            .unwrap();
        assert!(
            heading_lines(&md).iter().all(|h| !h.contains("Data Sheet")),
            "page {page} made the running header a heading: {md:?}"
        );
    }
}

#[test]
fn test_a_header_repeated_at_its_place_is_chrome_on_the_first_page_too() {
    // The first page sets the header where every other page does, so it is
    // the running header there too, not a title.
    let doc = PdfDocument::from_bytes(datasheet(10, |_| true)).unwrap();
    let out = doc.to_plain_text(0, &without_artifacts()).unwrap();
    assert!(!out.contains("Data Sheet"), "{out:?}");
    assert!(out.contains("Body sentence 0 0"), "{out:?}");
}

#[test]
fn test_a_phrase_repeated_on_few_pages_is_not_chrome() {
    // Guard: three pages in ten is not a running header.
    let doc = PdfDocument::from_bytes(datasheet(10, |p| p % 4 == 1)).unwrap();
    let out = doc.to_plain_text(5, &without_artifacts()).unwrap();
    assert!(out.contains("Body sentence 5 0"));
    let out = doc.to_plain_text(9, &without_artifacts()).unwrap();
    assert!(out.contains("Data Sheet"), "{out:?}");
}

#[test]
fn test_a_phrase_repeated_in_the_body_of_every_page_is_not_chrome() {
    // Guard: a constant line in the middle of the page is content.
    let contents: Vec<String> = (0..8)
        .map(|p| format!("BT /F1 10 Tf 72 400 Td (Repeated body phrase) Tj ET\n{}", body(p)))
        .collect();
    let doc = PdfDocument::from_bytes(build(&contents, "", "", &[])).unwrap();
    for page in 0..8 {
        let out = doc.to_plain_text(page, &without_artifacts()).unwrap();
        assert!(out.contains("Repeated body phrase"), "page {page}: {out:?}");
    }
}

#[test]
fn test_a_two_page_document_does_not_lose_a_line_both_pages_share() {
    // Guard: two pages are too few to call a shared top line a running one.
    let doc = PdfDocument::from_bytes(datasheet(2, |_| true)).unwrap();
    let out = doc.to_plain_text(1, &without_artifacts()).unwrap();
    assert!(out.contains("Data Sheet"), "{out:?}");
}
