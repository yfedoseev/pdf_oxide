//! A link is attributed to the region the file specified.
//!
//! 81.6 % of documents with links emitted one link as several consecutive
//! anchors sharing an `href`, and — the severe half — **21 anchors across 11
//! documents displayed one URL and pointed at a different one.** A reader
//! cannot detect a wrong destination.
//!
//! ## Two sites, and both were needed
//!
//! 1. `annotations.rs` parsed `/QuadPoints` only when
//!    `subtype_enum.is_text_markup()`. **`/Link` is not a text-markup
//!    subtype**, so a link's `/QuadPoints` was never read and the field stayed
//!    `None` — nothing downstream could know the annotation covers two
//!    disjoint quadrilaterals. `parse_quad_points` and the whole
//!    `annotation_types::quad_points` module already existed and were correct.
//! 2. `apply_link_annotations_to_ordered_spans` matched any bbox **overlap**
//!    against `/Rect` and took `find`'s **first** hit.
//!
//! Together those produce both symptoms. A link wrapping across two lines has a
//! `/Rect` bounding both lines *and everything between them*, so the whole
//! measure of both lines became anchor text; and where a line carried two
//! links, the span displaying the second URL was handed the first one's URI.
//!
//! ## What the spec supplies, and what it does not
//!
//! Table 173 (`pdf.md:26700`):
//!
//! > **QuadPoints** — An array of 8×*n* numbers specifying the coordinates of
//! > *n* quadrilaterals in default user space that comprise the region in which
//! > the link should be activated. … **If this entry is not present** or the
//! > conforming reader does not recognize it, the region specified by the
//! > **Rect** entry should be used.
//!
//! The fallback is conditioned on *absence*. Falling back to `/Rect` on a file
//! that supplied `/QuadPoints` is not a heuristic choice; it discards the
//! region the file specified. §14.8.4.4.2 (`pdf.md:37958`) says the same from
//! the tagging side: a link whose span "wraps from the end of one line to the
//! beginning of another" **"shall use the QuadPoint entry to denote the active
//! areas on the page."**
//!
//! And the honest counterweight, §14.8.4.4.2 NOTE 1 (`pdf.md:37939`): link
//! annotations "are associated with a **geometric region of the page** rather
//! than with a particular object in its content stream. Any connection between
//! the link and the content is based **solely on visual appearance**." So a
//! geometric match is legitimate — it is all an untagged file gives us. The
//! defect was using the *wrong geometry* and then resolving ties by array
//! order.
//!
//! ## What is fixed here and what is not
//!
//! **Fixed:** `/QuadPoints` is parsed for links; one region per quadrilateral;
//! and attribution picks the region with the largest horizontal overlap instead
//! of the first one in the array. That is the wrong-destination half.
//!
//! **Not fixed:** an anchor still covers the whole span it overlaps, so a link
//! inside a wider merged span still takes that span's full text. Cutting a span
//! at a region boundary needs a split primitive the ordered-span pipeline does
//! not have — it would have to divide `text` at the right character *and* the
//! per-glyph advances that place it — and getting that wrong loses text rather
//! than mis-attributing it. `test_anchor_still_covers_its_whole_span` records
//! the current behaviour so the gap is visible rather than assumed absent.
//!
//! Overlap-not-centre is kept deliberately: the existing comment defends it
//! because it preserves a URL when adjacent runs merge into one wide span the
//! small link region only partly covers. Choosing the *best* overlap cannot
//! lose a link the old code kept — every region that overlapped at all is still
//! a candidate.
//!
//! ## The two gates, and the fixtures that failed to be gates
//!
//! There are two independent changes, so there are two reverts:
//!
//! | revert | goes red |
//! |---|---|
//! | don't parse `/QuadPoints` for `/Link` | `link_annotation_parses_its_quadpoints`, `wrapped_link_does_not_swallow_the_line_between_its_quads` |
//! | `max_by` overlap → `find` first | `the_dominant_link_wins_a_shared_span` |
//!
//! **Both fixtures had to be rebuilt to get there.** The first versions were
//! green under both reverts, because neither contained the defect's
//! precondition:
//!
//! - The wrapped-link fixture put its unrelated run *below* `/Rect`, so
//!   falling back to `/Rect` still excluded it. The run has to sit **inside
//!   `/Rect` and outside every quadrilateral** — which is exactly what a link
//!   wrapping over a paragraph produces.
//! - The two-links fixture drew its runs 240 pt apart, so extraction made two
//!   spans and each overlapped exactly one region. `find`-first is only wrong
//!   when **one span overlaps two regions**, which is the line-wide span the
//!   report describes.
//!
//! A green gate there measured the premise, not the code.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// A page of `runs` — `(text, x, y)`, each its own `Tj` — with the link
/// annotations in `annots` (raw dictionary bodies, objects 6 onward).
fn page_with_links(runs: &[(&str, f32, f32)], annots: &[String]) -> Vec<u8> {
    let mut content = String::new();
    for (text, x, y) in runs {
        content.push_str(&format!("BT /F1 12 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n"));
    }
    let annot_refs: String = (0..annots.len())
        .map(|i| format!("{} 0 R ", i + 6))
        .collect();
    let mut objs = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R \
             /Annots [{annot_refs}] >>"
        )
        .into_bytes(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
           /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    for a in annots {
        objs.push(a.as_bytes().to_vec());
    }
    build(&objs)
}

fn link(rect: &str, quads: Option<&str>, uri: &str) -> String {
    let qp = match quads {
        Some(q) => format!("/QuadPoints [{q}] "),
        None => String::new(),
    };
    format!(
        "<< /Type /Annot /Subtype /Link /Rect [{rect}] {qp}\
         /A << /S /URI /URI ({uri}) >> /Border [0 0 0] >>"
    )
}

/// Every `(anchor text, href)` pair in the rendered HTML, in order.
fn anchors(pdf: Vec<u8>) -> Vec<(String, String)> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let html = doc
        .to_html(0, &ConversionOptions::default())
        .expect("to_html");
    let mut out = Vec::new();
    let mut rest: &str = &html;
    while let Some(i) = rest.find("<a ") {
        rest = &rest[i..];
        let Some(hstart) = rest.find("href=\"") else {
            break;
        };
        let after = &rest[hstart + 6..];
        let Some(hend) = after.find('"') else { break };
        let href = after[..hend].to_string();
        let body = &after[hend..];
        let Some(gt) = body.find('>') else { break };
        let tail = &body[gt + 1..];
        let text = match tail.find("</a>") {
            Some(e) => tail[..e].to_string(),
            None => break,
        };
        out.push((text, href));
        rest = tail;
    }
    out
}

const RFC: &str = "https://www.rfc-editor.org/rfc/rfc3986";
const IANA: &str = "https://www.iana.org/assignments";

#[test]
fn test_link_annotation_parses_its_quadpoints() {
    // Site 1, at its own level. `/Link` is not text markup, so this field was
    // unconditionally `None` and everything downstream had to guess.
    let pdf = page_with_links(
        &[("SEERFCTHREENINEEIGHTSIX", 60.0, 700.0)],
        &[link(
            "60 698 260 714",
            Some("60 714 260 714 260 698 60 698"),
            RFC,
        )],
    );
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let annots = doc.get_annotations(0).expect("annotations");
    assert_eq!(annots.len(), 1, "the link must be parsed at all");
    let quads = annots[0]
        .quad_points
        .as_ref()
        .expect("a /Link's /QuadPoints must be parsed");
    assert_eq!(quads.len(), 1, "one quadrilateral was supplied");
}

#[test]
fn test_the_dominant_link_wins_a_shared_span() {
    // **The severe case, and it needs one span overlapping *two* regions.**
    //
    // A first version drew the two runs 240 pt apart, so extraction produced
    // two spans each overlapping exactly one region — `/Rect` and `find`-first
    // both answered correctly and the test stayed green with the attribution
    // reverted. The report's precondition is a *line-wide* span: "a line-wide
    // span therefore takes the entire line as anchor text and takes the first
    // of the two links on that line."
    //
    // One `Tj`, so one span, roughly x 60..151 at 12 pt. Region A is listed
    // **first** in `/Annots` and overlaps ~10 pt of it; region B is listed
    // second and overlaps ~70 pt. `find` returned A. The anchor's text is
    // overwhelmingly B's, so B is the destination a reader would expect — and
    // taking A is undetectable, because the URL displayed is real, just not
    // this one's.
    let pdf = page_with_links(
        &[("MERGEDLINKRUN", 60.0, 700.0)],
        &[
            // A: the sliver, first in the array.
            link("58 698 70 714", Some("58 714 70 714 70 698 58 698"), IANA),
            // B: most of the run, second in the array.
            link("80 698 300 714", Some("80 714 300 714 300 698 80 698"), RFC),
        ],
    );
    let got = anchors(pdf);
    // The point stands that B's text is not handed A's destination.
    let a = got
        .iter()
        .find(|(t, _)| t.contains("LINKRUN"))
        .unwrap_or_else(|| panic!("the run must be an anchor.\nAll: {got:?}"));
    assert_eq!(
        a.1, RFC,
        "the span is mostly covered by the second link but `find` took the \
         first overlapping region, so the anchor pointed at a URL that is not \
         the one its text belongs to.\nAll: {got:?}"
    );
    // The run is one word, and a word is not divided between two targets: a
    // cut at a region's edge wrote `C](…)hannel` on a page whose link
    // rectangles lie over pictures. The dominant region takes the
    // whole word, so the sliver's destination is not an anchor here at all.
    assert_eq!(
        a.0.trim(),
        "MERGEDLINKRUN",
        "the word is anchored whole, not cut at a region's edge.\nAll: {got:?}"
    );
    assert!(
        !got.iter().any(|(_, h)| h == IANA),
        "the sliver region took part of a word the dominant region anchors.\nAll: {got:?}"
    );
}

#[test]
fn test_two_separated_links_keep_their_own_destinations() {
    // The easy case, kept as a **control**: two runs far enough apart to be
    // two spans, each overlapping exactly one region. `/Rect` and `find`-first
    // already answered this correctly, so it is green under both reverts — it
    // is here to catch a fix that over-applies, not to gate one.
    let pdf = page_with_links(
        &[("RFCLINKTEXT", 60.0, 700.0), ("IANALINKTEXT", 300.0, 700.0)],
        &[
            link("58 698 160 714", Some("58 714 160 714 160 698 58 698"), RFC),
            link("298 698 400 714", Some("298 714 400 714 400 698 298 698"), IANA),
        ],
    );
    let got = anchors(pdf);
    let iana_anchor = got
        .iter()
        .find(|(text, _)| text.contains("IANALINKTEXT"))
        .expect("the second run must be an anchor");
    assert_eq!(
        iana_anchor.1, IANA,
        "the anchor displaying IANALINKTEXT pointed at the other link's \
         destination — the URL was preserved and the association lost, which a \
         reader cannot detect.\nAll anchors: {got:?}"
    );
    let rfc_anchor = got
        .iter()
        .find(|(text, _)| text.contains("RFCLINKTEXT"))
        .expect("the first run must be an anchor");
    assert_eq!(rfc_anchor.1, RFC, "All anchors: {got:?}");
}

#[test]
fn test_wrapped_link_does_not_swallow_the_line_between_its_quads() {
    // **The fixture has to put a line inside `/Rect` and outside both quads**,
    // or `/Rect` answers correctly on its own and the test proves nothing. A
    // first version put the unrelated run *below* `/Rect` and stayed green with
    // `/QuadPoints` parsing reverted.
    //
    // Three lines, 20 pt apart. The link's quadrilaterals cover the first and
    // the third; `/Rect` is the box bounding both, so it also contains the
    // second — which is a different sentence.
    let pdf = page_with_links(
        &[
            ("FIRSTHALFOFLINK", 60.0, 700.0),
            ("MIDDLEPROSELINE", 60.0, 680.0),
            ("SECONDHALFOFLINK", 60.0, 660.0),
        ],
        &[link(
            // /Rect bounds all three lines.
            "58 658 260 714",
            // Quad 1: the top line. Quad 2: the bottom line. Nothing in between.
            Some("58 714 260 714 260 698 58 698 58 674 260 674 260 658 58 658"),
            RFC,
        )],
    );
    let got = anchors(pdf);
    for needle in ["FIRSTHALFOFLINK", "SECONDHALFOFLINK"] {
        let a = got
            .iter()
            .find(|(t, _)| t.contains(needle))
            .unwrap_or_else(|| panic!("{needle} must be an anchor.\nAll: {got:?}"));
        assert_eq!(a.1, RFC, "All: {got:?}");
    }
    assert!(
        !got.iter().any(|(t, _)| t.contains("MIDDLEPROSELINE")),
        "a line inside /Rect but outside every quadrilateral was linked — the \
         region the file specified was discarded in favour of the box bounding \
         it (Table 173, pdf.md:26700).\nAll: {got:?}"
    );
}

#[test]
fn test_link_without_quadpoints_still_falls_back_to_rect() {
    // **Table 173's own fallback, and the control.** The entry is optional and
    // absent here, so `/Rect` is the region — a fix that required
    // `/QuadPoints` would drop every link in every file written before PDF 1.6.
    let pdf =
        page_with_links(&[("PLAINRECTLINK", 60.0, 700.0)], &[link("58 698 200 714", None, RFC)]);
    let got = anchors(pdf);
    let a = got
        .iter()
        .find(|(t, _)| t.contains("PLAINRECTLINK"))
        .unwrap_or_else(|| panic!("the /Rect-only link must still be applied.\nAll: {got:?}"));
    assert_eq!(a.1, RFC, "All: {got:?}");
}

#[test]
fn test_prose_far_from_any_link_is_not_anchored() {
    // The other control: attribution must not widen. A run nowhere near a link
    // region stays plain text.
    let pdf = page_with_links(
        &[("LINKEDRUN", 60.0, 700.0), ("FARAWAYRUN", 60.0, 300.0)],
        &[link(
            "58 698 160 714",
            Some("58 714 160 714 160 698 58 698"),
            RFC,
        )],
    );
    let got = anchors(pdf);
    assert!(
        !got.iter().any(|(t, _)| t.contains("FARAWAYRUN")),
        "a run 400 pt from the link was anchored.\nAll: {got:?}"
    );
}

#[test]
fn test_markdown_and_html_agree_on_destinations() {
    // The differential the analysis asks for: one attribution site, two
    // surfaces. It states no expected count — only that the two agree. The
    // `.md` fragmentation number was half the `.html` one because
    // `coalesce_adjacent_links` was treating the symptom in the converter,
    // which is the wrong layer for a wrong destination.
    let pdf = page_with_links(
        &[("RFCLINKTEXT", 60.0, 700.0), ("IANALINKTEXT", 300.0, 700.0)],
        &[
            link("58 698 160 714", Some("58 714 160 714 160 698 58 698"), RFC),
            link("298 698 400 714", Some("298 714 400 714 400 698 298 698"), IANA),
        ],
    );
    let doc = PdfDocument::from_bytes(pdf.clone()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("to_markdown");
    for (needle, uri) in [("RFCLINKTEXT", RFC), ("IANALINKTEXT", IANA)] {
        assert!(
            md.contains(&format!("]({uri})")),
            "markdown is missing the {needle} destination {uri}.\n{md}"
        );
    }
    let html_pairs = anchors(pdf);
    for (_, href) in &html_pairs {
        assert!(
            md.contains(&format!("]({href})")),
            "html emitted {href} but markdown did not.\n{md}"
        );
    }
}

#[test]
fn test_an_anchor_covers_the_glyphs_its_region_does() {
    // Once a record of what was NOT fixed: a link region covering only part
    // of a span anchored the whole span. Splitting landed with a fix — the
    // run is cut at the glyphs the region covers, using the per-glyph
    // positions the extractor records — so the anchor is the middle word
    // and the words either side keep their own runs.
    let pdf = page_with_links(
        &[("PREFIXWORD LINKEDWORD SUFFIXWORD", 60.0, 700.0)],
        // The region covers the middle word: Helvetica 12 pt puts
        // `PREFIXWORD ` at 84.7 pt, so `LINKEDWORD` runs x 144.7..226.0.
        &[link(
            "144 698 227 714",
            Some("144 714 227 714 227 698 144 698"),
            RFC,
        )],
    );
    let got = anchors(pdf);
    let a = got
        .iter()
        .find(|(_, h)| h == RFC)
        .unwrap_or_else(|| panic!("the link must be applied.\nAll: {got:?}"));
    assert!(
        !a.0.contains("PREFIXWORD") && !a.0.contains("SUFFIXWORD") && a.0.contains("LINKEDWORD"),
        "the anchor is the glyphs the region covers, not the whole run.\nAnchor text: {:?}",
        a.0
    );
}
