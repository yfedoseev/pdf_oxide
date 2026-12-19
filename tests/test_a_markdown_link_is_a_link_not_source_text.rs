//! A markdown link becomes a link, not glyphs spelling its source.
//!
//! `PdfBuilder`'s markdown renderer parsed `**bold**`, `*italic*` and
//! `` `code` `` and nothing else, so `[Example Site](https://example.com)`
//! was painted on the page exactly as written — brackets, parentheses and
//! URL — and no link annotation was produced. The same renderer drew a GFM
//! table's alignment row, `|:---|---:|`, as visible text.
//!
//! ## What this is and is not
//!
//! **Not a conformance failure.** Markdown is not in ISO 32000-1, and
//! nothing in the specification requires a converter to produce links. The
//! defect is that the converter fails to convert: source syntax reaches the
//! page as content.
//!
//! §12.5.6.5 is cited for the *mechanism* of the half that adds an
//! annotation (`docs/spec/pdf.md:26664`):
//!
//! > A *link annotation* represents either a hypertext link to a destination
//! > elsewhere in the document (see 12.3.2, "Destinations") or an action to
//! > be performed (12.6, "Actions").
//!
//! with Table 173 making `/Subtype /Link` required and `/A` the optional
//! action — here a `/URI` action. That is what a link *is* in a PDF; it is
//! not a clause the old behaviour violated.
//!
//! ## What is fixed and what is not
//!
//! Fixed: links and images no longer paint their source, links get an
//! annotation, and a table is its cells — one run each, at a column x —
//! rather than a monospace grid. The pipes and the alignment row are
//! syntax and are not shown. §9.4.3 is what shows the cell strings; no
//! clause requires the converter to emit a ruled `Table` structure element.

use pdf_oxide::api::Pdf;
use pdf_oxide::PdfDocument;

/// Render `markdown` and return the bytes.
fn render(markdown: &str) -> Vec<u8> {
    let mut pdf = Pdf::from_markdown(markdown).expect("markdown renders");
    pdf.to_bytes().expect("bytes")
}

/// Render `markdown` and extract the text of its first page.
fn text_of(markdown: &str) -> String {
    let doc = PdfDocument::from_bytes(render(markdown)).expect("the rendered PDF parses");
    doc.extract_text(0).expect("extract")
}

/// Every `/URI` action on the first page, in page order.
fn uris(markdown: &str) -> Vec<String> {
    let doc = PdfDocument::from_bytes(render(markdown)).expect("the rendered PDF parses");
    doc.get_annotations(0)
        .expect("annotations")
        .into_iter()
        .filter_map(|a| match a.action {
            Some(pdf_oxide::annotations::LinkAction::Uri(u)) => Some(u),
            _ => None,
        })
        .collect()
}

/// **The control.** Plain prose must survive the round trip, or nothing
/// below is measuring the link parser.
#[test]
fn test_a_plain_paragraph_still_renders() {
    let out = text_of("Ordinary prose with no markup at all.");
    assert!(
        out.contains("Ordinary prose"),
        "a plain paragraph must render and extract, or every assertion in \
         this file is about a document that was never built:\n{out:?}"
    );
}

/// **The control.** The emphasis parser the link parser now recurses into
/// must keep consuming its own markers.
#[test]
fn test_emphasis_markers_are_still_consumed() {
    let out = text_of("This is **bold** and *italic* and `code`.");
    assert!(out.contains("bold") && out.contains("italic") && out.contains("code"));
    for marker in ["**", "`"] {
        assert!(
            !out.contains(marker),
            "the emphasis marker {marker:?} reached the page:\n{out:?}"
        );
    }
}

#[test]
fn test_a_link_paints_its_label_and_not_its_source() {
    let out = text_of("Visit [Example Site](https://example.com/page) today.");
    assert!(out.contains("Example Site"), "the link's label must be drawn:\n{out:?}");
    for fragment in ["](", "https://example.com", "[Example"] {
        assert!(
            !out.contains(fragment),
            "markdown source {fragment:?} was painted onto the page as text \
            :\n{out:?}"
        );
    }
}

#[test]
fn test_a_link_produces_a_uri_annotation() {
    assert_eq!(
        uris("Visit [Example Site](https://example.com/page) today."),
        vec!["https://example.com/page".to_string()],
        "a markdown link must become a §12.5.6.5 link annotation carrying a \
         /URI action; without one the label is ordinary text and the link is \
         gone"
    );
}

/// Emphasis inside a label is parsed, and every run the label produced is
/// covered — a label that fans out into several styled runs must not lose
/// the tail of its link.
#[test]
fn test_a_styled_label_keeps_its_link_across_every_run() {
    let md = "See [**the** manual](https://example.com/m).";
    let out = text_of(md);
    assert!(out.contains("the") && out.contains("manual"));
    assert!(!out.contains("**"), "emphasis markers inside a label:\n{out:?}");
    let found = uris(md);
    assert_eq!(
        found.len(),
        2,
        "the label became two styled runs, so both must be covered; got \
         {found:?}"
    );
    assert!(found.iter().all(|u| u == "https://example.com/m"), "{found:?}");
}

/// **The control that bounds the change.** A bracket with no link shape
/// after it is ordinary text and must stay on the page, exactly as a stray
/// `*` already does. Green on both builds by design.
#[test]
fn test_an_unmatched_bracket_stays_literal() {
    let out = text_of("An array index a[0] and an open [bracket here.");
    assert!(
        out.contains("a[0]") && out.contains("[bracket"),
        "a bracket that opens no link must be drawn literally, the same way \
         a stray emphasis marker is:\n{out:?}"
    );
}

/// An image is not a link.
///
/// Handling `[` without handling `![` would have been worse than doing
/// nothing: the `!` stays in the text and the alternate text becomes a link
/// to the image's own URL. The alternate text is drawn, and no annotation
/// is produced.
#[test]
fn test_an_image_paints_its_alt_text_and_links_nowhere() {
    let md = "Here: ![a diagram](https://example.com/d.png) and prose.";
    let out = text_of(md);
    assert!(out.contains("a diagram"), "the alt text must be drawn:\n{out:?}");
    for fragment in ["![", "](", "d.png"] {
        assert!(
            !out.contains(fragment),
            "image source {fragment:?} was painted onto the page:\n{out:?}"
        );
    }
    assert!(
        uris(md).is_empty(),
        "activating a picture's caption must not open the picture's own URL: \
         {:?}",
        uris(md)
    );
}

const TABLE: &str = "| Name | Price |\n|:-----|------:|\n| Apple | 1 |\n";

/// The reported half that is fixed: the alignment row is syntax, and syntax
/// does not belong on the page.
#[test]
fn test_a_table_does_not_paint_its_alignment_row() {
    let out = text_of(TABLE);
    for fragment in [":--", "--:", ":-"] {
        assert!(
            !out.contains(fragment),
            "the GFM alignment row {fragment:?} was painted as table content \
            :\n{out:?}"
        );
    }
}

/// **The control.** Removing the alignment row must not remove the table.
#[test]
fn test_a_table_still_paints_its_cells() {
    let out = text_of(TABLE);
    for cell in ["Name", "Price", "Apple"] {
        assert!(out.contains(cell), "cell {cell:?} is missing:\n{out:?}");
    }
    assert!(
        !out.contains('|') && !out.contains("---") && !out.contains(":--"),
        "table syntax was painted as page text:\n{out:?}"
    );
}
