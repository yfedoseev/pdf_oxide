//! Standard structure types that set content apart (block quotation, caption,
//! table of contents, private, formula) reach Markdown, HTML and text as the
//! role they are, whatever the geometry says.

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

fn opts() -> ConversionOptions {
    ConversionOptions::default()
}

/// Body text, then a quotation, then body text again.
fn page_with_block_quote() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Intro paragraph of the page.) Tj EMC\n\
            /P <</MCID 1>> BDC 1 0 0 1 108 700 Tm (A quoted sentence of some length.) Tj EMC\n\
            /P <</MCID 2>> BDC 1 0 0 1 72 660 Tm (Closing paragraph of the page.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (
                8,
                "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R 12 0 R] >>".into(),
            ),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (10, "<< /Type /StructElem /S /BlockQuote /P 8 0 R /K [11 0 R] >>".into()),
            (11, "<< /Type /StructElem /S /P /P 10 0 R /Pg 3 0 R /K 1 >>".into()),
            (12, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 2 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn block_quote_is_a_markdown_block_quote() {
    let doc = PdfDocument::from_bytes(page_with_block_quote()).unwrap();
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(md.contains("> A quoted sentence of some length."), "{md:?}");
    assert!(!md.contains("> Intro") && !md.contains("> Closing"), "{md:?}");
    let quote = md.find("> A quoted").unwrap();
    assert!(
        md.find("Intro").unwrap() < quote && quote < md.find("Closing").unwrap(),
        "{md:?}"
    );
}

#[test]
fn block_quote_is_an_html_blockquote() {
    let doc = PdfDocument::from_bytes(page_with_block_quote()).unwrap();
    let html = doc.to_html(0, &opts()).unwrap();
    let open = html.find("<blockquote>").expect("blockquote element");
    let close = html.find("</blockquote>").expect("closed");
    let inner = &html[open..close];
    assert!(inner.contains("A quoted sentence"), "{html:?}");
    assert!(!inner.contains("Intro") && !inner.contains("Closing"), "{html:?}");
}

/// Three body lines in 10 pt and a caption set in 22 pt: by size alone the
/// caption is the page's heading.
fn page_with_large_caption() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 10 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (First body paragraph of ordinary text.) Tj EMC\n\
            /P <</MCID 1>> BDC 1 0 0 1 72 700 Tm (Second body paragraph of ordinary text.) Tj EMC\n\
            /Caption <</MCID 2>> BDC /F1 22 Tf 1 0 0 1 72 650 Tm (Figure 1 Sales by region) Tj /F1 10 Tf EMC\n\
            /P <</MCID 3>> BDC 1 0 0 1 72 600 Tm (Third body paragraph of ordinary text.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R 11 0 R 12 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (10, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 1 >>".into()),
            (11, "<< /Type /StructElem /S /Caption /P 8 0 R /Pg 3 0 R /K 2 >>".into()),
            (12, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 3 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn large_caption_is_not_a_markdown_heading() {
    let doc = PdfDocument::from_bytes(page_with_large_caption()).unwrap();
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(md.contains("Figure 1 Sales by region"), "{md:?}");
    assert!(!md.contains("# Figure 1"), "a caption is not a heading: {md:?}");
}

#[test]
fn large_caption_is_not_an_html_heading() {
    let doc = PdfDocument::from_bytes(page_with_large_caption()).unwrap();
    let html = doc.to_html(0, &opts()).unwrap();
    assert!(html.contains("Figure 1 Sales by region"), "{html:?}");
    assert!(!html.contains("<h1>Figure 1") && !html.contains("<h2>Figure 1"), "{html:?}");
}

/// A table of contents set in a large face, with two entries.
fn page_with_table_of_contents() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 10 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Opening remarks on the subject.) Tj EMC\n\
            /TOCI <</MCID 1>> BDC /F1 20 Tf 1 0 0 1 72 700 Tm (Chapter One 1) Tj /F1 10 Tf EMC\n\
            /TOCI <</MCID 2>> BDC /F1 20 Tf 1 0 0 1 72 660 Tm (Chapter Two 9) Tj /F1 10 Tf EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (10, "<< /Type /StructElem /S /TOC /P 8 0 R /K [11 0 R 12 0 R] >>".into()),
            (11, "<< /Type /StructElem /S /TOCI /P 10 0 R /Pg 3 0 R /K 1 >>".into()),
            (12, "<< /Type /StructElem /S /TOCI /P 10 0 R /Pg 3 0 R /K 2 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn table_of_contents_entries_are_a_markdown_list_not_headings() {
    let doc = PdfDocument::from_bytes(page_with_table_of_contents()).unwrap();
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(md.contains("- Chapter One 1"), "{md:?}");
    assert!(md.contains("- Chapter Two 9"), "{md:?}");
    assert!(!md.contains('#'), "contents entries are not headings: {md:?}");
}

#[test]
fn table_of_contents_entries_are_not_html_headings() {
    let doc = PdfDocument::from_bytes(page_with_table_of_contents()).unwrap();
    let html = doc.to_html(0, &opts()).unwrap();
    assert!(html.contains("Chapter One 1") && html.contains("Chapter Two 9"), "{html:?}");
    assert!(!html.contains("<h1>") && !html.contains("<h2>"), "{html:?}");
    assert!(html.contains("<li>Chapter One 1</li>"), "{html:?}");
}

/// A private element between two paragraphs.
fn page_with_private_element() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Visible before.) Tj EMC\n\
            /Span <</MCID 1>> BDC 1 0 0 1 72 700 Tm (SECRET) Tj EMC\n\
            /P <</MCID 2>> BDC 1 0 0 1 72 660 Tm (Visible after.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (
                8,
                "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R 12 0 R] >>".into(),
            ),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (10, "<< /Type /StructElem /S /Private /P 8 0 R /K [11 0 R] >>".into()),
            (11, "<< /Type /StructElem /S /Span /P 10 0 R /Pg 3 0 R /K 1 >>".into()),
            (12, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 2 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_private_element_and_its_descendants_are_not_exported() {
    // Table 333: "Neither the Private element nor any of its descendants shall
    // be interpreted or exported to other document formats" (unlike NonStruct,
    // whose descendants are processed normally). The run is left out of every
    // surface, and the extraction says so.
    let doc = PdfDocument::from_bytes(page_with_private_element()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let md = doc.to_markdown(0, &opts()).unwrap();
    let html = doc.to_html(0, &opts()).unwrap();
    for (what, out) in [("text", &text), ("markdown", &md), ("html", &html)] {
        assert!(
            out.contains("Visible before.") && out.contains("Visible after."),
            "{what}: {out:?}"
        );
        assert!(!out.contains("SECRET"), "{what} exported private content: {out:?}");
    }
    assert!(
        doc.structured_warnings()
            .iter()
            .any(|w| w.message.contains("Private")),
        "the left-out content is reported"
    );
}

/// A formula whose painted glyphs are a linearised form; its `/Alt` is the
/// reading.
fn page_with_formula() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Energy is) Tj EMC\n\
            /Formula <</MCID 1>> BDC 1 0 0 1 72 700 Tm (E mc 2) Tj EMC\n\
            /P <</MCID 2>> BDC 1 0 0 1 72 660 Tm (in all frames.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (
                8,
                "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R 11 0 R] >>".into(),
            ),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (
                10,
                "<< /Type /StructElem /S /Formula /P 8 0 R /Pg 3 0 R /K 1 \
                 /Alt (E equals m c squared) >>"
                    .into(),
            ),
            (11, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 2 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn formula_keeps_its_extracted_text_and_exposes_the_alternate_description() {
    // /Alt describes the formula for assistive technology; only /ActualText
    // replaces extracted text.
    let doc = PdfDocument::from_bytes(page_with_formula()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let md = doc.to_markdown(0, &opts()).unwrap();
    let html = doc.to_html(0, &opts()).unwrap();
    for (what, out) in [("text", &text), ("markdown", &md), ("html", &html)] {
        assert!(out.contains("E mc 2"), "{what}: {out:?}");
        assert!(!out.contains("E equals m c squared"), "{what} replaced text by /Alt: {out:?}");
    }
    let tree = doc.structure_tree().unwrap().unwrap();
    fn find(e: &pdf_oxide::structure::StructElem) -> Option<String> {
        if e.struct_type == pdf_oxide::structure::StructType::Formula {
            return e.alt_text.clone();
        }
        e.children.iter().find_map(|c| match c {
            pdf_oxide::structure::StructChild::StructElem(k) => find(k),
            _ => None,
        })
    }
    assert_eq!(
        tree.root_elements.iter().find_map(find).as_deref(),
        Some("E equals m c squared")
    );
}

#[test]
fn plain_tagged_paragraphs_are_not_split_into_containers() {
    // A page tagged with ordinary paragraphs only has no container to split.
    let pdf = build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (One paragraph.) Tj EMC\n\
            /P <</MCID 1>> BDC 1 0 0 1 72 700 Tm (Another paragraph.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (10, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 1 >>".into()),
        ],
        ..Doc::default()
    });
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(!md.contains('>') && !md.contains("- "), "{md:?}");
}

/// A paragraph with a reference to a note, and the note itself (with its
/// label) set mid-page in the body type: no superscript, no page-foot line.
fn page_with_a_note() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (A claim that needs a source) Tj EMC\n\
            /Reference <</MCID 1>> BDC 1 0 0 1 250 740 Tm (1) Tj EMC\n\
            /P <</MCID 2>> BDC 1 0 0 1 72 700 Tm (More body text follows here.) Tj EMC\n\
            /Lbl <</MCID 3>> BDC 1 0 0 1 72 660 Tm (1) Tj EMC\n\
            /P <</MCID 4>> BDC 1 0 0 1 84 660 Tm (The source of the claim.) Tj EMC\n\
            /P <</MCID 5>> BDC 1 0 0 1 72 620 Tm (Closing body paragraph.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (
                8,
                "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 11 0 R 12 0 R 15 0 R] >>"
                    .into(),
            ),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K [0 10 0 R] >>".into()),
            (10, "<< /Type /StructElem /S /Reference /P 9 0 R /Pg 3 0 R /K 1 >>".into()),
            (11, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 2 >>".into()),
            (12, "<< /Type /StructElem /S /Note /P 8 0 R /K [13 0 R 14 0 R] >>".into()),
            (13, "<< /Type /StructElem /S /Lbl /P 12 0 R /Pg 3 0 R /K 3 >>".into()),
            (14, "<< /Type /StructElem /S /P /P 12 0 R /Pg 3 0 R /K 4 >>".into()),
            (15, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 5 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_note_is_a_footnote_whatever_its_geometry() {
    // Table 338: a Note is a footnote or endnote, with its label (Lbl) as a
    // child, referred to from the body (Reference). It is a footnote in
    // Markdown and HTML although it has no superscript and stands mid-page.
    let doc = PdfDocument::from_bytes(page_with_a_note()).unwrap();
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(md.contains("A claim that needs a source[^1]"), "{md}");
    assert!(md.contains("[^1]: The source of the claim."), "{md}");
    assert!(
        md.find("Closing body paragraph.").unwrap() < md.find("[^1]: The source").unwrap(),
        "the note is not body text: {md}"
    );
    let html = doc.to_html(0, &opts()).unwrap();
    assert!(html.contains("href=\"#fn-1\""), "{html}");
    assert!(
        html.contains("id=\"fn-1\"") && html.contains("The source of the claim."),
        "{html}"
    );
}

/// A paragraph with an inline quotation.
fn page_with_an_inline_quote() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (She said ) Tj EMC\n\
            /Quote <</MCID 1>> BDC 1 0 0 1 130 740 Tm (it will rain) Tj EMC\n\
            /P <</MCID 2>> BDC 1 0 0 1 210 740 Tm ( and left.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K [0 10 0 R 2] >>".into()),
            (10, "<< /Type /StructElem /S /Quote /P 9 0 R /Pg 3 0 R /K 1 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_an_inline_quote_is_an_html_q_inside_its_paragraph() {
    // Table 338: a Quote is an inline quotation; HTML has <q> for it.
    let doc = PdfDocument::from_bytes(page_with_an_inline_quote()).unwrap();
    let html = doc.to_html(0, &opts()).unwrap();
    assert!(html.contains("<p>She said <q>it will rain</q> and left.</p>"), "{html}");
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(md.contains("She said it will rain and left."), "{md}");
}

/// A page whose foot is tagged as one `Note` holding every note of the page,
/// with no label and no `Reference` in the body: nothing can link to it, so it
/// stays in the flow where the page sets it, not a footnote definition with a
/// made-up label.
#[test]
fn test_a_note_no_reference_cites_stays_where_the_page_sets_it() {
    let pdf = build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Body text with a mark1 and another2.) Tj EMC\n\
            /P <</MCID 1>> BDC /F1 8 Tf 1 0 0 1 72 80 Tm (1 See the first source. 2 See the second source.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (10, "<< /Type /StructElem /S /Note /P 8 0 R /K [11 0 R] >>".into()),
            (11, "<< /Type /StructElem /S /P /P 10 0 R /Pg 3 0 R /K 1 >>".into()),
        ],
        ..Doc::default()
    });
    let md = PdfDocument::from_bytes(pdf)
        .unwrap()
        .to_markdown(0, &opts())
        .unwrap();
    assert!(md.contains("1 See the first source. 2 See the second source."), "{md}");
    assert!(!md.contains("[^1]: 1 See"), "{md}");
}

/// Reference matter set large (Table 338: an `Index`, a `BibEntry`) is body
/// text, not a section heading, whatever its type size.
#[test]
fn test_an_index_and_a_bibliography_entry_set_large_are_not_headings() {
    let pdf = build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Ordinary body text of the page sits here.) Tj EMC\n\
            /P <</MCID 1>> BDC 1 0 0 1 72 720 Tm (More body text in the same small size.) Tj EMC\n\
            /P <</MCID 2>> BDC /F1 24 Tf 1 0 0 1 72 660 Tm (Apples, 12) Tj EMC\n\
            /P <</MCID 3>> BDC /F1 24 Tf 1 0 0 1 72 600 Tm (Author A. A study, 1999) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R 11 0 R 13 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (10, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 1 >>".into()),
            (11, "<< /Type /StructElem /S /Index /P 8 0 R /K [12 0 R] >>".into()),
            (12, "<< /Type /StructElem /S /P /P 11 0 R /Pg 3 0 R /K 2 >>".into()),
            (13, "<< /Type /StructElem /S /BibEntry /P 8 0 R /Pg 3 0 R /K 3 >>".into()),
        ],
        ..Doc::default()
    });
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(md.contains("Apples, 12") && md.contains("Author A. A study, 1999"), "{md}");
    assert!(!md.lines().any(|l| l.starts_with('#')), "{md}");
    let html = doc.to_html(0, &opts()).unwrap();
    assert!(!html.contains("<h1") && !html.contains("<h2"), "{html}");
}
