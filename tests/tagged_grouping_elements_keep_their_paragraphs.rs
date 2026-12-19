//! The structure decides a paragraph boundary only where it says something
//! about one (ISO 32000-1:2008 §14.8.5.4):
//!
//! * content directly in a grouping element (`Sect`, `Div`, a `NonStruct`) is
//!   not inline content of a paragraph: two such runs a paragraph apart stay
//!   two paragraphs;
//! * `Placement` is not inherited (Table 343): the label and body of an item
//!   in a list placed as a block are one line, as in any list;
//! * a quotation of several runs is one `<q>`, and a quotation whose marks are
//!   drawn gets none;
//! * a text decoration does not reach nested block-level elements (Table 344:
//!   it "shall not apply to nested BLSEs").

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

fn opts() -> ConversionOptions {
    ConversionOptions::default()
}

/// A `Sect` holding two `NonStruct` elements, each one line of text, a
/// paragraph apart.
fn sect_of_nonstruct() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /NonStruct <</MCID 0>> BDC 1 0 0 1 72 700 Tm (The first paragraph ends here.) Tj EMC\n\
            /NonStruct <</MCID 1>> BDC 1 0 0 1 72 640 Tm (The second paragraph starts.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /Sect /P 8 0 R /K [10 0 R 11 0 R] >>".into()),
            (10, "<< /Type /StructElem /S /NonStruct /P 9 0 R /Pg 3 0 R /K 0 >>".into()),
            (11, "<< /Type /StructElem /S /NonStruct /P 9 0 R /Pg 3 0 R /K 1 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_two_runs_a_paragraph_apart_in_a_section_stay_two_paragraphs() {
    let doc = PdfDocument::from_bytes(sect_of_nonstruct()).unwrap();
    let html = doc.to_html(0, &opts()).unwrap();
    assert!(
        html.contains("<p>The first paragraph ends here.</p>")
            && html.contains("<p>The second paragraph starts.</p>"),
        "{html}"
    );
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(md.contains("ends here.\n\nThe second"), "{md:?}");
}

/// A list declared `/Placement /Block` whose one item has its label and body
/// on one baseline.
fn placed_list() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /Lbl <</MCID 0>> BDC 1 0 0 1 72 700 Tm (1.) Tj EMC\n\
            /LBody <</MCID 1>> BDC 1 0 0 1 90 700 Tm (First item) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (
                9,
                "<< /Type /StructElem /S /L /P 8 0 R /K [10 0 R] \
                 /A << /O /Layout /Placement /Block >> >>"
                    .into(),
            ),
            (10, "<< /Type /StructElem /S /LI /P 9 0 R /K [11 0 R 12 0 R] >>".into()),
            (11, "<< /Type /StructElem /S /Lbl /P 10 0 R /Pg 3 0 R /K 0 >>".into()),
            (12, "<< /Type /StructElem /S /LBody /P 10 0 R /Pg 3 0 R /K 1 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_placed_list_keeps_its_items_label_with_its_body() {
    let doc = PdfDocument::from_bytes(placed_list()).unwrap();
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(md.contains("First item"), "{md:?}");
    assert!(!md.contains("1.\n\nFirst item"), "{md:?}");
    let html = doc.to_html(0, &opts()).unwrap();
    assert!(!html.contains("<p>First item</p>"), "{html}");
}

/// A paragraph with a Quote of two runs (the second in a separate show), then
/// a paragraph with a Quote whose text carries its own quotation marks.
fn quotes() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (She said) Tj EMC\n\
            /Span <</MCID 1>> BDC 1 0 0 1 130 700 Tm (come in) Tj EMC\n\
            /Span <</MCID 2>> BDC 1 0 0 1 178 700 Tm (and sit) Tj EMC\n\
            /P <</MCID 3>> BDC 1 0 0 1 72 640 Tm (He wrote) Tj EMC\n\
            /Span <</MCID 4>> BDC 1 0 0 1 130 640 Tm (\"no more\") Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 11 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K [0 10 0 R] >>".into()),
            (10, "<< /Type /StructElem /S /Quote /P 9 0 R /Pg 3 0 R /K [1 2] >>".into()),
            (11, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K [3 12 0 R] >>".into()),
            (12, "<< /Type /StructElem /S /Quote /P 11 0 R /Pg 3 0 R /K 4 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_quotation_of_two_runs_is_one_q_and_drawn_marks_get_none() {
    let html = PdfDocument::from_bytes(quotes())
        .unwrap()
        .to_html(0, &opts())
        .unwrap();
    assert!(html.contains("She said <q>come in and sit</q>"), "{html}");
    assert!(
        html.contains("He wrote &quot;no more&quot;") && !html.contains("<q>&quot;no"),
        "{html}"
    );
}

/// A `Div` declared underlined, holding a paragraph.
fn underlined_div() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (A plain paragraph.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (
                9,
                "<< /Type /StructElem /S /Div /P 8 0 R /K [10 0 R] \
                 /A << /O /Layout /TextDecorationType /Underline >> >>"
                    .into(),
            ),
            (10, "<< /Type /StructElem /S /P /P 9 0 R /Pg 3 0 R /K 0 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_decoration_does_not_reach_a_nested_paragraph() {
    let html = PdfDocument::from_bytes(underlined_div())
        .unwrap()
        .to_html(0, &opts())
        .unwrap();
    assert!(html.contains("<p>A plain paragraph.</p>"), "{html}");
}

/// One marked-content sequence drawing two columns side by side, in a `Part`
/// (a producer may mark a whole page as one sequence).
fn one_sequence_two_columns() -> Vec<u8> {
    // A front-matter page: an address block, a label, then three columns of
    // names and places a little over eight ems apart, set line by line across
    // the page, some lines indented.
    let mut content = String::from("BT /F1 9 Tf\n/Part <</MCID 0>> BDC\n");
    for (i, line) in [
        "Some Author",
        "Assistant Director",
        "Research Office",
        "Some Town",
    ]
    .iter()
    .enumerate()
    {
        content.push_str(&format!("1 0 0 1 44.2 {} Tm ({line}) Tj\n", 620 - 10 * i));
    }
    content.push_str("1 0 0 1 44.2 539.9 Tm (Series Editors) Tj\n");
    let rows: [[(f32, &str); 3]; 6] = [
        [
            (44.2, "Left column first"),
            (175.5, "Middle column first"),
            (306.8, "Right column first"),
        ],
        [
            (44.2, "Left second line"),
            (175.5, "Middle second line"),
            (306.8, "Right second line"),
        ],
        [
            (53.1, "left third"),
            (184.4, "middle third"),
            (315.7, "right third"),
        ],
        [
            (53.1, "left fourth"),
            (175.5, "Middle fourth"),
            (306.8, "Right fourth"),
        ],
        [
            (44.2, "Left fifth line"),
            (175.5, "Middle fifth"),
            (306.8, "Right fifth"),
        ],
        [
            (53.1, "left sixth"),
            (175.5, "Middle sixth"),
            (306.8, "Right sixth"),
        ],
    ];
    for (i, row) in rows.iter().enumerate() {
        let y = 529.9 - 9.95 * i as f32;
        for (x, text) in row {
            content.push_str(&format!("1 0 0 1 {x} {y:.1} Tm ({text}) Tj\n"));
        }
    }
    content.push_str("EMC\nET\n");
    build(&Doc {
        content: &content,
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /Part /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_columns_inside_one_marked_sequence_stay_apart() {
    let doc = PdfDocument::from_bytes(one_sequence_two_columns()).unwrap();
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(!md.contains("Left column first Middle column first"), "{md:?}");
}

/// One paragraph element holding two links, each set on a line of its own a
/// paragraph's distance apart, as a contents page exported as links in one
/// paragraph: the structure says nothing of the break between two inline
/// elements, and the geometry keeps the entries apart.
fn links_in_one_paragraph() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /Link <</MCID 0>> BDC 1 0 0 1 72 700 Tm (First entry of the list 7) Tj EMC\n\
            /Link <</MCID 1>> BDC 1 0 0 1 72 660 Tm (Second entry of the list 9) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K [10 0 R 11 0 R] >>".into()),
            (10, "<< /Type /StructElem /S /Link /P 9 0 R /Pg 3 0 R /K 0 >>".into()),
            (11, "<< /Type /StructElem /S /Link /P 9 0 R /Pg 3 0 R /K 1 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_two_links_each_on_a_line_of_their_own_keep_the_geometry() {
    let md = PdfDocument::from_bytes(links_in_one_paragraph())
        .unwrap()
        .to_markdown(0, &opts())
        .unwrap();
    assert!(!md.contains("list 7 Second"), "{md:?}");
}
