//! A structure element's `/Lang` and `/WritingMode` reach HTML as `lang` and
//! `dir` on the block element that holds the text, where they differ from the
//! document's.

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

/// Three paragraphs ("Hello there.", "Guten Tag allerseits.", "Good day all.")
/// with the given `/Lang` or other entries on each, under a document element
/// with `document_attrs`.
fn page(catalog_extra: &str, entries: [&str; 3], document_attrs: &str) -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Hello there.) Tj EMC\n\
            /P <</MCID 1>> BDC 1 0 0 1 72 700 Tm (Guten Tag allerseits.) Tj EMC\n\
            /P <</MCID 2>> BDC 1 0 0 1 72 660 Tm (Good day all.) Tj EMC\n\
            ET\n",
        catalog_extra,
        root: "/K [8 0 R]",
        objects: vec![
            (
                8,
                format!(
                    "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R 11 0 R] \
                     {document_attrs} >>"
                ),
            ),
            (
                9,
                format!("<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 {} >>", entries[0]),
            ),
            (
                10,
                format!("<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 1 {} >>", entries[1]),
            ),
            (
                11,
                format!("<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 2 {} >>", entries[2]),
            ),
        ],
        ..Doc::default()
    })
}

fn html(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .to_html(0, &ConversionOptions::default())
        .unwrap()
}

#[test]
fn a_paragraph_in_another_language_than_the_documents_is_marked_on_its_block() {
    let out = html(page("/Lang (en)", ["", "/Lang (de)", ""], ""));
    assert!(out.contains("<p lang=\"de\">Guten Tag allerseits.</p>"), "{out:?}");
    assert!(
        out.contains("<p>Hello there.</p>") && out.contains("<p>Good day all.</p>"),
        "{out:?}"
    );
    assert!(!out.contains("<span"), "no run is wrapped: {out:?}");
}

#[test]
fn a_document_whose_elements_share_one_language_has_no_language_markup() {
    // No catalog language: every element states en-US, which is then the
    // document's language and needs no mark.
    let all = ["/Lang (en-US)", "/Lang (en-US)", "/Lang (en-US)"];
    let out = html(page("", all, ""));
    assert!(!out.contains("lang=") && !out.contains("<span"), "{out:?}");
    // The same with the language on the document element, inherited.
    let inherited = html(page("", ["", "", ""], "/Lang (en-US)"));
    assert!(!inherited.contains("lang="), "{inherited:?}");
    // And equal to the catalog's, in any case.
    let catalog = html(page("/Lang (EN-us)", all, ""));
    assert!(!catalog.contains("lang="), "{catalog:?}");
}

#[test]
fn without_a_catalog_language_the_dominant_element_language_is_the_baseline() {
    let out = html(page("", ["/Lang (en)", "/Lang (de)", "/Lang (en)"], ""));
    assert!(out.contains("<p lang=\"de\">Guten Tag allerseits.</p>"), "{out:?}");
    assert_eq!(out.matches("lang=").count(), 1, "{out:?}");
}

#[test]
fn a_regional_variant_is_a_different_language_tag() {
    let out = html(page("/Lang (es)", ["", "/Lang (es-ES)", ""], ""));
    assert!(out.contains("<p lang=\"es-ES\">"), "{out:?}");
}

#[test]
fn untagged_language_adds_nothing() {
    let out = html(page("/Lang (en)", ["", "", ""], ""));
    assert!(!out.contains("lang="), "{out:?}");
}

#[test]
fn a_right_to_left_block_is_marked_on_the_block() {
    let out = html(page("", ["", "/A << /O /Layout /WritingMode /RlTb >>", ""], ""));
    assert!(out.contains("<p dir=\"rtl\">Guten Tag allerseits.</p>"), "{out:?}");
    assert!(out.contains("<p>Hello there.</p>"), "{out:?}");
    assert!(!out.contains("<span"), "{out:?}");
}

#[test]
fn right_to_left_writing_mode_is_inherited_and_can_be_restated() {
    let out = html(page("", ["", "", ""], "/A << /O /Layout /WritingMode /RlTb >>"));
    assert_eq!(out.matches("dir=\"rtl\"").count(), 3, "{out:?}");
    let reset = html(page(
        "",
        ["", "/A << /O /Layout /WritingMode /LrTb >>", ""],
        "/A << /O /Layout /WritingMode /RlTb >>",
    ));
    assert!(reset.contains("<p dir=\"rtl\">Hello there.</p>"), "{reset:?}");
    assert!(reset.contains("<p>Guten Tag allerseits.</p>"), "a child can restate: {reset:?}");
}

#[test]
fn element_language_without_a_document_language_and_no_majority_is_still_marked() {
    // A single stated language is the document's own; a second one is marked.
    let out = html(page("", ["/Lang (en)", "/Lang (en)", "/Lang (fr)"], ""));
    assert!(out.contains("<p lang=\"fr\">Good day all.</p>"), "{out:?}");
}

#[test]
fn elements_that_all_differ_from_the_catalog_language_set_the_baseline() {
    // A producer that writes the catalog language as en-US and every element
    // as en-GB means en-GB for the text; no block needs a mark.
    let all = ["/Lang (en-GB)", "/Lang (en-GB)", "/Lang (en-GB)"];
    let out = html(page("/Lang (en-US)", all, ""));
    assert!(!out.contains("lang="), "{out:?}");
}

/// Body paragraphs at 10 pt and one at 22 pt, which by size is a heading.
fn headed_page(catalog_extra: &str, heading_attrs: &str, body_attrs: &str) -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 10 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (First body paragraph of ordinary text.) Tj EMC\n\
            /P <</MCID 1>> BDC 1 0 0 1 72 720 Tm (Second body paragraph of ordinary text.) Tj EMC\n\
            /P <</MCID 2>> BDC /F1 22 Tf 1 0 0 1 72 680 Tm (Home Loan Rates) Tj /F1 10 Tf EMC\n\
            /P <</MCID 3>> BDC 1 0 0 1 72 640 Tm (Third body paragraph of ordinary text.) Tj EMC\n\
            ET\n",
        catalog_extra,
        root: "/K [8 0 R]",
        objects: vec![
            (
                8,
                "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R 11 0 R 12 0 R] >>"
                    .into(),
            ),
            (9, format!("<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 {body_attrs} >>")),
            (
                10,
                format!("<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 1 {body_attrs} >>"),
            ),
            (
                11,
                format!("<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 2 {heading_attrs} >>"),
            ),
            (
                12,
                format!("<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 3 {body_attrs} >>"),
            ),
        ],
        ..Doc::default()
    })
}

#[test]
fn a_heading_keeps_being_a_heading_whatever_language_marks_it() {
    // Same language everywhere, no catalog language: no mark, heading kept.
    let same = html(headed_page("", "/Lang (en-GB)", "/Lang (en-GB)"));
    assert!(
        same.contains("<h1>Home Loan Rates</h1>") || same.contains("<h2>Home Loan Rates</h2>"),
        "{same:?}"
    );
    assert!(!same.contains("lang="), "{same:?}");
    // A heading in another language is still a heading, marked on the heading.
    let other = html(headed_page("/Lang (en)", "/Lang (de)", ""));
    assert!(
        other.contains("<h1 lang=\"de\">Home Loan Rates</h1>")
            || other.contains("<h2 lang=\"de\">Home Loan Rates</h2>"),
        "{other:?}"
    );
}
