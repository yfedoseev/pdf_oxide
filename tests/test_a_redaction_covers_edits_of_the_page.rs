//! An open editor keeps what it edits beside the file it was opened on. A
//! redaction (ISO 32000-1:2008 §12.5.6.23) has to hold for both: for what an
//! edit copied from the page before it, for what is read after it, and for
//! what is edited then.

mod common;

use common::one_page;
use pdf_oxide::api::Pdf;
use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::elements::{ContentElement, FontSpec, TextContent, TextStyle};
use pdf_oxide::geometry::Rect;
use pdf_oxide::layout::Color;
use pdf_oxide::redaction::RedactionOptions;

/// Over `SECRET ` at the start of the line.
const SECRET: [f32; 4] = [18.0, 645.0, 69.0, 665.0];
const LINE: &str = "BT /F1 12 Tf 20 700 Td (Heading) Tj 0 -50 Td (SECRET name of DRAFT) Tj ET";

const REFUSED: &str = "Invalid operation: content edited or added in this session on page 0 \
                       reaches a region to be redacted, which removes only what the page had \
                       when it was opened; save the document, open it again and redact that";

fn editor() -> DocumentEditor {
    DocumentEditor::from_bytes(one_page(LINE)).expect("open")
}

fn redact(editor: &mut DocumentEditor, region: [f32; 4]) -> pdf_oxide::Result<usize> {
    editor.add_redaction(0, region, None)?;
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .map(|report| report.glyphs_removed)
}

fn replace(editor: &mut DocumentEditor, from: &str, to: &str) -> pdf_oxide::Result<()> {
    editor.edit_page(0, |page| {
        for line in page.find_text_containing(from) {
            page.set_text(line.id(), line.text().replace(from, to))?;
        }
        Ok(())
    })
}

fn saved_text(editor: &mut DocumentEditor) -> String {
    let saved = editor.save_to_bytes().expect("save");
    PdfDocument::from_bytes(saved)
        .expect("reopen")
        .extract_text(0)
        .expect("text")
}

fn label(editor: &mut DocumentEditor, text: &str) {
    let font = FontSpec {
        name: "Helvetica".to_string(),
        size: 12.0,
    };
    let text =
        TextContent::new(text, Rect::new(20.0, 650.0, 40.0, 12.0), font, TextStyle::default());
    editor
        .edit_page(0, |page| {
            page.add_text(text);
            Ok(())
        })
        .expect("add");
}

#[test]
fn test_a_region_over_text_copied_by_an_edit_is_refused() {
    let mut editor = editor();
    replace(&mut editor, "DRAFT", "FINAL").expect("edit");
    let refused = redact(&mut editor, SECRET).expect_err("refused");
    assert_eq!(refused.to_string(), REFUSED);
    // Applying on save is no way around it.
    editor.apply_page_redactions(0).expect("mark");
    assert_eq!(editor.save_to_bytes().expect_err("refused").to_string(), REFUSED);
}

/// The region was asked for first and is not applied when the line is edited.
#[test]
fn test_an_edit_of_text_under_a_waiting_region_is_refused() {
    let mut editor = editor();
    editor.add_redaction(0, SECRET, None).expect("queue");
    let refused = replace(&mut editor, "DRAFT", "FINAL").expect_err("refused");
    assert_eq!(refused.to_string(), REFUSED);
    // Nothing of the edit is left: the redaction can go on.
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("redact");
    assert_eq!(saved_text(&mut editor), "Heading\n\n\nname of DRAFT");
}

#[test]
fn test_text_edited_away_from_the_region_stays_edited() {
    let mut editor = editor();
    replace(&mut editor, "Heading", "Title").expect("edit");
    assert_eq!(redact(&mut editor, SECRET).expect("redact"), 7);
    assert_eq!(saved_text(&mut editor), "Title\n\n\nname of DRAFT");
}

#[test]
fn test_a_label_is_kept_over_a_region_and_refused_under_it() {
    let mut first = editor();
    redact(&mut first, SECRET).expect("redact");
    label(&mut first, "[cut]");
    assert_eq!(saved_text(&mut first), "Heading\n\n\n[cut] name of DRAFT");

    let mut waiting = editor();
    waiting.add_redaction(0, SECRET, None).expect("queue");
    label(&mut waiting, "[cut]");
    waiting
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("redact");
    assert_eq!(saved_text(&mut waiting), "Heading\n\n\n[cut] name of DRAFT");

    let mut under = editor();
    label(&mut under, "typed by mistake");
    assert_eq!(redact(&mut under, SECRET).expect_err("refused").to_string(), REFUSED);
}

/// Only the colour is changed: the text is the page's as it is now.
#[test]
fn test_a_line_edited_after_its_redaction_is_what_was_left_of_it() {
    let mut editor = editor();
    redact(&mut editor, SECRET).expect("redact");
    editor
        .edit_page(0, |page| {
            for line in page.find_text_containing("DRAFT") {
                page.modify_text(line.id(), |text| text.style.color = Color::new(1.0, 0.0, 0.0))?;
            }
            Ok(())
        })
        .expect("edit");
    assert_eq!(saved_text(&mut editor), "Heading\n\n\nname of DRAFT");

    // In place, on what the redaction left.
    let mut editor = self::editor();
    redact(&mut editor, SECRET).expect("redact");
    editor
        .modify_structure(0, |structure| {
            for child in &mut structure.children {
                if let ContentElement::Text(text) = child {
                    text.text = text.text.replace("DRAFT", "FINAL");
                }
            }
            Ok(())
        })
        .expect("edit in place");
    assert_eq!(saved_text(&mut editor), "Heading\n\n\nname of FINAL");
}

#[test]
fn test_a_page_read_before_the_redaction_is_not_saved_after_it() {
    let mut editor = editor();
    let mut page = editor.get_page(0).expect("page");
    redact(&mut editor, SECRET).expect("redact");
    let line = page.find_text_containing("DRAFT").remove(0);
    page.set_text(line.id(), line.text().replace("DRAFT", "FINAL"))
        .expect("set");
    assert_eq!(
        editor.save_page(page).expect_err("refused").to_string(),
        "Invalid operation: page 0 was redacted after it was read for this edit, which may hold \
         what the redaction removed; read the page again and edit that"
    );
    assert_eq!(saved_text(&mut editor), "Heading\n\n\nname of DRAFT");
}

/// A page that was read before a redaction holds what it removed also when the page was
/// saved once before it, and then again.
#[test]
fn test_a_page_saved_before_the_redaction_is_not_saved_again_after_it() {
    const REFUSED: &str = "Invalid operation: page 0 was redacted after it was read for this \
                           edit, which may hold what the redaction removed; read the page again \
                           and edit that";
    for adds_text in [false, true] {
        let mut editor = editor();
        let mut page = editor.get_page(0).expect("page");
        let line = page.find_text_containing("Heading").remove(0);
        if adds_text {
            page.add_text(TextContent {
                text: "added".to_string(),
                bbox: Rect::new(20.0, 20.0, 60.0, 12.0),
                ..Default::default()
            });
        } else {
            page.set_text(line.id(), "Headline").expect("set");
        }
        editor.save_page(page.clone()).expect("first save");
        redact(&mut editor, SECRET).expect("redact");
        let after = match adds_text {
            true => "Heading\n\n\nname of DRAFT\n\n\nadded",
            false => "Headline\n\n\nname of DRAFT",
        };
        assert_eq!(saved_text(&mut editor), after);
        assert_eq!(
            editor.save_page(page).expect_err("refused").to_string(),
            REFUSED,
            "adds text: {adds_text}"
        );
        assert_eq!(saved_text(&mut editor), after);
    }
}

#[test]
fn test_a_line_edited_twice_is_written_once() {
    let mut editor = editor();
    replace(&mut editor, "DRAFT", "FINAL").expect("first");
    replace(&mut editor, "FINAL", "LAST").expect("second");
    assert_eq!(saved_text(&mut editor), "Heading\n\n\nSECRET name of LAST");

    let mut page = editor.get_page(0).expect("page");
    let line = page.find_text_containing("Heading").remove(0);
    page.set_text(line.id(), "One").expect("set");
    page.set_text(line.id(), "Two").expect("set");
    editor.save_page(page).expect("save page");
    assert_eq!(saved_text(&mut editor), "Two\n\n\nSECRET name of LAST");
}

#[test]
fn test_a_line_edited_and_then_removed_is_gone() {
    let mut editor = editor();
    editor
        .edit_page(0, |page| {
            let line = page.find_text_containing("DRAFT").remove(0);
            page.set_text(line.id(), "SECRET")?;
            assert!(page.remove_element(line.id()));
            Ok(())
        })
        .expect("edit");
    assert_eq!(saved_text(&mut editor), "Heading");
}

#[test]
fn test_what_an_open_document_reads_is_what_it_saves() {
    let mut pdf = Pdf::from_bytes(one_page(LINE)).expect("open");
    assert_eq!(pdf.to_text(0).expect("text"), "Heading\n\n\nSECRET name of DRAFT");
    redact(pdf.editor().expect("editor"), SECRET).expect("redact");
    let left = "Heading\n\n\nname of DRAFT";
    assert_eq!(pdf.to_text(0).expect("text"), left);
    assert_eq!(pdf.to_markdown(0).expect("markdown"), "Heading\n\nname of DRAFT\n");
    assert!(pdf.search("SECRET").expect("search").is_empty());
    let chars: String = pdf
        .extract_chars(0)
        .expect("chars")
        .iter()
        .map(|c| c.char)
        .collect();
    assert_eq!(chars.replace(' ', ""), "HeadingnameofDRAFT");
    let saved = pdf.save_to_bytes().expect("save");
    assert_eq!(
        PdfDocument::from_bytes(saved)
            .expect("reopen")
            .extract_text(0)
            .expect("text"),
        left
    );
    assert_eq!(pdf.to_text(0).expect("text after the save"), left);
}

/// A region found by searching is counted in the pages as they are now.
#[test]
fn test_a_hit_after_a_page_was_removed_is_on_its_page() {
    let mut pages =
        DocumentEditor::from_bytes(one_page("BT /F1 12 Tf 20 700 Td (Cover) Tj ET")).expect("open");
    for content in [LINE, "BT /F1 12 Tf 20 650 Td (Last page) Tj ET"] {
        pages.merge_from_bytes(&one_page(content)).expect("merge");
    }
    let mut pdf = Pdf::from_bytes(pages.save_to_bytes().expect("save")).expect("open");
    pdf.editor()
        .expect("editor")
        .remove_page(0)
        .expect("remove");
    let hits = pdf.search("SECRET").expect("search");
    assert_eq!(hits.iter().map(|hit| hit.page).collect::<Vec<_>>(), [0]);
    let b = hits[0].bbox;
    redact(pdf.editor().expect("editor"), [b.x, b.y, b.x + b.width, b.y + b.height])
        .expect("redact");
    assert_eq!(pdf.to_text(0).expect("text"), "Heading\n\n\nname of DRAFT");
    assert_eq!(pdf.to_text(1).expect("text"), "Last page");
}

/// A character the font has no code for is written as another one (ISO
/// 32000-1:2008 Annex D.2), so the text read back is not the text that was set.
#[test]
fn test_text_an_edit_put_there_can_be_removed_however_it_is_written() {
    for text in [
        "Ω account 1234",
        "\u{1D400}ccount 1234",
        "two\u{ad}fold\taccount",
    ] {
        for remove in [true, false] {
            let mut editor = editor();
            editor
                .edit_page(0, |page| {
                    let line = page.find_text_containing("DRAFT").remove(0);
                    page.set_text(line.id(), text)
                })
                .expect("put it there");
            editor
                .edit_page(0, |page| {
                    for line in page.find_text_containing("ccount") {
                        if remove {
                            assert!(page.remove_element(line.id()));
                        } else {
                            page.set_text(line.id(), "")?;
                        }
                    }
                    Ok(())
                })
                .expect("take it away");
            assert_eq!(saved_text(&mut editor), "Heading", "{text}, removed: {remove}");
        }
    }
}

/// A page read before the line was edited still has the old line.
#[test]
fn test_a_page_read_before_another_edit_of_its_text_is_not_saved_over_it() {
    for (line, new) in [("DRAFT", "SECRET name of FINAL"), ("Heading", "Title")] {
        for remove in [true, false] {
            let mut editor = editor();
            let mut page = editor.get_page(0).expect("page");
            editor
                .edit_page(0, |page| {
                    let line = page.find_text_containing(line).remove(0);
                    page.set_text(line.id(), new)
                })
                .expect("edit");
            let expected = saved_text(&mut editor);

            let old = page.find_text_containing(line).remove(0);
            if remove {
                assert!(page.remove_element(old.id()));
            } else {
                page.set_text(old.id(), "other").expect("set");
            }
            assert_eq!(
                editor.save_page(page).expect_err("refused").to_string(),
                "Invalid operation: what is to be changed on page 0 is not all of the text that \
                 an earlier edit in this session put there; read the page again and change all \
                 of that text, or save the document and open it again"
            );
            assert_eq!(saved_text(&mut editor), expected, "{line}, removed: {remove}");
        }
    }
}

/// A page listed twice in the page tree is one page in two places.
#[test]
fn test_an_edit_of_a_page_listed_twice_is_made_in_both_places() {
    let listed = |pdf: Vec<u8>, from: &str, to: &str| {
        let at = pdf
            .windows(from.len())
            .position(|w| w == from.as_bytes())
            .expect("the page list");
        [&pdf[..at], to.as_bytes(), &pdf[at + from.len()..]].concat()
    };
    let pdf = one_page(LINE);
    let pdf = listed(pdf, "/Kids [3 0 R] /Count 1", "/Kids [3 0 R 3 0 R] /Count 2");
    let mut editor = DocumentEditor::from_bytes(pdf).expect("open");
    replace(&mut editor, "DRAFT", "FINAL").expect("edit");
    replace(&mut editor, "FINAL", "LAST").expect("edit again");
    let saved = PdfDocument::from_bytes(editor.save_to_bytes().expect("save")).expect("reopen");
    let texts: Vec<String> = (0..2)
        .map(|page| saved.extract_text(page).expect("text"))
        .collect();
    assert_eq!(texts, ["Heading\n\n\nSECRET name of LAST"; 2]);
}

/// The edited document is read the way the caller had the document read.
#[test]
fn test_an_edited_document_is_read_with_the_same_options() {
    use pdf_oxide::page_read_options::{ClippedText, PageReadOptions};
    let content = "q 0 0 10 10 re W n BT /F1 12 Tf 20 600 Td (clipped) Tj ET Q \
                   BT /F1 12 Tf 20 700 Td (Heading) Tj 0 -50 Td (DRAFT) Tj ET";
    let text = |pdf: &mut Pdf| pdf.to_text(0).expect("text");
    let mut pdf = Pdf::from_bytes(one_page(content)).expect("open");
    replace(pdf.editor().expect("editor"), "DRAFT", "FINAL").expect("edit");
    assert_eq!(text(&mut pdf), "Heading\n\n\nFINAL");
    let keep = PageReadOptions::default().with_clipped_text(ClippedText::Keep);
    let editor = pdf.editor().expect("editor");
    editor.source_mut().set_page_read_options(keep);
    assert_eq!(text(&mut pdf), "Heading\n\n\nFINAL\n\n\nclipped");
}

/// Two rows of a column, 14 points apart in 12-point text: the box of a line
/// reaches over the one below it.
const ROWS: &str = "BT /F1 12 Tf 20 700 Td (5) Tj 0 -14 Td (10) Tj 0 -14 Td (last) Tj ET";

/// An edit of one row leaves the earlier edit of the row above or below as it was,
/// also when the two read alike or one is a part of the other.
#[test]
fn test_rows_edited_one_after_the_other_are_all_kept() {
    for (first, second) in [("10", "12"), ("100", "12"), ("1", "10 or 11")] {
        for upper_first in [true, false] {
            let mut editor = DocumentEditor::from_bytes(one_page(ROWS)).expect("open");
            let upper = (700.0, "5");
            let lower = (686.0, "10");
            let (one, other) = if upper_first {
                (upper, lower)
            } else {
                (lower, upper)
            };
            set_row(&mut editor, one, first);
            set_row(&mut editor, other, second);
            let rows = if upper_first {
                [first, second]
            } else {
                [second, first]
            };
            let text = saved_text(&mut editor);
            let words: Vec<&str> = text.split_whitespace().collect();
            assert_eq!(words.join(" "), format!("{} {} last", rows[0], rows[1]));
        }
    }
}

/// Sets the row at this height, which reads `from`, to `to`.
fn set_row(editor: &mut DocumentEditor, (height, from): (f32, &str), to: &str) {
    editor
        .edit_page(0, |page| {
            let rows = page.find_text_containing(from);
            let row = rows
                .iter()
                .find(|row| row.text() == from && (row.bbox().y - height).abs() < 5.0)
                .expect("the row");
            page.set_text(row.id(), to)
        })
        .expect("edit");
}

/// A mark that cannot be read may ask for a redaction: text under it would stay with no
/// word about it.
#[test]
fn test_a_mark_that_cannot_be_read_stops_the_redactions_of_its_page() {
    let marked = |entries: &str| {
        let mark = "<< /Type /Annot /Subtype /Redact /Rect [18 645 69 665] >>".to_string();
        common::sized_page(LINE, (612.0, 792.0), entries, "", &[mark])
    };
    let apply = |pdf: Vec<u8>| {
        let mut editor = DocumentEditor::from_bytes(pdf).expect("open");
        editor
            .apply_redactions_destructive(RedactionOptions::default())
            .map_err(|e| e.to_string())?;
        Ok::<_, String>(saved_text(&mut editor))
    };
    let redacted = "Heading\n\n\nname of DRAFT".to_string();
    assert_eq!(apply(marked("/Annots [6 0 R]")), Ok(redacted.clone()));
    // An object that is not in the file is null (§7.3.10).
    assert_eq!(apply(marked("/Annots [6 0 R 99 0 R]")), Ok(redacted));
    // One without a header, one that is no dictionary, and a list that is none.
    let mut headless = marked("/Annots [6 0 R]");
    common::make_unreadable(&mut headless, 6);
    let objects = |mark: &str, list: &str| {
        let extra = [mark, list].map(str::to_string);
        common::sized_page(LINE, (612.0, 792.0), "/Annots 7 0 R", "", &extra)
    };
    let broken = objects("<< /Type /Annot /Subtype /Redact /Rect [18 645 69 665] } >>", "[6 0 R]");
    let unlisted = objects("<< /Type /Annot /Subtype /Redact /Rect [18 645 69 665] >>", "[6 0 R }");
    for (damaged, what) in [
        (headless, "annotation 6 0 R"),
        (broken, "annotation 6 0 R"),
        (unlisted, "the list of annotations 7 0 R"),
    ] {
        let mut edited = DocumentEditor::from_bytes(damaged.clone()).expect("open");
        replace(&mut edited, "Heading", "Headline").expect("an edit needs no annotation");
        let refused = format!(
        "Invalid operation: {what} of page 0 cannot be read, and may ask for a redaction; take \
         the page out of the document to redact the others"
    );
        assert_eq!(apply(damaged), Err(refused));
    }
    // One that is null, as it should be when it was taken out.
    assert_eq!(
        apply(objects("null", "[6 0 R]")),
        Ok("Heading\n\n\nSECRET name of DRAFT".to_string())
    );
}

const MARK: &str = "<< /Type /Annot /Subtype /Redact /Rect [18 645 69 665] >>";

/// What a redaction of all marks says to a page with these entries, `mark` as object 6 and
/// `later` after the file.
fn outcome_of(entries: &str, mark: &str, later: &str) -> Result<String, String> {
    let mut pdf = common::sized_page(LINE, (612.0, 792.0), entries, "", &[mark.to_string()]);
    if !later.is_empty() {
        pdf.truncate(
            pdf.windows(5)
                .rposition(|w| w == b"xref\n")
                .expect("a table"),
        );
        pdf.extend_from_slice(later.as_bytes());
        pdf.extend_from_slice(b"\ntrailer\n<< /Size 7 /Root 1 0 R >>\n");
    }
    let mut editor = DocumentEditor::from_bytes(pdf).expect("open");
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .map_err(|e| e.to_string())?;
    Ok(saved_text(&mut editor))
}

/// An entry that cannot be read is left out of its dictionary. Where it may be the one that
/// asks for a redaction, or says of what, that is said too.
#[test]
fn test_a_mark_of_which_a_part_cannot_be_read_stops_the_redactions() {
    let listed = "/Annots [6 0 R]";
    let quads = "/QuadPoints [18 665 69 665 18 645 69 645]";
    for (entries, mark, later, what) in [
        ("/Annots [6 0 R } /Tabs /S", MARK, "", "the dictionary"),
        (
            listed,
            "<< /Type /Annot /Subtype /Redact /Rect [18 645 } 665] /F 4 >>",
            "",
            "the place of redaction 0",
        ),
        (
            listed,
            "<< /Type /Annot /Subtype } /Rect [18 645 69 665] /F 4 >>",
            "",
            "the kind of annotation 0",
        ),
        (
            "/Annots [<< /Type /Annot /Subtype } /Rect [18 645 69 665] /F 4 >>]",
            MARK,
            "",
            "the kind of annotation 0",
        ),
        // It was a link before, and is one where the later object is not read.
        (
            listed,
            "<< /Type /Annot /Subtype /Link /Rect [18 645 69 665] >>",
            "6 0 obj\n<< /Type /Annot /Subtype /Redact /Rect [18 645 69 665] } >>\nendobj",
            "annotation 6 0 R",
        ),
        // Cut off before it says what it is.
        (listed, "<< /Type /Annot /Rect [18 645 69 665] /Subtype", "", "annotation 6 0 R"),
        // The later page lists one more.
        (
            listed,
            "<< /Type /Annot /Subtype /Link /Rect [18 645 69 665] >>",
            "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Annots [6 0 R 7 0 R] } >>\nendobj\n7 0 obj\n<< /Type /Annot /Subtype /Redact \
             /Rect [18 645 69 665] >>\nendobj",
            "the dictionary",
        ),
        // The place it had before.
        (
            listed,
            "<< /Type /Annot /Subtype /Redact /Rect 7 0 R >>",
            "7 0 obj\n[0 0 9 9]\nendobj\n7 0 obj\n[18 645 } 665]\nendobj",
            "the place of redaction 0",
        ),
    ] {
        let refused = format!(
            "Invalid operation: {what} of page 0 cannot be read, and may ask for a redaction; take \
             the page out of the document to redact the others"
        );
        assert_eq!(outcome_of(entries, mark, later), Err(refused), "{entries} {mark}");
    }
    let redacted = Ok("Heading\n\n\nname of DRAFT".to_string());
    // The corners say where it is as well, and a border is not needed for it.
    for mark in [
        format!("<< /Type /Annot /Subtype /Redact /Rect [18 645 }} 665] {quads} >>"),
        "<< /Type /Annot /Subtype /Redact /Rect [18 645 69 665] /BS } /F 4 >>".to_string(),
    ] {
        assert_eq!(outcome_of(listed, &mark, ""), redacted, "{mark}");
    }
    // Nor is a link, read in part, a redaction.
    let link = "<< /Type /Annot /Subtype /Link /Rect [0 0 9 9] /Border } /F 4 >>";
    let both = format!("/Annots [6 0 R {link}]");
    assert_eq!(outcome_of(&both, MARK, ""), redacted);
}

/// A page that is brought in comes without the mark that could not be read.
#[test]
fn test_a_mark_of_a_merged_page_that_cannot_be_read_is_not_passed_over() {
    let merged = |mark: &str| {
        let extra = [mark.to_string()];
        let page = common::sized_page(LINE, (612.0, 792.0), "/Annots [6 0 R]", "", &extra);
        let mut source = PdfDocument::from_bytes(page).expect("open");
        let mut editor = editor();
        editor.merge_from_document(&mut source).expect("merged");
        editor.apply_all_redactions().map_err(|e| e.to_string())
    };
    let refused = "Invalid operation: page 1 was merged or duplicated in this session and would \
                   keep what a redaction removes; remove it, or save and reopen the document \
                   before redacting";
    for mark in [
        MARK,
        "<< /Type /Annot /Subtype /Redact /Rect [18 645 69 665] } >>",
        "<< /Type /Annot /Subtype } /Rect [18 645 69 665] /F 4 >>",
    ] {
        assert_eq!(merged(mark), Err(refused.to_string()), "{mark}");
    }
    assert_eq!(merged("<< /Type /Annot /Subtype /Link /Rect [18 645 69 665] >>"), Ok(()));
}
