//! What a redaction or a sanitizing takes out of a document is not saved,
//! also where a page's resources or the trailer name it; what the document
//! still needs is.
//!
//! A full save writes what each page names before the rest of the document, so
//! it is asked of each such object whether it was taken out.

mod common;

use common::raw_pdf::{one_page, one_page_bodies, raw_pdf, stream_body, HELVETICA};
use pdf_oxide::editor::{DocumentEditor, FormFieldValue, SaveOptions};
use pdf_oxide::writer::{OutlineBuilder, OutlineItem};
use pdf_oxide::{PdfDocument, RedactionOptions};

/// The content of a page that shows `SECRET` at the top and `PUBLIC` below.
const CONTENT: &str = "BT /F1 12 Tf 20 700 Td (SECRET) Tj ET BT /F1 12 Tf 20 40 Td (PUBLIC) Tj ET";

/// `file` with the top of its first page redacted, saved uncompressed.
fn redacted(file: Vec<u8>, garbage_collect: bool) -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(file).expect("open");
    editor
        .add_redaction(0, [10.0, 690.0, 150.0, 720.0], None)
        .expect("mark");
    editor
        .apply_redactions_destructive(Default::default())
        .expect("redact");
    save(&mut editor, garbage_collect)
}

fn save(editor: &mut DocumentEditor, garbage_collect: bool) -> Vec<u8> {
    let options = SaveOptions {
        garbage_collect,
        compress: false,
        ..SaveOptions::full_rewrite()
    };
    editor.save_to_bytes_with_options(options).expect("save")
}

fn place_of(needle: &[u8], file: &[u8]) -> Option<usize> {
    file.windows(needle.len()).position(|w| w == needle)
}

fn text_of(file: &[u8], page: usize) -> String {
    let document = PdfDocument::from_bytes(file.to_vec()).expect("open the saved file");
    document
        .extract_text(page)
        .expect("text")
        .trim()
        .to_string()
}

/// Give the document an outline of one item, whose objects a save numbers.
fn set_an_outline(editor: &mut DocumentEditor) {
    let mut outline = OutlineBuilder::new();
    outline.add_item(OutlineItem::new("Start", 0));
    editor.set_outline(outline);
}

/// The titles of the outline.
fn outline_of(file: &[u8]) -> Vec<String> {
    let document = PdfDocument::from_bytes(file.to_vec()).expect("open the saved file");
    let outline = document.get_outline().expect("an outline that reads");
    let items = outline.unwrap_or_default().into_iter();
    items.map(|item| item.title).collect()
}

/// The page's content, object 4, is a form of its resources or its resources too,
/// and its thumbnail. Where it is the document's information, which cannot be both
/// emptied and kept, the redaction is refused.
#[test]
fn test_the_old_content_is_left_out_whatever_names_it() {
    let font = "/Font << /F1 5 0 R >>";
    let as_a_form = one_page(
        &format!("/Thumb 4 0 R /Resources << {font} /XObject << /X0 4 0 R >> >>"),
        CONTENT,
        HELVETICA,
        vec![],
    );
    let mut bodies = one_page_bodies("/Thumb 4 0 R /Resources 4 0 R", CONTENT, HELVETICA, vec![]);
    bodies[3] = stream_body(font, CONTENT.as_bytes());
    let as_the_resources = raw_pdf(&bodies, 0);
    bodies[2] = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << {font} >> >>"
    )
    .into_bytes();
    let as_the_information = String::from_utf8(raw_pdf(&bodies, 0))
        .expect("a file of text")
        .replace("/Root 1 0 R", "/Root 1 0 R /Info 4 0 R")
        .into_bytes();
    for file in [as_a_form, as_the_resources] {
        for garbage_collect in [true, false] {
            let saved = redacted(file.clone(), garbage_collect);
            assert_eq!(place_of(b"SECRET", &saved), None);
            assert_eq!(text_of(&saved, 0), "PUBLIC");
        }
    }
    let mut editor = DocumentEditor::from_bytes(as_the_information).expect("open");
    editor
        .add_redaction(0, [10.0, 690.0, 150.0, 720.0], None)
        .expect("mark");
    let refused = editor.apply_redactions_destructive(Default::default());
    assert_eq!(
        refused
            .expect_err("its information is its content")
            .to_string(),
        "Invalid PDF: the trailer names object 4 as /Info, which is part of the document: its \
         metadata cannot be removed"
    );
}

/// The thumbnail of the redacted page is not saved for being one, and is
/// where the page draws it, though a field that leaves draws it too.
#[test]
fn test_a_picture_the_page_draws_stays_though_it_was_its_thumbnail() {
    let picture = "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
                   /ColorSpace /DeviceGray /Alternates 9 0 R";
    for (xobjects, is_kept) in [("/XObject << /Im0 6 0 R >>", true), ("", false)] {
        let mut file = one_page(
            &format!(
                "/Thumb 6 0 R /Annots [7 0 R] /Resources << /Font << /F1 5 0 R >> {xobjects} >>"
            ),
            CONTENT,
            HELVETICA,
            vec![
                stream_body(picture, b"G"),
                b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /Rect [20 695 90 715] \
                  /AP << /N 8 0 R >> >>"
                    .to_vec(),
                stream_body(
                    "/Type /XObject /Subtype /Form /BBox [0 0 70 20] \
                     /Resources << /XObject << /Im0 6 0 R >> >>",
                    b"/Im0 Do",
                ),
                b"[<< /Image 10 0 R >>]".to_vec(),
                stream_body(&picture.replace("/Alternates 9 0 R", "/Intent /Other"), b"G"),
            ],
        );
        // A page of the tree is one without a `/Type` too.
        for named in [b"/Type /Page /Parent", b"/Tipo /Page /Parent"] {
            let place = place_of(b"/Type /Page /Parent", &file).expect("the page");
            file[place..place + named.len()].copy_from_slice(named);
            let saved = redacted(file.clone(), false);
            assert_eq!(place_of(b"/Alternates", &saved).is_some(), is_kept);
            assert_eq!(place_of(b"/Intent", &saved).is_some(), is_kept);
        }
    }
}

/// Page 2 names annotations the file does not define, by the numbers the
/// objects of the merged page and the new outline are then given.
#[test]
fn test_a_merged_page_is_whole_though_a_removed_one_named_its_numbers() {
    let shared = "/Resources << /Font << /F1 5 0 R >> >>";
    let mut bodies = one_page_bodies(
        shared,
        CONTENT,
        HELVETICA,
        vec![format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {shared} \
             /Annots [7 0 R 8 0 R 9 0 R 10 0 R 11 0 R 12 0 R] >>"
        )
        .into_bytes()],
    );
    bodies[1] = b"<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>".to_vec();
    let mut editor = DocumentEditor::from_bytes(raw_pdf(&bodies, 0)).expect("open");
    let merged = one_page(shared, "BT /F1 12 Tf 20 700 Td (MERGED) Tj ET", HELVETICA, vec![]);
    editor.merge_from_bytes(&merged).expect("merge");
    editor.remove_page(1).expect("remove");
    set_an_outline(&mut editor);
    let saved = save(&mut editor, true);
    assert_eq!(outline_of(&saved), ["Start"]);
    assert_eq!(text_of(&saved, 1), "MERGED");
    let fonts = |file: &[u8]| {
        let document = PdfDocument::from_bytes(file.to_vec()).expect("open");
        let chars = document.extract_chars(1).expect("characters");
        chars.into_iter().map(|c| c.font_name).collect::<Vec<_>>()
    };
    assert_eq!(fonts(&saved), vec!["Helvetica".to_string(); "MERGED".len()]);
}

/// The note of page 2 is in an object stream, which the resources name too,
/// and the cross-reference table has no entry for it: the reader finds it all
/// the same. One that an update of the file deleted is not saved in any case.
#[test]
fn test_a_note_the_table_does_not_list_goes_with_its_page() {
    let shared = "/Resources << /Font << /F1 5 0 R >> /XObject << /X0 7 0 R >> >>";
    let note = "8 0 << /Type /Annot /Subtype /Text /Rect [0 0 9 9] /Contents (NOTE) >>";
    let mut bodies = one_page_bodies(
        shared,
        CONTENT,
        HELVETICA,
        vec![
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {shared} /Annots [8 0 R] >>"
            )
            .into_bytes(),
            stream_body("/Type /ObjStm /N 1 /First 4", note.as_bytes()),
        ],
    );
    bodies[1] = b"<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>".to_vec();
    let unlisted = raw_pdf(&bodies, 0);
    let deleted = updated(raw_pdf(&bodies, 1), "8 1\n0000000000 00001 f ", 9);
    for (file, removes, is_kept) in [
        (&unlisted, false, true),
        (&unlisted, true, false),
        (&deleted, false, false),
        (&deleted, true, false),
    ] {
        let mut editor = DocumentEditor::from_bytes(file.clone()).expect("open");
        if removes {
            editor.remove_page(1).expect("remove");
        }
        let saved = save(&mut editor, false);
        let notes = PdfDocument::from_bytes(saved.clone()).expect("open the saved file");
        let is_there = (0..notes.page_count().expect("pages")).any(|page| {
            let annotations = notes.get_annotations(page).expect("annotations");
            annotations
                .iter()
                .any(|a| a.contents.as_deref() == Some("NOTE"))
        });
        assert_eq!(is_there, is_kept);
        // Its object stream is not saved beside it.
        assert_eq!(saved.windows(6).filter(|w| w == b"(NOTE)").count(), usize::from(is_kept));
    }
}

/// What page 2 draws is in the file, but the cross-reference table leaves it
/// out or marks it free. It goes with the page also when it was edited before:
/// sanitizing the document takes its metadata away.
#[test]
fn test_a_sanitized_object_the_table_does_not_list_goes_with_its_page() {
    let mut bodies = one_page_bodies(
        "/Resources << /Font << /F1 5 0 R >> >>",
        CONTENT,
        HELVETICA,
        vec![
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /XObject << /X0 8 0 R >> >> >>"
                .to_vec(),
            stream_body("/Type /Metadata /Subtype /XML", b"<x/>"),
            stream_body("/Subtype /Form /BBox [0 0 9 9] /Metadata 7 0 R", b"% DRAWN"),
        ],
    );
    bodies[1] = b"<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>".to_vec();
    // The last entry of the table, of 20 bytes, is that of object 8.
    let listed = raw_pdf(&bodies, 0);
    let table = place_of(b"xref\n0 9\n", &listed).expect("a table");
    let entry = place_of(b"trailer", &listed).expect("a trailer") - 20;
    let mut unlisted = listed.clone();
    unlisted.drain(entry..entry + 20);
    unlisted[table + 7] = b'8';
    let mut marked_free = listed;
    marked_free[entry..entry + 20].copy_from_slice(b"0000000000 65535 f \n");
    for (file, removes) in [
        (&unlisted, false),
        (&unlisted, true),
        (&marked_free, false),
        (&marked_free, true),
    ] {
        let mut editor = DocumentEditor::from_bytes(file.clone()).expect("open");
        editor
            .apply_redactions_destructive(Default::default())
            .expect("sanitize");
        if removes {
            editor.remove_page(1).expect("remove");
        }
        let saved = save(&mut editor, true);
        assert_eq!(place_of(b"% DRAWN", &saved).is_some(), !removes);
    }
}

/// `bodies`, of which the last is an object stream that holds object 7, and an
/// update that marks 7 free as faulty writers do, with 65535.
fn with_seven_marked_free(bodies: &[Vec<u8>]) -> Vec<u8> {
    updated(raw_pdf(bodies, 1), "7 1\n0000000000 65535 f ", 8)
}

/// `file` with an update of its table by the entries `entries` alone.
fn updated(mut file: Vec<u8>, entries: &str, size: usize) -> Vec<u8> {
    let table = place_of(b"xref\n", &file).expect("a table");
    let update = file.len();
    file.extend_from_slice(
        format!(
            "xref\n{entries}\ntrailer\n<< /Size {size} /Root 1 0 R /Prev {table} >>\n\
             startxref\n{update}\n%%EOF\n"
        )
        .as_bytes(),
    );
    file
}

/// The save finds a note marked free, so the redaction has to; a mark for
/// redaction that is marked free is one too.
#[test]
fn test_a_note_or_a_mark_marked_free_is_redacted() {
    let bodies = |seven: &str| {
        one_page_bodies(
            "/Annots [7 0 R] /Resources << /Font << /F1 5 0 R >> >>",
            CONTENT,
            HELVETICA,
            vec![stream_body(
                "/Type /ObjStm /N 1 /First 4",
                format!("7 0 {seven}").as_bytes(),
            )],
        )
    };
    let note = "<< /Type /Annot /Subtype /Text /Rect [20 695 40 715] /Contents (NOTE) >>";
    let mark = "<< /Type /Annot /Subtype /Redact /Rect [10 690 150 720] >>";
    for garbage_collect in [true, false] {
        let saved = redacted(with_seven_marked_free(&bodies(note)), garbage_collect);
        assert_eq!(place_of(b"NOTE", &saved), None);

        let file = with_seven_marked_free(&bodies(mark));
        let mut editor = DocumentEditor::from_bytes(file).expect("open");
        editor
            .apply_redactions_destructive(Default::default())
            .expect("redact");
        let saved = save(&mut editor, garbage_collect);
        assert_eq!(text_of(&saved, 0), "PUBLIC");
        assert_eq!(place_of(b"SECRET", &saved), None);
    }
}

/// The names of the catalog, with a script, are marked free.
#[test]
fn test_names_marked_free_are_sanitized() {
    let names = "7 0 << /JavaScript << /Names [(a) << /S /JavaScript /JS (SCRIPT) >>] >> >>";
    let mut bodies = one_page_bodies(
        "/Resources << /Font << /F1 5 0 R >> >>",
        CONTENT,
        HELVETICA,
        vec![stream_body("/Type /ObjStm /N 1 /First 4", names.as_bytes())],
    );
    bodies[0] = b"<< /Type /Catalog /Pages 2 0 R /Names 7 0 R >>".to_vec();
    let file = with_seven_marked_free(&bodies);
    for garbage_collect in [true, false] {
        let mut editor = DocumentEditor::from_bytes(file.clone()).expect("open");
        editor
            .sanitize_document(Default::default())
            .expect("sanitize");
        assert_eq!(place_of(b"SCRIPT", &save(&mut editor, garbage_collect)), None);
    }
}

/// The content of a page is its resources too: saved with nothing redacted,
/// it is still its content.
#[test]
fn test_content_that_is_the_resources_too_is_saved_whole() {
    let mut bodies = one_page_bodies("/Resources 4 0 R", CONTENT, HELVETICA, vec![]);
    bodies[3] = stream_body("/Font << /F1 5 0 R >>", CONTENT.as_bytes());
    let mut editor = DocumentEditor::from_bytes(raw_pdf(&bodies, 0)).expect("open");
    assert_eq!(text_of(&save(&mut editor, true), 0), "SECRET\n\n\nPUBLIC");
}

/// An object stream without a `/Type` is read as one, so it is not saved
/// either.
#[test]
fn test_an_object_stream_of_no_type_is_not_saved() {
    let page = one_page("/Resources << /Font << /F1 5 0 R >> >>", CONTENT, HELVETICA, vec![]);
    let mut editor = DocumentEditor::from_bytes(page).expect("open");
    let options = SaveOptions {
        object_streams: true,
        ..SaveOptions::full_rewrite()
    };
    let mut file = editor.save_to_bytes_with_options(options).expect("save");
    let place = place_of(b"/ObjStm", &file).expect("an object stream");
    let start = file[..place]
        .windows(5)
        .rposition(|w| w == b"/Type")
        .expect("its type");
    file[start..start + 5].copy_from_slice(b"/Tipo");
    assert_eq!(text_of(&file, 0), "SECRET\n\n\nPUBLIC");

    let saved = save(&mut DocumentEditor::from_bytes(file).expect("open"), false);
    assert_eq!(place_of(b"/Tipo", &saved), None);
    assert_eq!(text_of(&saved, 0), "SECRET\n\n\nPUBLIC");
}

/// The redacted page names a thumbnail the file does not define, by the number
/// the appearance of the field filled in is then given.
#[test]
fn test_a_filled_field_is_shown_though_a_redaction_named_its_number() {
    let field = "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /DA (/F1 12 Tf 0 g) \
                 /Rect [20 300 200 320] /P 3 0 R >>";
    let mut bodies = one_page_bodies(
        "/Thumb 7 0 R /Annots [6 0 R] /Resources << /Font << /F1 5 0 R >> >>",
        CONTENT,
        HELVETICA,
        vec![field.as_bytes().to_vec()],
    );
    bodies[0] = b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R] \
                  /DR << /Font << /F1 5 0 R >> >> >> >>"
        .to_vec();
    let mut editor = DocumentEditor::from_bytes(raw_pdf(&bodies, 0)).expect("open");
    editor
        .set_form_field_value("name", FormFieldValue::Text("FILLED".into()))
        .expect("fill");
    editor
        .add_redaction(0, [10.0, 690.0, 150.0, 720.0], None)
        .expect("mark");
    editor
        .apply_redactions_destructive(Default::default())
        .expect("redact");
    assert_eq!(text_of(&save(&mut editor, true), 0), "FILLED\n\n\nPUBLIC");
}

/// Sanitizing takes the metadata out of a resource dictionary that is an
/// object of its own; the save wrote the dictionary as the file had it.
#[test]
fn test_sanitized_resources_are_the_ones_saved() {
    let file = one_page(
        "/Resources 6 0 R",
        CONTENT,
        HELVETICA,
        vec![
            b"<< /Font << /F1 5 0 R >> /Properties << /P0 << /Metadata 7 0 R >> >> >>".to_vec(),
            stream_body("/Type /Metadata /Subtype /XML", b"<author/>"),
        ],
    );
    let mut editor = DocumentEditor::from_bytes(file).expect("open");
    editor
        .sanitize_document(Default::default())
        .expect("sanitize");
    let saved = save(&mut editor, false);
    assert_eq!(place_of(b"/Metadata", &saved), None);
    assert_eq!(text_of(&saved, 0), "SECRET\n\n\nPUBLIC");
}

/// A page object the tree lists twice, the second time perhaps under a
/// generation it does not have, is redacted in both its places, whichever of
/// them the region was given for.
#[test]
fn test_a_page_listed_twice_is_redacted_in_both_places() {
    let mut bodies =
        one_page_bodies("/Resources << /Font << /F1 5 0 R >> >>", CONTENT, HELVETICA, vec![]);
    for (second, place) in [("3 0 R", 0), ("3 0 R", 1), ("3 1 R", 0), ("3 1 R", 1)] {
        bodies[1] = format!("<< /Type /Pages /Kids [3 0 R {second}] /Count 2 >>").into_bytes();
        let mut editor = DocumentEditor::from_bytes(raw_pdf(&bodies, 0)).expect("open");
        editor
            .add_redaction(place, [10.0, 690.0, 150.0, 720.0], None)
            .expect("mark");
        editor
            .apply_redactions_destructive(Default::default())
            .expect("redact");
        let saved = save(&mut editor, true);
        assert_eq!(place_of(b"SECRET", &saved), None);
        assert_eq!([text_of(&saved, 0), text_of(&saved, 1)], ["PUBLIC", "PUBLIC"]);
    }
}

/// Removing one of the two places of a page leaves the other whole.
#[test]
fn test_a_page_listed_twice_is_whole_when_one_place_is_removed() {
    let mut bodies =
        one_page_bodies("/Resources << /Font << /F1 5 0 R >> >>", CONTENT, HELVETICA, vec![]);
    bodies[1] = b"<< /Type /Pages /Kids [3 0 R 3 0 R] /Count 2 >>".to_vec();
    for garbage_collect in [true, false] {
        let mut editor = DocumentEditor::from_bytes(raw_pdf(&bodies, 0)).expect("open");
        editor.remove_page(1).expect("remove");
        let saved = save(&mut editor, garbage_collect);
        assert_eq!(text_of(&saved, 0), "SECRET\n\n\nPUBLIC");
        assert!(place_of(b"/BaseFont", &saved).is_some());
    }
}

/// Page 2 names as its content what is no content: the note redacted on page
/// 1, the object stream that note is in, or the thumbnail of page 1.
#[test]
fn test_the_contents_of_a_page_are_not_saved_when_they_were_taken_out() {
    let note = "<< /Type /Annot /Subtype /Text /Rect [20 695 40 715] /Contents (NOTE) >>";
    let fonts = "/Resources << /Font << /F1 5 0 R >> >>";
    let page_with = |contents: &str| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {fonts} /Contents {contents} >>"
        )
        .into_bytes()
    };
    let held = stream_body("/Type /ObjStm /N 1 /First 4", format!("8 0 {note}").as_bytes());
    let picture = stream_body(
        "/Subtype /Image /Width 4 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceGray",
        b"NOTE",
    );
    for (named, contents, seven) in [
        ("/Annots [7 0 R]", "7 0 R", note.as_bytes().to_vec()),
        ("/Annots [8 0 R]", "7 0 R", held),
        ("/Thumb 7 0 R", "7 0 R", picture),
    ] {
        let mut bodies = one_page_bodies(
            &format!("{named} {fonts}"),
            CONTENT,
            HELVETICA,
            vec![page_with(contents), seven],
        );
        bodies[1] = b"<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>".to_vec();
        for garbage_collect in [true, false] {
            let saved = redacted(raw_pdf(&bodies, 0), garbage_collect);
            assert_eq!(place_of(b"NOTE", &saved), None);
            assert_eq!([text_of(&saved, 0), text_of(&saved, 1)], ["PUBLIC", ""]);
        }
    }
}

/// A page's resources, or their fonts, are the redacted note, or the
/// document's information: only what makes them resources is saved, also where
/// the overlay of the redaction is added to them.
#[test]
fn test_resources_that_were_taken_out_are_saved_as_resources_alone() {
    let font = "/Font << /F1 5 0 R >>";
    let note = format!(
        "<< /Type /Annot /Subtype /Text /Rect [20 695 40 715] /Contents (PRIVATE) {font} >>"
    );
    let mark = b"<< /Type /Annot /Subtype /Redact /Rect [10 690 150 720] /DA (/F1 9 Tf 0 g) \
                 /OverlayText (OVER) >>";
    let as_a_note = one_page(
        "/Annots [6 0 R] /Resources 6 0 R",
        CONTENT,
        HELVETICA,
        vec![note.clone().into_bytes()],
    );
    let with_an_overlay = one_page(
        "/Annots [6 0 R 7 0 R] /Resources 6 0 R",
        CONTENT,
        HELVETICA,
        vec![note.into_bytes(), mark.to_vec()],
    );
    let forms = b"<< /Type /Annot /Subtype /Text /Rect [20 695 40 715] /Contents (PRIVATE) >>";
    let with_an_overlay_among_its_forms = one_page(
        "/Annots [6 0 R 7 0 R] /Resources << /Font << /F1 5 0 R >> /XObject 6 0 R >>",
        CONTENT,
        HELVETICA,
        vec![forms.to_vec(), mark.to_vec()],
    );
    let as_the_information = one_page(
        "/Resources 6 0 R",
        CONTENT,
        HELVETICA,
        vec![format!("<< /Title (PRIVATE) {font} >>").into_bytes()],
    );
    let as_the_information = String::from_utf8(as_the_information)
        .expect("a file of text")
        .replace("/Root 1 0 R", "/Root 1 0 R /Info 6 0 R")
        .into_bytes();
    for (file, text) in [
        (as_a_note, "PUBLIC"),
        (as_the_information, "PUBLIC"),
        (with_an_overlay, "OVER\n\n\nPUBLIC"),
        (with_an_overlay_among_its_forms, "OVER\n\n\nPUBLIC"),
    ] {
        for garbage_collect in [true, false] {
            let saved = redacted(file.clone(), garbage_collect);
            assert_eq!(place_of(b"PRIVATE", &saved), None);
            assert_eq!(text_of(&saved, 0), text);
        }
    }
}

/// Sanitizing takes the metadata out of an object stream's dictionary as out
/// of any other; the stream, with the script it holds, is not saved for that.
#[test]
fn test_an_object_stream_that_was_sanitized_is_not_saved() {
    let names = "7 0 << /JavaScript << /Names [(a) << /S /JavaScript /JS (SCRIPT) >>] >> >>";
    let mut bodies = one_page_bodies(
        "/Resources << /Font << /F1 5 0 R >> >> /Kept 6 0 R",
        CONTENT,
        HELVETICA,
        vec![stream_body(
            "/Type /ObjStm /N 1 /First 4 /Metadata 5 0 R",
            names.as_bytes(),
        )],
    );
    bodies[0] = b"<< /Type /Catalog /Pages 2 0 R /Names 7 0 R >>".to_vec();
    let file = raw_pdf(&bodies, 0);
    for garbage_collect in [true, false] {
        let mut editor = DocumentEditor::from_bytes(file.clone()).expect("open");
        editor
            .sanitize_document(Default::default())
            .expect("sanitize");
        assert_eq!(place_of(b"SCRIPT", &save(&mut editor, garbage_collect)), None);
    }
}

/// The note is found only when the object streams are searched, for the table
/// marks object 8 free, and `/Size` says that its number is free too: no object
/// of the new outline is given it.
#[test]
fn test_a_new_object_is_not_given_the_number_of_a_note_found_late() {
    let note = "9 0 << /Type /Annot /Subtype /Text /Rect [20 695 40 715] /Contents (NOTE) >>";
    let mut bodies = one_page_bodies(
        "/Annots [9 0 R] /Resources << /Font << /F1 5 0 R >> >>",
        CONTENT,
        HELVETICA,
        vec![],
    );
    bodies.push(b"<< >>".to_vec());
    bodies.push(stream_body("/Type /ObjStm /N 1 /First 4", note.as_bytes()));
    let file = updated(raw_pdf(&bodies, 1), "8 1\n0000000000 00001 f ", 9);
    let mut editor = DocumentEditor::from_bytes(file).expect("open");
    set_an_outline(&mut editor);
    editor
        .add_redaction(0, [10.0, 690.0, 150.0, 720.0], None)
        .expect("mark");
    editor
        .apply_redactions_destructive(Default::default())
        .expect("redact");
    let saved = save(&mut editor, true);
    assert_eq!(outline_of(&saved), ["Start"]);
    assert_eq!(text_of(&saved, 0), "PUBLIC");
    assert_eq!(place_of(b"NOTE", &saved), None);
}

/// What a note marked free reads as does not turn on whether the object
/// streams were searched before.
#[test]
fn test_a_note_marked_free_is_read_the_first_time() {
    let note = "7 0 << /Type /Annot /Subtype /Text /Rect [20 695 40 715] /Contents (NOTE) >>";
    let file = with_seven_marked_free(&one_page_bodies(
        "/Annots [7 0 R] /Resources << /Font << /F1 5 0 R >> >>",
        CONTENT,
        HELVETICA,
        vec![stream_body("/Type /ObjStm /N 1 /First 4", note.as_bytes())],
    ));
    let document = PdfDocument::from_bytes(file).expect("open");
    let annotations = document.get_annotations(0).expect("annotations");
    let contents: Vec<_> = annotations.iter().map(|a| a.contents.as_deref()).collect();
    assert_eq!(contents, [Some("NOTE")]);
}

/// The content of a page that shows `SECRET` and an image.
const WITH_AN_IMAGE: &str = "BT /F1 12 Tf 20 700 Td (SECRET) Tj ET q 9 0 0 9 50 60 cm /Im0 Do Q";

/// Of the content of a page whose image was moved, a stream another page's
/// redaction took out is left out; of one that two pages share, each has its own.
#[test]
fn test_the_edited_contents_of_a_page_are_saved_once_and_never_when_taken_out() {
    let resources = "/Resources << /Font << /F1 5 0 R >> /XObject << /Im0 8 0 R >> >>";
    let page_with = |contents: &str| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {resources} \
             /Contents {contents} >>"
        )
        .into_bytes()
    };
    let note = b"<< /Type /Annot /Subtype /Text /Rect [20 695 40 715] /Contents (NOTE) >>";
    let image = stream_body(
        "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
         /ColorSpace /DeviceGray",
        b"G",
    );
    let file = |contents: &str| {
        let mut bodies = one_page_bodies(
            &format!("/Annots [7 0 R] {resources}"),
            WITH_AN_IMAGE,
            HELVETICA,
            vec![page_with(contents), note.to_vec(), image.clone()],
        );
        bodies[1] = b"<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>".to_vec();
        raw_pdf(&bodies, 0)
    };

    // The content of page 2 is the note, or has it among its streams.
    for contents in ["7 0 R", "[4 0 R 7 0 R]"] {
        let mut editor = DocumentEditor::from_bytes(file(contents)).expect("open");
        editor
            .reposition_image(1, "Im0", 200.0, 300.0)
            .expect("move");
        editor
            .add_redaction(0, [10.0, 690.0, 150.0, 720.0], None)
            .expect("mark");
        editor
            .apply_redactions_destructive(Default::default())
            .expect("redact");
        assert_eq!(place_of(b"NOTE", &save(&mut editor, true)), None);
    }

    // Both pages show one stream, and the image is moved on the first.
    let mut editor = DocumentEditor::from_bytes(file("4 0 R")).expect("open");
    editor
        .reposition_image(0, "Im0", 200.0, 300.0)
        .expect("move");
    let mut saved = DocumentEditor::from_bytes(save(&mut editor, true)).expect("open again");
    for (page, place) in [(0, [200.0, 300.0]), (1, [50.0, 60.0])] {
        let images = saved.get_page_images(page).expect("images");
        let bounds: Vec<_> = images.iter().map(|image| image.bounds).collect();
        assert_eq!(bounds, [[place[0], place[1], 9.0, 9.0]]);
    }
}

/// The content of page 3, which is page 2 again, was replaced there, or the
/// text of the two was edited in different ways: a redaction of page 2 would
/// lose that, so it is refused, and before page 1 is redacted.
#[test]
fn test_a_redaction_is_refused_when_the_page_was_edited_in_its_other_place() {
    let fonts = "/Resources << /Font << /F1 5 0 R >> >>";
    let mut bodies = one_page_bodies(
        fonts,
        CONTENT,
        HELVETICA,
        vec![
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {fonts} /Contents 7 0 R >>"
            )
            .into_bytes(),
            stream_body("", CONTENT.as_bytes()),
        ],
    );
    bodies[1] = b"<< /Type /Pages /Kids [3 0 R 6 0 R 6 0 R] /Count 3 >>".to_vec();
    for replaces_all in [true, false] {
        let mut editor = DocumentEditor::from_bytes(raw_pdf(&bodies, 0)).expect("open");
        if replaces_all {
            let content = editor.get_page_content(2).expect("read").expect("a page");
            editor.set_page_content(2, content).expect("replace");
        } else {
            for (page, text) in [(1, "ANOTHER"), (2, "OTHER")] {
                let edited = editor.replace_page_text(page, "PUBLIC", text);
                assert_eq!(edited.expect("edit"), 1);
            }
        }
        for page in [0, 1] {
            editor
                .add_redaction(page, [10.0, 690.0, 150.0, 720.0], None)
                .expect("mark");
        }
        let refused = editor.apply_redactions_destructive(Default::default());
        let lost = if replaces_all {
            "content was replaced with set_page_content in this session; a destructive redaction \
             of its source content would be discarded on save"
        } else {
            "text was edited in this session in both places the page has in the document, and \
             not alike; a destructive redaction would discard one of the edits"
        };
        assert_eq!(
            refused.expect_err("a refusal").to_string(),
            format!("Invalid operation: page 1's {lost}")
        );
        // Page 1 may still be edited as one that is not redacted.
        let content = editor.get_page_content(0).expect("read").expect("a page");
        editor.set_page_content(0, content).expect("not redacted");
    }
}

/// Sanitizing takes the private data out of the dictionary of a page's
/// content too, and that is the content saved.
#[test]
fn test_the_sanitized_content_is_the_one_saved() {
    let mut bodies =
        one_page_bodies("/Resources << /Font << /F1 5 0 R >> >>", CONTENT, HELVETICA, vec![]);
    bodies[3] = stream_body(
        "/PieceInfo << /App << /LastModified (D:2026) /Private (AUTHOR) >> >>",
        CONTENT.as_bytes(),
    );
    let mut editor = DocumentEditor::from_bytes(raw_pdf(&bodies, 0)).expect("open");
    editor
        .sanitize_document(Default::default())
        .expect("sanitize");
    let saved = save(&mut editor, true);
    assert_eq!(place_of(b"AUTHOR", &saved), None);
    assert_eq!(text_of(&saved, 0), "SECRET\n\n\nPUBLIC");
}

/// A page listed twice is redacted, or refused, as one page: its duplicate
/// made from the other place would keep what the redaction removes, and a
/// redaction asked for in one place holds when only the other is saved.
#[test]
fn test_a_redaction_asked_for_in_one_place_of_a_page_holds_in_the_other() {
    let mark = b"<< /Type /Annot /Subtype /Redact /Rect [10 690 150 720] >>".to_vec();
    let mut bodies = one_page_bodies(
        "/Annots [6 0 R] /Resources << /Font << /F1 5 0 R >> >>",
        CONTENT,
        HELVETICA,
        vec![mark],
    );
    bodies[1] = b"<< /Type /Pages /Kids [3 0 R 3 0 R] /Count 2 >>".to_vec();
    let open = || DocumentEditor::from_bytes(raw_pdf(&bodies, 0)).expect("open");

    let mut editor = open();
    editor.duplicate_page(1).expect("duplicate");
    editor
        .add_redaction(0, [10.0, 690.0, 150.0, 720.0], None)
        .expect("mark");
    assert!(editor
        .apply_redactions_destructive(Default::default())
        .is_err());

    let mut editor = open();
    editor.apply_page_redactions(0).expect("ask");
    editor.remove_page(0).expect("remove");
    let saved = save(&mut editor, true);
    assert_eq!(place_of(b"SECRET", &saved), None);
    assert_eq!(text_of(&saved, 0), "PUBLIC");
}

/// An edit of the text of a redacted page is seen in both its places,
/// whichever of them it was made in.
#[test]
fn test_the_text_of_a_redacted_page_listed_twice_is_edited_in_both_places() {
    let mut bodies =
        one_page_bodies("/Resources << /Font << /F1 5 0 R >> >>", CONTENT, HELVETICA, vec![]);
    bodies[1] = b"<< /Type /Pages /Kids [3 0 R 3 0 R] /Count 2 >>".to_vec();
    for place in [0, 1] {
        let mut editor = DocumentEditor::from_bytes(raw_pdf(&bodies, 0)).expect("open");
        editor
            .add_redaction(0, [10.0, 690.0, 150.0, 720.0], None)
            .expect("mark");
        editor
            .apply_redactions_destructive(Default::default())
            .expect("redact");
        let edited = editor.replace_page_text(place, "PUBLIC", "OTHER");
        assert_eq!(edited.expect("edit"), 1);
        let saved = save(&mut editor, true);
        assert_eq!([text_of(&saved, 0), text_of(&saved, 1)], ["OTHER", "OTHER"]);
    }
}

/// A text edit is kept by the redactions that follow it: one of the same page,
/// made before or after the edit and in either of its places, and one of
/// another page.
#[test]
fn test_a_text_edit_outlasts_the_redactions_after_it() {
    let fonts = "/Resources << /Font << /F1 5 0 R >> >>";
    let page =
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {fonts} /Contents 7 0 R >>");
    let more = vec![page.into_bytes(), stream_body("", CONTENT.as_bytes())];
    let mut bodies = one_page_bodies(fonts, CONTENT, HELVETICA, more);
    bodies[1] = b"<< /Type /Pages /Kids [3 0 R 6 0 R 6 0 R] /Count 3 >>".to_vec();
    let redact = |editor: &mut DocumentEditor, page: usize, top: f32| {
        editor
            .add_redaction(page, [10.0, top - 30.0, 150.0, top], Some([1.0, 0.0, 0.0]))
            .expect("mark");
        editor
            .apply_redactions_destructive(Default::default())
            .expect("redact");
    };
    for (edited, redacted) in [(1, 1), (1, 2), (2, 1), (2, 2)] {
        for edits_first in [true, false] {
            let mut editor = DocumentEditor::from_bytes(raw_pdf(&bodies, 0)).expect("open");
            if !edits_first {
                redact(&mut editor, redacted, 720.0);
            }
            let edit = editor.replace_page_text(edited, "PUBLIC", "OTHER");
            assert_eq!(edit.expect("edit"), 1);
            redact(&mut editor, redacted, if edits_first { 720.0 } else { 500.0 });
            redact(&mut editor, 0, 720.0);
            let saved = save(&mut editor, true);
            assert_eq!([0, 1, 2].map(|page| text_of(&saved, page)), ["PUBLIC", "OTHER", "OTHER"]);
            assert_eq!(place_of(b"SECRET", &saved), None);
        }
    }
}

/// What covers a redacted region is no content of the page: a further
/// redaction, of a region that meets a slanted one or one with many decimals,
/// is not refused for it, and draws it again, the overlay text included.
#[test]
fn test_the_cover_of_a_region_does_not_stop_a_redaction_after_a_text_edit() {
    let more = vec![b"<< /Type /Annot /Subtype /Redact /Rect [10 680 150 725] \
          /QuadPoints [12 720 148 724 10 685 146 689] /IC [1 0 0] \
          /OverlayText (OVER) /DA (/Helv 10 Tf 0 g) >>"
        .to_vec()];
    let entries = "/Annots [6 0 R] /Resources << /Font << /F1 5 0 R >> >>";
    let bodies = one_page_bodies(entries, CONTENT, HELVETICA, more);
    let mut editor = DocumentEditor::from_bytes(raw_pdf(&bodies, 0)).expect("open");
    for (rect, text, new_text) in [
        ([20.12345, 600.5, 60.98765, 650.5], "PUBLIC", "FIRST"),
        ([40.0, 640.0, 210.0, 700.0], "FIRST", "SECOND"),
    ] {
        editor
            .add_redaction(0, rect, Some([0.0, 0.0, 1.0]))
            .expect("mark");
        editor
            .apply_redactions_destructive(Default::default())
            .expect("redact");
        let edited = editor.replace_page_text(0, text, new_text);
        assert_eq!(edited.expect("edit"), 1);
    }
    editor
        .apply_redactions_destructive(Default::default())
        .expect("redact again");
    let saved = save(&mut editor, true);
    assert_eq!(text_of(&saved, 0), "OVER\n\n\nSECOND");
    // One filled area for each region.
    assert_eq!(saved.windows(8).filter(|w| w == b"0 0 1 rg").count(), 2);
    assert_eq!(saved.windows(8).filter(|w| w == b"1 0 0 rg").count(), 1);
}

/// A redaction with a smaller margin, here that of a save, leaves away what one
/// with a larger margin took out.
#[test]
fn test_a_redaction_that_takes_less_brings_nothing_back() {
    let entries = "/Resources << /Font << /F1 5 0 R >> >>";
    let bodies = one_page_bodies(entries, CONTENT, HELVETICA, vec![]);
    let mut editor = DocumentEditor::from_bytes(raw_pdf(&bodies, 0)).expect("open");
    editor
        .add_redaction(0, [10.0, 720.0, 150.0, 730.0], None)
        .expect("mark");
    let mut wide = RedactionOptions::default();
    wide.edge_padding = 20.0;
    let report = editor.apply_redactions_destructive(wide).expect("redact");
    assert_eq!(report.glyphs_removed, "SECRET".len());
    editor
        .add_redaction(0, [300.0, 300.0, 310.0, 310.0], None)
        .expect("mark");
    let saved = save(&mut editor, true);
    assert_eq!(text_of(&saved, 0), "PUBLIC");
    assert_eq!(place_of(b"SECRET", &saved), None);
}

/// Each call redacts the pages redacted before again: the page is written the
/// same after one call and after many.
#[test]
fn test_a_page_is_the_same_after_many_redactions() {
    let entries = "/Resources << /Font << /F1 5 0 R >> >>";
    let bodies = one_page_bodies(entries, CONTENT, HELVETICA, vec![]);
    let redacted = |calls: usize| {
        let mut editor = DocumentEditor::from_bytes(raw_pdf(&bodies, 0)).expect("open");
        editor
            .add_redaction(0, [10.0, 690.0, 150.0, 720.0], None)
            .expect("mark");
        for _ in 0..calls {
            editor
                .apply_redactions_destructive(Default::default())
                .expect("redact");
        }
        let saved = save(&mut editor, true);
        let start = place_of(b"stream\n", &saved).expect("the content");
        let end = place_of(b"endstream", &saved).expect("its end");
        String::from_utf8(saved[start..end].to_vec()).expect("operators")
    };
    assert_eq!(redacted(4), redacted(1));
}

/// The text of a page listed twice was edited in both its places, and not
/// alike; then one of them was removed, and the other redacted. A redaction of
/// another page is not refused for the edit that is gone.
#[test]
fn test_an_edit_of_a_removed_place_does_not_stop_a_redaction() {
    let fonts = "/Resources << /Font << /F1 5 0 R >> >>";
    let page =
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {fonts} /Contents 7 0 R >>");
    let more = vec![page.into_bytes(), stream_body("", CONTENT.as_bytes())];
    let mut bodies = one_page_bodies(fonts, CONTENT, HELVETICA, more);
    bodies[1] = b"<< /Type /Pages /Kids [3 0 R 6 0 R 6 0 R] /Count 3 >>".to_vec();
    let mut editor = DocumentEditor::from_bytes(raw_pdf(&bodies, 0)).expect("open");
    for (page, text) in [(1, "ANOTHER"), (2, "OTHER")] {
        let edited = editor.replace_page_text(page, "PUBLIC", text);
        assert_eq!(edited.expect("edit"), 1);
    }
    editor.remove_page(1).expect("remove");
    for page in [1, 0] {
        editor
            .add_redaction(page, [10.0, 690.0, 150.0, 720.0], None)
            .expect("mark");
        editor
            .apply_redactions_destructive(Default::default())
            .expect("redact");
    }
    let saved = save(&mut editor, true);
    assert_eq!([text_of(&saved, 0), text_of(&saved, 1)], ["PUBLIC", "OTHER"]);
}

/// A node whose `/Count` is too large leaves places that hold no page. The
/// page taken out, or extracted, is still the one at the place asked for, and
/// has the resources of its own node.
#[test]
fn test_a_page_is_the_one_at_its_place_after_a_count_that_is_too_large() {
    let node = |entries: &str, page: usize, count: usize| {
        format!(
            "<< /Type /Pages /Parent 2 0 R /Kids [{page} 0 R] /Count {count} \
             /Resources << {entries} >> >>"
        )
        .into_bytes()
    };
    let page = |parent: usize, contents: usize| {
        format!(
            "<< /Type /Page /Parent {parent} 0 R /MediaBox [0 0 612 792] /Contents {contents} 0 R >>"
        )
        .into_bytes()
    };
    let show =
        |text: &str| stream_body("", format!("BT /F1 12 Tf 20 700 Td ({text}) Tj ET").as_bytes());
    let fonts = "/Font << /F1 5 0 R >>";
    let bodies = [
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [6 0 R 7 0 R 8 0 R] /Count 4 >>".to_vec(),
        page(6, 4),
        show("FIRST"),
        HELVETICA.as_bytes().to_vec(),
        node("", 3, 2),
        node(fonts, 9, 1),
        node("", 10, 1),
        page(7, 11),
        page(8, 12),
        show("SECOND"),
        show("THIRD"),
    ];
    let shown = |saved: &[u8]| {
        ["FIRST", "SECOND", "THIRD"].map(|text| place_of(text.as_bytes(), saved).is_some())
    };
    let fonts_of = |saved: &[u8], page: usize| {
        let document = PdfDocument::from_bytes(saved.to_vec()).expect("open the saved file");
        let chars = document.extract_chars(page).expect("characters");
        chars.into_iter().map(|c| c.font_name).collect::<Vec<_>>()
    };
    let helvetica = vec!["Helvetica".to_string(); "SECOND".len()];

    let mut editor = DocumentEditor::from_bytes(raw_pdf(&bodies, 0)).expect("open");
    let last = editor.current_page_count() - 1;
    let extracted = |editor: &mut DocumentEditor, page| {
        let file = editor.extract_pages_to_bytes(&[page]).expect("extract");
        let mut again = DocumentEditor::from_bytes(file).expect("open the extracted file");
        save(&mut again, true)
    };
    let second = extracted(&mut editor, last - 1);
    assert_eq!(text_of(&second, 0), "SECOND");
    assert_eq!(fonts_of(&second, 0), helvetica);

    editor.remove_page(last).expect("remove");
    let saved = save(&mut editor, true);
    assert_eq!(shown(&saved), [true, true, false]);
    assert_eq!(fonts_of(&saved, 1), helvetica);
}
