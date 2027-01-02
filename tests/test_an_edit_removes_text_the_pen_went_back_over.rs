//! The page editor takes an element away by its box. Glyphs that the pen went back over
//! after drawing them (ISO 32000-1:2008 §9.4.3) are part of the element, and go with it.

mod common;

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

fn text_left(content: &str) -> String {
    text_left_in(common::one_page(content))
}

/// What the page of `file` still shows once each of its texts was removed.
fn text_left_in(file: Vec<u8>) -> String {
    let mut editor = DocumentEditor::from_bytes(file).expect("opened");
    let mut page = editor.get_page(0).expect("a page");
    let texts: Vec<_> = page.find_text(|text| !text.text().trim().is_empty());
    let ids: Vec<_> = texts.iter().map(|text| text.id()).collect();
    for id in ids {
        page.remove_element(id);
    }
    editor.save_page(page).expect("staged");
    let saved = editor.save_to_bytes().expect("saved");
    let document = PdfDocument::from_bytes(saved).expect("opened again");
    document.extract_text(0).expect("text")
}

#[test]
fn test_removed_text_goes_whole_wherever_the_pen_was_left() {
    for back in ["0", "3000", "9000", "90000"] {
        let content = format!("BT /F1 12 Tf 200 500 Td [(Account 12345) {back} (*)] TJ ET");
        assert_eq!(text_left(&content), "", "{back}");
    }
}

/// Many producers close each run by a step back over its last glyph, or a blank.
#[test]
fn test_removed_text_goes_with_the_last_glyph_the_pen_went_back_over() {
    for shown in [
        "[(Account 12345) 556]",
        "[(Account 12345) 600]",
        "[(Account 12345 ) 900]",
        "[(Account 12345 ) 278]",
        "[(5) 600]",
    ] {
        let content = format!("BT /F1 12 Tf 200 500 Td {shown} TJ ET");
        assert_eq!(text_left(&content), "", "{shown}");
    }
}

/// The text of another line stays.
#[test]
fn test_the_line_below_stays_when_text_with_a_step_back_is_removed() {
    let shown = "BT /F1 12 Tf 200 500 Td [(Account 12345) 600] TJ ET \
                 BT /F1 12 Tf 200 460 Td (Total) Tj ET";
    let mut editor = DocumentEditor::from_bytes(common::one_page(shown)).expect("opened");
    let mut page = editor.get_page(0).expect("a page");
    let ids: Vec<_> = page
        .find_text_containing("Account")
        .iter()
        .map(|text| text.id())
        .collect();
    assert_eq!(ids.len(), 1);
    page.remove_element(ids[0]);
    editor.save_page(page).expect("staged");
    let saved = editor.save_to_bytes().expect("saved");
    let document = PdfDocument::from_bytes(saved).expect("opened again");
    assert_eq!(document.extract_text(0).expect("text").trim(), "Total");
}

/// The editor has the same pieces of text as the page's reading, a step back over a blank
/// between two of them or not.
#[test]
fn test_the_editor_groups_text_as_the_page_is_read() {
    let shown = "BT /F1 12 Tf 200 500 Td [(Account ) 278] TJ ET \
                 BT /F1 12 Tf 1 0 0 1 242.696 500 Tm (12345) Tj ET";
    let file = common::one_page(shown);
    let document = PdfDocument::from_bytes(file.clone()).expect("opened");
    let read = document.extract_spans(0).expect("spans");
    let read: Vec<_> = read.iter().map(|span| span.text.clone()).collect();
    assert_eq!(read, ["Account 12345"]);
    let mut editor = DocumentEditor::from_bytes(file).expect("opened");
    let page = editor.get_page(0).expect("a page");
    let texts: Vec<_> = page.find_text(|_| true);
    let texts: Vec<_> = texts.iter().map(|text| text.text().to_string()).collect();
    assert_eq!(texts, read);
}

/// On turned and mirrored text, and on a page shown turned, the glyph goes too.
#[test]
fn test_turned_text_goes_with_its_last_glyph() {
    for matrix in ["1 0 0 1", "0 1 -1 0", "0 -1 1 0", "-1 0 0 -1", "-1 0 0 1"] {
        for entries in ["", "/Rotate 90", "/Rotate 180", "/Rotate 270"] {
            let shown = format!("BT /F1 12 Tf {matrix} 300 300 Tm [(Account 12345) 600] TJ ET");
            let file = common::sized_page(&shown, (600.0, 800.0), entries, "", &[]);
            assert_eq!(text_left_in(file), "", "{matrix} {entries}");
        }
    }
}

/// What the page that shows `shown` still says once its text `text` was removed.
fn text_without(text: &str, shown: &str) -> String {
    let mut editor = DocumentEditor::from_bytes(common::one_page(shown)).expect("opened");
    let mut page = editor.get_page(0).expect("a page");
    let found = page.find_text(|element| element.text().trim() == text);
    let ids: Vec<_> = found.iter().map(|element| element.id()).collect();
    let all: Vec<_> = page.find_text(|_| true);
    let all: Vec<_> = all
        .iter()
        .map(|element| element.text().to_string())
        .collect();
    assert_eq!(ids.len(), 1, "{text} in {all:?}");
    page.remove_element(ids[0]);
    editor.save_page(page).expect("staged");
    let saved = editor.save_to_bytes().expect("saved");
    let document = PdfDocument::from_bytes(saved).expect("opened again");
    document.extract_text(0).expect("text").trim().to_string()
}

/// Letters spaced so far apart that others stand between them are texts of their own, and
/// each goes with its own glyph only.
#[test]
fn test_each_piece_of_spaced_letters_goes_alone() {
    let shown = "BT /F1 12 Tf 20 Tc 200 500 Td [(ABC) 2400] TJ ET \
                 BT /F1 12 Tf 0 Tc 214 500 Td (x) Tj 28 0 Td (y) Tj ET";
    let left = |text| {
        let left = text_without(text, shown);
        left.split_whitespace().collect::<String>()
    };
    assert_eq!(left("A x"), "ByC");
    assert_eq!(left("B y"), "AxC");
}

/// The text before a raised figure goes without the glyph that ends the text after it.
#[test]
fn test_the_base_of_a_script_goes_without_the_text_after_it() {
    let shown = "BT /F1 12 Tf 200 500 Td (x) Tj ET BT /F1 7 Tf 206.2 505 Td (2) Tj ET \
                 BT /F1 12 Tf 210.3 500 Td [( = 12345) 600] TJ ET";
    assert_eq!(text_without("x", shown), "2 = 12345");
}

/// Text set with a negative size or scale, which goes back from where it begins, goes too.
#[test]
fn test_text_set_with_a_negative_size_or_scale_goes() {
    let mut left = Vec::new();
    for set in ["", "/F1 -12 Tf", "-100 Tz", "/F1 -12 Tf -100 Tz"] {
        for matrix in [
            "1 0 0 1",
            "0 1 -1 0",
            "0 -1 1 0",
            "-1 0 0 -1",
            "-1 0 0 1",
            "1 0 0 -1",
            "0.8 0.6 -0.6 0.8",
        ] {
            for entries in ["", "/Rotate 90", "/Rotate 180", "/Rotate 270"] {
                for shown in [
                    "(Account 12345) Tj",
                    "[(Account 12345) 600] TJ",
                    "[(Account 12345) 1200] TJ",
                    "[(Account 12345) 8000] TJ",
                    "[(5) 1200] TJ",
                    "[(5) 556 (5) 556] TJ",
                    "[(5) 600 (7) 580 (1) 556] TJ",
                ] {
                    let content = format!("BT /F1 12 Tf {set} {matrix} 300 300 Tm {shown} ET");
                    let file = common::sized_page(&content, (600.0, 800.0), entries, "", &[]);
                    let text = text_left_in(file);
                    if !text.is_empty() {
                        left.push(format!("{text:?}: {set} {matrix} {entries} {shown}"));
                    }
                }
            }
        }
    }
    assert_eq!(left, [""; 0], "{}", left.join("\n"));
}

/// What is put in the place of such a text stands where it stood and the way it did.
#[test]
fn test_text_put_in_place_of_one_set_with_a_negative_size_stands_as_it_did() {
    let place = |file: Vec<u8>| {
        let document = PdfDocument::from_bytes(file).expect("opened");
        let mut chars = document.extract_chars(0).expect("characters");
        // Text up the page is given from the top down.
        if chars[0].char != 'A' {
            chars.reverse();
        }
        let text: String = chars.iter().map(|c| c.char).collect();
        let first = [chars[0].origin_x, chars[0].origin_y];
        let last = [chars[12].origin_x, chars[12].origin_y];
        (text, first, last)
    };
    for set in ["/F1 12 Tf", "/F1 -12 Tf", "-100 Tz", "/F1 -12 Tf -100 Tz"] {
        for matrix in ["1 0 0 1", "0 1 -1 0", "-1 0 0 -1", "0.8 0.6 -0.6 0.8"] {
            let content = format!("BT /F1 12 Tf {set} {matrix} 300 300 Tm (Account 12345) Tj ET");
            let file = common::one_page(&content);
            let mut editor = DocumentEditor::from_bytes(file.clone()).expect("opened");
            let mut page = editor.get_page(0).expect("a page");
            let id = page.find_text(|_| true)[0].id();
            page.set_text(id, "Accounts 1234").expect("set");
            editor.save_page(page).expect("staged");
            let saved = editor.save_to_bytes().expect("saved");
            let (_, first, last) = place(file);
            let (text, new_first, new_last) = place(saved);
            assert_eq!(text, "Accounts 1234", "{set} {matrix}");
            // An "s" is 0.67 narrower than a figure.
            let near = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) < 0.7;
            assert!(near(first, new_first), "{set} {matrix}: {first:?} {new_first:?}");
            assert!(near(last, new_last), "{set} {matrix}: {last:?} {new_last:?}");
        }
    }
}

/// Text that another stands for goes wherever its lines are, in every setting.
#[test]
fn test_replaced_text_set_with_a_negative_size_or_scale_goes() {
    let mut left = Vec::new();
    for set in ["", "/F1 -12 Tf", "-100 Tz", "/F1 -12 Tf -100 Tz"] {
        for matrix in [
            "1 0 0 1",
            "0 1 -1 0",
            "0 -1 1 0",
            "-1 0 0 -1",
            "-1 0 0 1",
            "1 0 0 -1",
            "0.8 0.6 -0.6 0.8",
        ] {
            let content = format!(
                "/Span << /ActualText (Total) >> BDC BT /F1 12 Tf {set} {matrix} 300 300 Tm \
                 (Account) Tj {matrix} 430 460 Tm (12345) Tj ET EMC"
            );
            let file = common::one_page(&content);
            let mut editor = DocumentEditor::from_bytes(file).expect("opened");
            let mut page = editor.get_page(0).expect("a page");
            let id = page.find_text(|_| true)[0].id();
            page.remove_element(id);
            editor.save_page(page).expect("staged");
            let saved = editor.save_to_bytes().expect("saved");
            let document = PdfDocument::from_bytes(saved).expect("opened");
            let chars = document.extract_chars(0).expect("characters");
            let text: String = chars.iter().map(|c| c.char).collect();
            if !text.is_empty() {
                left.push(format!("{text:?}: {set} {matrix}"));
            }
        }
    }
    assert_eq!(left, [""; 0], "{}", left.join("\n"));
}

/// On a page read turned, a mirrored run is where it was drawn too.
#[test]
fn test_mirrored_text_of_a_negative_size_goes_from_a_page_read_turned() {
    let lines = "BT /F1 12 Tf -1 0 0 -1 500 700 Tm (one) Tj -1 0 0 -1 500 680 Tm (two) Tj \
                 -1 0 0 -1 500 660 Tm (three) Tj ET ";
    for mirrored in ["1 0 0 -1", "-1 0 0 1"] {
        let content = format!("{lines}BT /F1 -12 Tf {mirrored} 300 300 Tm (Account 12345) Tj ET");
        let file = common::sized_page(&content, (600.0, 800.0), "/Rotate 180", "", &[]);
        let mut editor = DocumentEditor::from_bytes(file).expect("opened");
        let mut page = editor.get_page(0).expect("a page");
        let id = page.find_text(|text| text.text().contains("Account"))[0].id();
        page.remove_element(id);
        editor.save_page(page).expect("staged");
        let saved = editor.save_to_bytes().expect("saved");
        let document = PdfDocument::from_bytes(saved).expect("opened");
        assert_eq!(document.extract_text(0).expect("text").trim(), "three\ntwo\none", "{mirrored}");
    }
}

/// An area taken out of what is read hides text that goes back from its start.
#[test]
fn test_an_area_hides_text_set_with_a_negative_size() {
    for area in [
        pdf_oxide::geometry::Rect::new(150.0, 390.0, 10.0, 5.0),
        pdf_oxide::geometry::Rect {
            x: 160.0,
            y: 395.0,
            width: -10.0,
            height: -5.0,
        },
    ] {
        let content = "BT /F1 -12 Tf 200 400 Td (Account 12345) Tj ET";
        let document = PdfDocument::from_bytes(common::one_page(content)).expect("opened");
        document.erase_region(0, area).expect("noted");
        assert_eq!(document.extract_text(0).expect("text"), "", "{area:?}");
    }
}
