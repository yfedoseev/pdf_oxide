//! What a redaction removes is gone from the saved file whatever else was
//! edited in the session and however the file writes the parts it touches
//! (ISO 32000-1:2008 §12.5.6.23), and nothing outside the region changes.

mod common;

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::Object;
use pdf_oxide::redaction::RedactionOptions;
use pdf_oxide::PdfDocument;

const REGION: [f32; 4] = [60.0, 690.0, 400.0, 715.0];

/// One page of `content`; `catalog` and `page` are entries of those two, and
/// `objects` are numbered from 6. Object 5 is a font, `/F1`; `/T3`, when the content shows it, is object 6.
fn file(content: &str, catalog: &str, page: &str, objects: &[Vec<u8>]) -> Vec<u8> {
    let type3 = if content.contains("/T3") {
        "/T3 6 0 R"
    } else {
        ""
    };
    let mut all: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, format!("<< /Type /Catalog /Pages 2 0 R {catalog} >>").into_bytes()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R {page} \
                 /Resources << /Font << /F1 5 0 R {type3} >> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ];
    for (n, body) in (6..).zip(objects) {
        all.push((n, 0, body.clone()));
    }
    common::build_pdf_from_objects(&all)
}

/// Every string and decoded stream of the file.
fn everything(pdf: Vec<u8>) -> String {
    fn walk(o: &Object, out: &mut Vec<u8>) {
        match o {
            Object::String(s) => out.extend(s.iter().chain(b"\n")),
            Object::Array(a) => a.iter().for_each(|o| walk(o, out)),
            Object::Dictionary(d) => d.values().for_each(|o| walk(o, out)),
            Object::Stream { dict, .. } => {
                dict.values().for_each(|o| walk(o, out));
                out.extend(o.decode_stream_data().expect("decodes"));
                out.push(b'\n');
            },
            _ => {},
        }
    }
    let doc = PdfDocument::from_bytes(pdf).expect("the saved file opens");
    let mut out = Vec::new();
    for id in doc.all_object_ids() {
        if let Ok(o) = doc.load_object(pdf_oxide::object::ObjectRef::new(id, 0)) {
            walk(&o, &mut out);
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn redacted(pdf: Vec<u8>, region: [f32; 4]) -> pdf_oxide::Result<String> {
    let mut editor = DocumentEditor::from_bytes(pdf)?;
    editor.add_redaction(0, region, None)?;
    editor.apply_redactions_destructive(RedactionOptions::default())?;
    Ok(everything(editor.save_to_bytes()?))
}

const LINES: &str = "BT /F1 12 Tf 72 700 Td (hidden) Tj ET BT /F1 12 Tf 72 600 Td (kept) Tj ET";

fn form_xobject(content: &str, resources: &str) -> Vec<u8> {
    common::stream_body(
        &format!("/Type /XObject /Subtype /Form /BBox [0 0 200 15] /Resources << {resources} >>"),
        content.as_bytes(),
    )
}

#[test]
fn test_a_redaction_added_after_an_apply_is_applied_too() {
    let two = "BT /F1 12 Tf 72 700 Td (FIRST) Tj ET BT /F1 12 Tf 72 600 Td (SECOND) Tj ET \
               BT /F1 12 Tf 72 500 Td (kept) Tj ET";
    let mut editor = DocumentEditor::from_bytes(file(two, "", "", &[])).unwrap();
    editor.add_redaction(0, REGION, None).unwrap();
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .unwrap();
    editor
        .add_redaction(0, [60.0, 590.0, 400.0, 615.0], None)
        .unwrap();
    editor.apply_page_redactions(0).unwrap();
    let all = everything(editor.save_to_bytes().unwrap());
    assert!(!all.contains("FIRST") && !all.contains("SECOND"), "{all}");
    assert!(all.contains("kept"), "{all}");
}

/// A region that is only added covers the page; asking for it to be applied,
/// before or after it is added, removes what it covers.
#[test]
fn test_an_added_region_covers_and_an_applied_one_removes() {
    let saved = |edit: &dyn Fn(&mut DocumentEditor)| {
        let mut editor = DocumentEditor::from_bytes(file(LINES, "", "", &[])).unwrap();
        edit(&mut editor);
        everything(editor.save_to_bytes().unwrap())
    };
    let add = |e: &mut DocumentEditor| e.add_redaction(0, REGION, None).unwrap();
    assert!(saved(&add).contains("hidden"));
    for removed in [
        saved(&|e| {
            add(e);
            e.apply_page_redactions(0).unwrap();
        }),
        saved(&|e| {
            e.apply_page_redactions(0).unwrap();
            add(e);
        }),
        saved(&|e| {
            add(e);
            e.apply_all_redactions().unwrap();
        }),
    ] {
        assert!(!removed.contains("hidden") && removed.contains("kept"), "{removed}");
    }
}

#[test]
fn test_an_image_moved_on_a_redacted_page_brings_no_text_back() {
    let content = "BT /F1 12 Tf 72 700 Td (SECRET) Tj ET q 50 0 0 50 72 400 cm /Im0 Do Q";
    let image = common::stream_body(
        "/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
         /BitsPerComponent 8",
        b"\x80",
    );
    let objects = vec![
        (1u32, 0u16, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources \
              << /Font << /F1 5 0 R >> /XObject << /Im0 6 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
        (6, 0, image),
    ];
    let mut editor = DocumentEditor::from_bytes(common::build_pdf_from_objects(&objects)).unwrap();
    editor.add_redaction(0, REGION, None).unwrap();
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .unwrap();
    let moved = editor.reposition_image(0, "Im0", 200.0, 300.0);
    // Refused, or both edits are in the file.
    let saved = moved.and_then(|()| editor.save_to_bytes());
    if let Ok(saved) = saved {
        let all = everything(saved);
        assert!(!all.contains("SECRET"), "{all}");
        assert!(all.contains("200.000000 300.000000 cm"), "{all}");
    }
}

#[test]
fn test_a_flattened_form_does_not_paint_a_redacted_field_back() {
    let look = form_xobject("BT /F1 9 Tf 2 2 Td (SECRET-LOOK) Tj ET", "/Font << /F1 5 0 R >>");
    let widget = "<< /Type /Annot /Subtype /Widget /FT /Tx /T (Name) /V (SECRET) \
                  /Rect [70 695 200 710] /P 3 0 R /AP << /N 6 0 R >> >>";
    for (annots, fields) in [("7 0 R", "7 0 R"), (widget, "")] {
        let pdf = file(
            LINES,
            &format!("/AcroForm << /Fields [{fields}] >>"),
            &format!("/Annots [{annots}]"),
            &[look.clone(), widget.as_bytes().to_vec()],
        );
        let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
        editor.add_redaction(0, REGION, None).unwrap();
        editor
            .apply_redactions_destructive(RedactionOptions::default())
            .unwrap();
        editor.flatten_forms().unwrap();
        let all = everything(editor.save_to_bytes().unwrap());
        assert!(!all.contains("SECRET"), "{annots}: {all}");
    }
}

#[test]
fn test_the_redaction_annotation_and_its_popup_leave_the_file() {
    let mark = b"<< /Type /Annot /Subtype /Redact /Rect [60 690 400 715] /P 3 0 R \
                 /Contents (remove SECRET-A) /Popup 7 0 R >>"
        .to_vec();
    let popup = b"<< /Type /Annot /Subtype /Popup /Parent 6 0 R /Rect [420 690 500 715] \
                  /Contents (SECRET-B) >>"
        .to_vec();
    let pdf = file(LINES, "", "/Annots [6 0 R 7 0 R]", &[mark, popup]);
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .unwrap();
    let all = everything(editor.save_to_bytes().unwrap());
    assert!(!all.contains("hidden") && !all.contains("SECRET"), "{all}");
    assert!(all.contains("kept"), "{all}");
}

#[test]
fn test_an_appearance_drawn_through_another_form_goes_with_its_widget() {
    let outer = form_xobject("/Fm0 Do", "/XObject << /Fm0 7 0 R >>");
    let inner = form_xobject("BT /F1 9 Tf 2 2 Td (SECRET) Tj ET", "/Font << /F1 5 0 R >>");
    let widget = b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (Name) /Rect [70 695 200 710] \
                   /P 3 0 R /AP << /N 6 0 R >> >>"
        .to_vec();
    let pdf = file(
        LINES,
        "/AcroForm << /Fields [8 0 R] >>",
        "/Annots [8 0 R]",
        &[outer, inner, widget],
    );
    let all = redacted(pdf, REGION).unwrap();
    assert!(!all.contains("SECRET"), "{all}");
}

#[test]
fn test_an_annotation_is_found_wherever_its_rectangle_is_written() {
    for rect in ["6 0 R", "[70 7 0 R 200 710]"] {
        for kind in [
            "/FreeText /Contents (SECRET)",
            "/Widget /FT /Tx /T (Name) /V (SECRET)",
        ] {
            let annot =
                format!("<< /Type /Annot /Subtype {kind} /Rect {rect} /P 3 0 R >>").into_bytes();
            let pdf = file(
                LINES,
                "/AcroForm << /Fields [8 0 R] >>",
                "/Annots [8 0 R]",
                &[b"[70 695 200 710]".to_vec(), b"695".to_vec(), annot],
            );
            let all = redacted(pdf, REGION).unwrap();
            assert!(!all.contains("SECRET"), "{rect} {kind}: {all}");
        }
    }
}

/// Text after a removed show keeps its place: a show without a move begins where
/// the one before it ends (§9.4.4), and `Td` starts from the line the text object is
/// on (§9.4.2). On the line of the removed text it goes back to the edge of the
/// region, here by the character spacing, as its distance would tell a width.
#[test]
fn test_text_beside_what_is_removed_stays_in_place() {
    let place = |pdf: Vec<u8>, word: &str| {
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        let chars = doc.extract_chars(0).unwrap();
        let text: String = chars.iter().map(|c| c.char).collect();
        let at = text
            .find(word)
            .unwrap_or_else(|| panic!("{word} in {text}"));
        (chars[at].bbox.x, chars[at].bbox.y)
    };
    for (content, word, back) in [
        ("[(Name )(SECRET)( tail)] TJ 0 -14 Td [(next)] TJ", "next", 0.0),
        ("[(SECRET)] TJ [(tail)] TJ", "tail", 0.0),
        ("(SECRET) Tj [(tail)] TJ", "tail", 0.0),
        ("14 TL (SECRET) Tj T* [(next)] TJ", "next", 0.0),
        ("14 TL 3 1 (SECRET) \" [(tail)] TJ", "tail", 0.99),
    ] {
        let page = format!("BT /F1 12 Tf 72 700 Td {content} ET");
        let pdf = file(&page, "", "", &[]);
        let before = place(pdf.clone(), word);
        // The region over the word SECRET alone.
        let doc = PdfDocument::from_bytes(pdf.clone()).unwrap();
        let chars = doc.extract_chars(0).unwrap();
        let text: String = chars.iter().map(|c| c.char).collect();
        let at = text.find("SECRET").unwrap();
        let (first, last) = (chars[at].bbox, chars[at + 5].bbox);
        let region = [
            first.x + 0.5,
            first.y - 1.0,
            last.x + last.width - 0.5,
            first.y + 9.0,
        ];
        let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
        editor.add_redaction(0, region, None).unwrap();
        editor
            .apply_redactions_destructive(RedactionOptions::default())
            .unwrap();
        let saved = editor.save_to_bytes().unwrap();
        assert!(!everything(saved.clone()).contains("SECRET"), "{content}");
        let after = place(saved, word);
        assert!(
            (before.0 - back - after.0).abs() < 0.01 && (before.1 - after.1).abs() < 0.01,
            "{content}: {before:?} then {after:?}"
        );
    }
}

/// Two pages show one content stream; redacting the first leaves the second
/// as it was.
#[test]
fn test_a_page_that_shares_the_redacted_stream_keeps_it() {
    for contents in ["4 0 R", "[4 0 R]", "7 0 R"] {
        let page = |c: &str| {
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {c} \
                 /Resources << /Font << /F1 5 0 R >> >> >>"
            )
            .into_bytes()
        };
        let pdf = common::build_pdf_from_objects(&[
            (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>".to_vec()),
            (3, 0, page("4 0 R")),
            (4, 0, common::stream_body("", LINES.as_bytes())),
            (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
            (6, 0, page(contents)),
            (7, 0, b"[4 0 R]".to_vec()),
        ]);
        let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
        editor.add_redaction(0, REGION, None).unwrap();
        editor
            .apply_redactions_destructive(RedactionOptions::default())
            .unwrap();
        let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
        assert!(!doc.extract_text(0).unwrap().contains("hidden"), "{contents}");
        assert!(doc.extract_text(1).unwrap().contains("hidden"), "{contents}");
    }
}

/// `/ActualText` in a property list (§14.6.2) goes from every page that was
/// redacted, whether the list is in the page's own resources or inherited.
#[test]
fn test_replacement_text_in_a_shared_or_inherited_property_list_goes() {
    let marked = |n: usize| {
        format!("/Span /MC{n} BDC BT /F1 12 Tf 72 700 Td (hidden) Tj ET EMC").into_bytes()
    };
    for (pages, own) in [("/Resources 8 0 R", ""), ("", "/Resources 8 0 R")] {
        let page = |c: u32| {
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {c} 0 R {own} >>"
            )
            .into_bytes()
        };
        let pdf = common::build_pdf_from_objects(&[
            (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
            (
                2,
                0,
                format!("<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 {pages} >>").into_bytes(),
            ),
            (3, 0, page(4)),
            (4, 0, common::stream_body("", &marked(0))),
            (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
            (6, 0, page(7)),
            (7, 0, common::stream_body("", &marked(1))),
            (8, 0, b"<< /Font << /F1 5 0 R >> /Properties 9 0 R >>".to_vec()),
            (
                9,
                0,
                b"<< /MC0 << /ActualText (SECRET-ONE) >> /MC1 << /ActualText (SECRET-TWO) >> >>"
                    .to_vec(),
            ),
        ]);
        let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
        for page in [0, 1] {
            editor.add_redaction(page, REGION, None).unwrap();
        }
        editor
            .apply_redactions_destructive(RedactionOptions::default())
            .unwrap();
        let all = everything(editor.save_to_bytes().unwrap());
        assert!(!all.contains("SECRET"), "{pages}{own}: {all}");
    }
}

/// The marked-content identifier can stand in the named list (§14.7.4.2).
#[test]
fn test_an_element_named_through_a_property_list_loses_its_text() {
    let content = "/Span /MC0 BDC BT /F1 12 Tf 72 700 Td (hidden) Tj ET EMC";
    let pdf = common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources \
              << /Font << /F1 5 0 R >> /Properties << /MC0 << /MCID 0 >> >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
        (6, 0, b"<< /Type /StructTreeRoot /K 7 0 R >>".to_vec()),
        (
            7,
            0,
            b"<< /Type /StructElem /S /Span /P 6 0 R /Pg 3 0 R /K 0 /ActualText (SECRET) >>"
                .to_vec(),
        ),
    ]);
    let all = redacted(pdf, REGION).unwrap();
    assert!(!all.contains("SECRET"), "{all}");
}

/// Two boxes share their appearance streams; redacting one leaves the other
/// its own.
#[test]
fn test_a_shared_appearance_stays_with_the_widget_that_is_kept() {
    let widget = |name: &str, y: u32| {
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Btn /T ({name}) /AS /On /V /On \
             /Rect [70 {y} 85 {}] /P 3 0 R /AP << /N << /On 6 0 R >> >> >>",
            y + 15
        )
        .into_bytes()
    };
    let pdf = file(
        LINES,
        "/AcroForm << /Fields [7 0 R 8 0 R] >>",
        "/Annots [7 0 R 8 0 R]",
        &[
            form_xobject("0 0 15 15 re f % the look", ""),
            widget("One", 695),
            widget("Two", 500),
        ],
    );
    let all = redacted(pdf, REGION).unwrap();
    assert!(all.contains("Two") && !all.contains("One"), "{all}");
    assert!(all.contains("0 0 15 15 re"), "{all}");
}
