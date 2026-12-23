//! What a redaction removes from a page can be in the file again (ISO
//! 32000-1:2008 §12.5.6.23 asks for all of it to go): in the XFA form
//! (§12.7.8), in a widget written inside the page's `/Annots`, in the
//! replacement text of a structure element written inside its parent
//! (§14.9.3-4), and in a Type 3 glyph drawn far from its baseline (§9.6.5).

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

#[test]
fn test_a_redacted_form_loses_its_xfa_copy() {
    let packets = [
        common::stream_body("", b"<xfa:data><Name>SECRET</Name></xfa:data>"),
        b"[(datasets) 6 0 R]".to_vec(),
        b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (Name) /V (SECRET) /Rect [70 695 200 710] /P 3 0 R >>".to_vec(),
        b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (Other) /V (OTHER) /Rect [70 500 200 520] /P 3 0 R >>".to_vec(),
    ];
    for xfa in ["7 0 R", "[(datasets) 6 0 R]", "6 0 R"] {
        let pdf = file(
            LINES,
            &format!("/AcroForm << /Fields [8 0 R 9 0 R] /XFA {xfa} >>"),
            "/Annots [8 0 R 9 0 R]",
            &packets,
        );
        assert!(everything(pdf.clone()).contains("SECRET"));
        let all = redacted(pdf, REGION).unwrap();
        assert!(!all.contains("SECRET"), "{xfa}: {all}");
        assert!(all.contains("OTHER") && all.contains("kept"), "{xfa}: {all}");
    }
}

#[test]
fn test_a_widget_written_inside_the_page_is_redacted() {
    let widget = |extra: &str, y: u32| {
        format!(
            "<< /Type /Annot /Subtype /Widget {extra} /Rect [70 {y} 200 {}] /P 3 0 R \
             /AP << /N 6 0 R >> >>",
            y + 15
        )
    };
    let look = common::stream_body(
        "/Type /XObject /Subtype /Form /BBox [0 0 130 15]",
        b"BT /F1 9 Tf 2 2 Td (SECRET-LOOK) Tj ET",
    );
    // A field and widget in one, and a widget of a field that is an object.
    let one = widget("/FT /Tx /T (Name) /V (SECRET)", 695);
    let two = widget("/Parent 7 0 R", 695);
    let field = b"<< /FT /Tx /T (Name) /V (SECRET) >>".to_vec();
    for (under, form) in [(one, "/Fields []"), (two, "/Fields [7 0 R]")] {
        let far = "<< /Type /Annot /Subtype /Widget /FT /Tx /T (Far) /V (OTHER) \
                   /Rect [70 500 200 520] >>";
        let pdf = file(
            LINES,
            &format!("/AcroForm << {form} >>"),
            &format!("/Annots [{under} {far}]"),
            &[look.clone(), field.clone()],
        );
        let all = redacted(pdf, REGION).unwrap();
        assert!(!all.contains("SECRET"), "{form}: {all}");
        assert!(all.contains("OTHER"), "{form}: {all}");
    }
}

#[test]
fn test_the_replacement_text_of_an_element_inside_its_parent_goes() {
    let content = "/P << /MCID 0 >> BDC BT /F1 12 Tf 72 700 Td (hidden) Tj ET EMC \
                   /P << /MCID 1 >> BDC BT /F1 12 Tf 72 600 Td (kept) Tj ET EMC";
    let element = |mcid: u32, word: &str| {
        format!(
            "<< /Type /StructElem /S /Span /Pg 3 0 R /K {mcid} /ActualText ({word}-ACTUAL) \
             /Alt ({word}-ALT) /E ({word}-E) /T ({word}-T) >>"
        )
    };
    let kids = format!("[{} {}]", element(0, "SECRET"), element(1, "OTHER"));
    for direct in [true, false] {
        let k = if direct { kids.as_str() } else { "8 0 R" };
        let pdf = file(
            content,
            "/MarkInfo << /Marked true >> /StructTreeRoot 6 0 R",
            "/StructParents 0",
            &[
                b"<< /Type /StructTreeRoot /K 7 0 R >>".to_vec(),
                format!("<< /Type /StructElem /S /P /P 6 0 R /T (SECRET-ABOVE) /K {k} >>")
                    .into_bytes(),
                kids.clone().into_bytes(),
            ],
        );
        let all = redacted(pdf, REGION).unwrap();
        assert!(!all.contains("SECRET"), "{direct}: {all}");
        for kept in ["OTHER-ACTUAL", "OTHER-ALT", "OTHER-E", "OTHER-T"] {
            assert!(all.contains(kept), "{direct} {kept}: {all}");
        }
    }
}

/// A Type 3 font of glyphs `a` and `b`, both of `width`.
fn drawn(font_box: &str, a: &str, b: &str) -> Vec<Vec<u8>> {
    vec![
        format!(
            "<< /Type /Font /Subtype /Type3 /FontBBox {font_box} /FontMatrix [1 0 0 1 0 0] \
             /FirstChar 97 /LastChar 98 /Widths [100 100] /Resources << >> \
             /Encoding << /Type /Encoding /Differences [97 /a /b] >> \
             /CharProcs << /a 7 0 R /b 8 0 R >> >>"
        )
        .into_bytes(),
        common::stream_body("", a.as_bytes()),
        common::stream_body("", b.as_bytes()),
    ]
}

/// The baseline is at y = 600 and `a` is inked from 660 to 700.
#[test]
fn test_a_type3_glyph_is_redacted_where_it_is_drawn() {
    let tall = "100 0 0 60 100 100 d1 0 60 100 40 re f";
    let low = "100 0 0 0 100 10 d1 0 0 100 10 re f";
    let content = "BT /T3 1 Tf 60 600 Td (ab) Tj ET";
    let over_a = [70.0, 670.0, 150.0, 690.0];
    let shown = |font: Vec<Vec<u8>>, region| {
        let mut editor = DocumentEditor::from_bytes(file(content, "", "", &font)).unwrap();
        editor.add_redaction(0, region, None).unwrap();
        editor.apply_redactions_destructive(RedactionOptions::default())?;
        let saved = PdfDocument::from_bytes(editor.save_to_bytes()?)?;
        saved.extract_text(0).map(|t| t.trim().to_string())
    };
    assert_eq!(shown(drawn("[0 0 0 0]", tall, low), over_a).unwrap(), "b");
    // Without a box of its own a glyph is held to the font's.
    let bare = "100 0 d0 0 60 100 40 re f";
    assert_eq!(shown(drawn("[0 0 100 100]", bare, low), over_a).unwrap(), "b");
    // With neither, where it is drawn is not known: refused.
    assert!(shown(drawn("[0 0 0 0]", bare, low), over_a).is_err());
    // White space before the description says nothing about it.
    let late = format!("{}{bare}", " ".repeat(600));
    assert!(shown(drawn("[0 0 0 0]", &late, low), over_a).is_err());
    // A code the differences leave to the base encoding draws a glyph too.
    let mut based = drawn("[0 0 0 0]", bare, low);
    based[0] = String::from_utf8(based[0].clone())
        .unwrap()
        .replace("/Differences [97 /a /b]", "/BaseEncoding /WinAnsiEncoding /Differences [98 /b]")
        .into_bytes();
    assert!(shown(based, over_a).is_err());
    // A box out of a number's range is no box beside the baseline.
    let huge = "100 0 0 0 99999999999999999999999999999999999999 99999999999999999999999999999999999999 d1 0 60 100 40 re f";
    assert_ne!(shown(drawn("[0 0 0 0]", huge, low), over_a).ok().as_deref(), Some("ab"));
    // A blank glyph has nothing to say.
    assert_eq!(shown(drawn("[0 0 0 0]", tall, "100 0 d0"), over_a).unwrap(), "b");
}

#[test]
fn test_sanitizing_reaches_every_object_that_carries_metadata_or_a_file() {
    let xmp = |word: &str| common::stream_body("/Type /Metadata /Subtype /XML", word.as_bytes());
    let objects = [
        // 6: a form with metadata, private data and an associated file.
        common::stream_body(
            "/Type /XObject /Subtype /Form /BBox [0 0 9 9] /Metadata 7 0 R \
             /PieceInfo << /App << /Private (SECRET-PIECE) >> >> /AF [8 0 R]",
            b"0 0 9 9 re f",
        ),
        xmp("SECRET-XMP"),
        b"<< /Type /Filespec /F (a.txt) /EF << /F 9 0 R >> >>".to_vec(),
        common::stream_body("/Type /EmbeddedFile", b"SECRET-FILE"),
        // 10: a structure element with a file of its own.
        b"<< /Type /StructTreeRoot /K 11 0 R >>".to_vec(),
        b"<< /Type /StructElem /S /P /P 10 0 R /AF 12 0 R /Alt (KEPT-ALT) >>".to_vec(),
        b"<< /Type /Filespec /F (b.txt) /EF << /F 13 0 R >> >>".to_vec(),
        common::stream_body("/Type /EmbeddedFile", b"SECRET-ELEMENT-FILE"),
        common::stream_body("", b"<template><script>SECRET-SCRIPT</script></template>"),
        // 15: resources named like the keys that go.
        b"<< /AF 5 0 R /Metadata 5 0 R /PieceInfo 5 0 R >>".to_vec(),
        b"<< /Type /ExtGState /Font [5 0 R 9] /Names 15 0 R >>".to_vec(),
    ];
    let pdf = file(
        LINES,
        "/PieceInfo << /App << /Private (SECRET-CATALOG) >> >> /StructTreeRoot 10 0 R \
         /AcroForm << /Fields [] /XFA 14 0 R >> /Extra [6 0 R 16 0 R]",
        "",
        &objects,
    );
    assert_eq!(everything(pdf.clone()).matches("SECRET").count(), 6);

    let mut editor = DocumentEditor::from_bytes(pdf.clone()).unwrap();
    editor
        .sanitize_document(RedactionOptions::default())
        .unwrap();
    let saved = editor.save_to_bytes().unwrap();
    let all = everything(saved.clone());
    assert!(!all.contains("SECRET"), "{all}");
    assert!(all.contains("KEPT-ALT") && all.contains("kept"));
    let doc = PdfDocument::from_bytes(saved).unwrap();
    let named = doc.all_object_ids().into_iter().any(|id| {
        doc.load_object(pdf_oxide::object::ObjectRef::new(id, 0))
            .ok()
            .and_then(|o| {
                o.as_dict().map(|d| {
                    ["AF", "Metadata", "PieceInfo"]
                        .iter()
                        .all(|k| d.contains_key(*k))
                })
            })
            .unwrap_or(false)
    });
    assert!(named, "a font may be called /AF");

    // Each part goes only when its option asks for it.
    let mut off = RedactionOptions::default();
    off.scrub_metadata = false;
    off.remove_embedded_files = false;
    off.remove_javascript = false;
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor.sanitize_document(off).unwrap();
    let all = everything(editor.save_to_bytes().unwrap());
    assert_eq!(all.matches("SECRET").count(), 6, "{all}");
}

/// §12.7.3.1, Table 220: a script on the field a merged page's widget belongs
/// to is on no page and no annotation.
#[test]
fn test_sanitizing_reaches_the_parent_field_of_a_merged_widget() {
    let form = file(
        LINES,
        "/AcroForm << /Fields [6 0 R] >>",
        "/Annots [7 0 R]",
        &[
            b"<< /FT /Tx /T (Parent) /V (KEPT-VALUE) /Kids [7 0 R] /AA << /K 8 0 R >> >>".to_vec(),
            b"<< /Type /Annot /Subtype /Widget /T (kid) /Parent 6 0 R /Rect [70 500 200 520] /P 3 0 R >>"
                .to_vec(),
            b"<< /S /JavaScript /JS (SECRET-SCRIPT) >>".to_vec(),
        ],
    );
    let merged = |sanitize: bool| {
        let mut editor = DocumentEditor::from_bytes(file(LINES, "", "", &[])).unwrap();
        editor.merge_from_bytes(&form).unwrap();
        if sanitize {
            editor
                .sanitize_document(RedactionOptions::default())
                .unwrap();
        }
        everything(editor.save_to_bytes().unwrap())
    };
    assert!(merged(false).contains("SECRET-SCRIPT"));
    let all = merged(true);
    assert!(!all.contains("SECRET-SCRIPT"), "{all}");
    assert!(all.contains("KEPT-VALUE"), "{all}");
}
