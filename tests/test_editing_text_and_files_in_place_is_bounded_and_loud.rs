//! Edits made through the structure view touch only the text the closure
//! changed; a replaced code with no text, a font that may lack a glyph, a
//! replaced page and a second save are all handled loudly or idempotently.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::associated_files::AfOwner;
use pdf_oxide::content::{parse_content_stream, Operator, TextElement};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::elements::{ContentElement, FontSpec, StructureElement, TextContent, TextStyle};
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::{
    AFRelationship, EmbeddedFile, RichMediaAnnotation, RichMediaAsset, RichMediaContent,
    ThreeDAnnotation, ThreeDFormat, ThreeDStream,
};
use pdf_oxide::PdfDocument;

const HELVETICA: &str =
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>";

fn page_pdf(contents: &[&str]) -> Vec<u8> {
    let refs: Vec<String> = (0..contents.len())
        .map(|i| format!("{} 0 R", 10 + i))
        .collect();
    let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents [{}] \
                 /Resources << /Font << /F1 5 0 R >> /XObject << /Fm1 6 0 R >> >> >>",
                refs.join(" ")
            )
            .into_bytes(),
        ),
        (5, 0, HELVETICA.as_bytes().to_vec()),
        (
            6,
            0,
            b"<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Length 0 >>\nstream\n\nendstream"
                .to_vec(),
        ),
    ];
    for (i, c) in contents.iter().enumerate() {
        objects.push((10 + i as u32, 0, stream_body("", c.as_bytes())));
    }
    build_pdf_from_objects(&objects)
}

fn shown(bytes: &[u8]) -> Vec<Vec<u8>> {
    let doc = PdfDocument::from_bytes(bytes.to_vec()).expect("opens");
    let content = doc.get_page_content_data(0).expect("content");
    parse_content_stream(&content)
        .expect("parses")
        .into_iter()
        .flat_map(|op| match op {
            Operator::Tj { text } => vec![text],
            Operator::TJ { array } => array
                .into_iter()
                .filter_map(|e| match e {
                    TextElement::String(s) => Some(s),
                    TextElement::Offset(_) => None,
                })
                .collect(),
            _ => Vec::new(),
        })
        .collect()
}

fn edit_text(editor: &mut DocumentEditor, from: &str, to: &str) -> pdf_oxide::Result<()> {
    editor.modify_structure(0, |root| {
        fn walk(children: &mut [ContentElement], from: &str, to: &str, hit: &mut bool) {
            for c in children {
                match c {
                    ContentElement::Text(t) if t.text == from => {
                        t.text = to.to_string();
                        *hit = true;
                    },
                    ContentElement::Structure(s) => walk(&mut s.children, from, to, hit),
                    _ => {},
                }
            }
        }
        let mut hit = false;
        walk(&mut root.children, from, to, &mut hit);
        assert!(hit, "premise: an element holds {from:?}");
        Ok(())
    })
}

const TWO_LINES: &str = "BT /F1 12 Tf 72 700 Td (1) Tj ET BT /F1 12 Tf 72 600 Td (2019) Tj ET";

#[test]
fn test_changing_one_element_does_not_rewrite_the_same_text_inside_another() {
    let mut editor = DocumentEditor::from_bytes(page_pdf(&[TWO_LINES])).expect("open");
    let err = edit_text(&mut editor, "1", "2").expect_err("2019 holds a 1 too");
    assert!(err.to_string().contains("did not change"), "{err}");
    let saved = editor.save_to_bytes().expect("save");
    let strings = shown(&saved);
    assert!(strings.contains(&b"2019".to_vec()), "{strings:?}");
    assert!(strings.contains(&b"1".to_vec()), "{strings:?}");
}

#[test]
fn test_changing_an_element_whose_text_is_nowhere_else_applies() {
    let mut editor = DocumentEditor::from_bytes(page_pdf(&[TWO_LINES])).expect("open");
    edit_text(&mut editor, "2019", "2020").expect("applies");
    let strings = shown(&editor.save_to_bytes().expect("save"));
    assert!(strings.contains(&b"2020".to_vec()) && strings.contains(&b"1".to_vec()));
}

#[test]
fn test_two_elements_with_the_same_text_cannot_become_different_texts() {
    let content = "BT /F1 12 Tf 72 700 Td (7) Tj ET BT /F1 12 Tf 72 600 Td (7) Tj ET";
    let mut editor = DocumentEditor::from_bytes(page_pdf(&[content])).expect("open");
    let err = editor
        .modify_structure(0, |root| {
            let mut n = 0;
            for c in &mut root.children {
                if let ContentElement::Text(t) = c {
                    t.text = if n == 0 { "8".into() } else { "9".into() };
                    n += 1;
                }
            }
            assert_eq!(n, 2, "premise: two elements");
            Ok(())
        })
        .expect_err("first-wins would be silent");
    assert!(err.to_string().contains("different texts"), "{err}");
}

#[test]
fn test_edits_that_would_chain_are_refused() {
    let content = "BT /F1 12 Tf 72 700 Td (A) Tj ET BT /F1 12 Tf 72 600 Td (B) Tj ET";
    let mut editor = DocumentEditor::from_bytes(page_pdf(&[content])).expect("open");
    let err = editor
        .modify_structure(0, |root| {
            for c in &mut root.children {
                if let ContentElement::Text(t) = c {
                    t.text = if t.text == "A" {
                        "B".into()
                    } else {
                        "C".into()
                    };
                }
            }
            Ok(())
        })
        .expect_err("A to B then B to C");
    assert!(err.to_string().contains("chain"), "{err}");
}

#[test]
fn test_a_page_with_several_content_streams_is_edited_across_them() {
    let first = "q 1 0 0 rg 10 10 50 50 re f Q BT /F1 12 Tf 72 700 Td (Alpha) Tj ET";
    let second = "BT /F1 12 Tf 72 600 Td (Beta) Tj ET /Fm1 Do";
    let mut editor = DocumentEditor::from_bytes(page_pdf(&[first, second])).expect("open");
    assert_eq!(
        editor
            .replace_page_text(0, "Beta", "Gamma")
            .expect("replace"),
        1
    );
    let saved = editor.save_to_bytes().expect("save");
    let strings = shown(&saved);
    assert!(strings.contains(&b"Alpha".to_vec()) && strings.contains(&b"Gamma".to_vec()));
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    let ops = parse_content_stream(&doc.get_page_content_data(0).expect("c")).expect("p");
    assert!(ops.iter().any(|o| matches!(o, Operator::Rectangle { .. })));
    assert!(ops
        .iter()
        .any(|o| matches!(o, Operator::Do { name } if name == "Fm1")));
}

#[test]
fn test_a_string_split_across_the_content_stream_boundary_is_not_found() {
    // A token may not span two content streams (§7.8.2); the join puts white
    // space inside the string, so the text is not there to be found.
    let mut editor =
        DocumentEditor::from_bytes(page_pdf(&["BT /F1 12 Tf 72 700 Td (Hel", "lo) Tj ET"]))
            .expect("open");
    assert!(editor.replace_page_text(0, "Hello", "Howdy").is_err());
}

fn replaced_page() -> StructureElement {
    StructureElement {
        structure_type: "Document".to_string(),
        bbox: Rect::new(0.0, 0.0, 612.0, 792.0),
        children: vec![ContentElement::Text(TextContent::new(
            "New",
            Rect::new(72.0, 700.0, 100.0, 12.0),
            FontSpec::helvetica(12.0),
            TextStyle::default(),
        ))],
        reading_order: Some(0),
        alt_text: None,
        language: None,
    }
}

#[test]
fn test_replacing_a_page_and_editing_its_text_in_place_exclude_each_other_in_both_orders() {
    let mut editor = DocumentEditor::from_bytes(page_pdf(&[TWO_LINES])).expect("open");
    editor.replace_page_text(0, "2019", "2020").expect("patch");
    assert!(editor.set_page_content(0, replaced_page()).is_err());

    let mut editor = DocumentEditor::from_bytes(page_pdf(&[TWO_LINES])).expect("open");
    editor
        .set_page_content(0, replaced_page())
        .expect("replace");
    assert!(editor.replace_page_text(0, "2019", "2020").is_err());
}

/// A page with a pending destructive redaction over its first line.
fn redacted_editor() -> DocumentEditor {
    let mut editor = DocumentEditor::from_bytes(page_pdf(&[TWO_LINES])).expect("open");
    editor
        .add_redaction(0, [60.0, 690.0, 110.0, 720.0], None)
        .expect("queue redaction");
    editor
        .apply_redactions_destructive(pdf_oxide::redaction::RedactionOptions::default())
        .expect("redact");
    editor
}

/// A page's replaced content would be written over a pending destructive
/// redaction of it, and the redaction over replaced content: each order is
/// refused, as is replacing a page whose redacted text was then edited in
/// place, whose edit the replacement would drop.
#[test]
fn test_replacing_a_page_and_redacting_it_exclude_each_other_in_both_orders() {
    let mut editor = redacted_editor();
    editor.replace_page_text(0, "2019", "2020").expect("patch");
    assert!(editor.set_page_content(0, replaced_page()).is_err());

    let mut editor = redacted_editor();
    assert!(editor.set_page_content(0, replaced_page()).is_err());

    let mut editor = DocumentEditor::from_bytes(page_pdf(&[TWO_LINES])).expect("open");
    editor
        .set_page_content(0, replaced_page())
        .expect("replace");
    editor
        .add_redaction(0, [60.0, 690.0, 110.0, 720.0], None)
        .expect("queue redaction");
    assert!(editor
        .apply_redactions_destructive(pdf_oxide::redaction::RedactionOptions::default())
        .is_err());
}

/// A page that shows `AB` in Helvetica and again in a composite font whose
/// code map is not Identity: two-byte codes `0102` and `0103`, mapped to
/// `A` and `B` by its ToUnicode map, so no byte of them alone means either.
fn two_fonts_pdf() -> Vec<u8> {
    two_fonts_pdf_showing(b"<01020103> Tj")
}

/// [`two_fonts_pdf`] with the composite font's text shown by `shows`.
fn two_fonts_pdf_showing(shows: &[u8]) -> Vec<u8> {
    let cmap = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
        /CMapName /Two def 1 begincodespacerange <0000> <FFFF> endcodespacerange \
        1 begincidrange <0000> <FFFF> 0 endcidrange endcmap \
        CMapName currentdict /CMap defineresource pop end end";
    let to_unicode = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
        1 begincodespacerange <0000> <FFFF> endcodespacerange \
        2 beginbfchar <0102> <0041> <0103> <0042> endbfchar endcmap \
        CMapName currentdict /CMap defineresource pop end end";
    let mut content = b"BT /F1 12 Tf 72 700 Td (AB) Tj ET BT /F2 12 Tf 72 600 Td ".to_vec();
    content.extend_from_slice(shows);
    content.extend_from_slice(b" ET");
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 10 0 R \
              /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
                .to_vec(),
        ),
        (5, 0, HELVETICA.as_bytes().to_vec()),
        (
            6,
            0,
            b"<< /Type /Font /Subtype /Type0 /BaseFont /Composite /Encoding 7 0 R \
              /DescendantFonts [8 0 R] /ToUnicode 9 0 R >>"
                .to_vec(),
        ),
        (7, 0, stream_body("/Type /CMap /CMapName /Two", cmap)),
        (
            8,
            0,
            b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Composite \
              /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
              /DW 500 >>"
                .to_vec(),
        ),
        (9, 0, stream_body("", to_unicode)),
        (10, 0, stream_body("", &content)),
    ];
    build_pdf_from_objects(&objects)
}

/// Text shown in a font whose codes cannot be rebuilt in place refuses the
/// edit, even where another font on the page could take it: the composite
/// font's two-byte codes are read as its code map splits them, not byte by
/// byte, so its `AB` is found, and the page is left as it was rather than
/// edited in one place and not the other.
#[test]
fn test_text_in_a_font_that_cannot_be_edited_refuses_the_edit_where_it_shows_the_text() {
    let pdf = two_fonts_pdf();
    let before = shown(&pdf);
    let mut editor = DocumentEditor::from_bytes(pdf).expect("open");
    assert!(editor.replace_page_text(0, "AB", "BA").is_err());
    let saved = editor.save_to_bytes().expect("save");
    assert_eq!(shown(&saved), before, "the page is left as it was");

    // The composite font's `AB` shown in two strings, a code each.
    let mut editor =
        DocumentEditor::from_bytes(two_fonts_pdf_showing(b"<0102> Tj <0103> Tj")).expect("open");
    assert!(editor.replace_page_text(0, "AB", "BA").is_err());
}

/// A page whose content was replaced, then edited through the page view: an
/// element removed there is gone from the saved page and the replacement's
/// other text is kept, with no redaction of the source content left pending,
/// so a later destructive redaction is not refused for it.
#[test]
fn test_an_element_removed_from_a_replaced_page_is_saved_without_a_redaction() {
    let mut editor = DocumentEditor::from_bytes(page_pdf(&[TWO_LINES])).expect("open");
    let mut two = replaced_page();
    two.children.push(ContentElement::Text(TextContent::new(
        "Gone",
        Rect::new(72.0, 600.0, 100.0, 12.0),
        FontSpec::helvetica(12.0),
        TextStyle::default(),
    )));
    editor.set_page_content(0, two).expect("replace");
    let mut page = editor.get_page(0).expect("page");
    let gone = page
        .children()
        .iter()
        .filter_map(|c| c.as_text())
        .find(|t| t.text() == "Gone")
        .expect("the replaced page's text")
        .id();
    assert!(page.remove_element(gone));
    editor
        .save_page(page)
        .expect("an edit of a replaced page is saved");
    editor
        .apply_redactions_destructive(pdf_oxide::redaction::RedactionOptions::default())
        .expect("no redaction of the replaced page is left pending");
    let saved = editor.save_to_bytes().expect("save");
    let text = PdfDocument::from_bytes(saved)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("New"), "{text}");
    assert!(!text.contains("Gone"), "{text}");
}

/// Two pages showing `TWO_LINES`.
fn two_page_pdf() -> Vec<u8> {
    let content = TWO_LINES.as_bytes();
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 10 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (
            4,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 11 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (5, 0, HELVETICA.as_bytes().to_vec()),
        (10, 0, stream_body("", content)),
        (11, 0, stream_body("", content)),
    ])
}

/// Every page is marked for redaction, a region stands on the second page
/// and the first page's content was replaced: the replaced page holds no
/// region, so the destructive redaction of the second goes ahead.
#[test]
fn test_a_replaced_page_without_a_region_does_not_stop_another_pages_redaction() {
    let mut editor = DocumentEditor::from_bytes(two_page_pdf()).expect("open");
    editor
        .set_page_content(0, replaced_page())
        .expect("replace");
    editor
        .add_redaction(1, [60.0, 690.0, 110.0, 720.0], None)
        .expect("queue redaction");
    editor.apply_all_redactions().expect("mark every page");
    editor
        .apply_redactions_destructive(pdf_oxide::redaction::RedactionOptions::default())
        .expect("the second page is redacted");
}

fn af_pdf() -> Vec<u8> {
    page_pdf(&[TWO_LINES])
}

#[test]
fn test_saving_twice_lists_an_associated_file_once() {
    let mut editor = DocumentEditor::from_bytes(af_pdf()).expect("open");
    editor
        .associate_file_with_object(
            ObjectRef::new(6, 0),
            EmbeddedFile::new("a.txt", b"a".to_vec()).with_af_relationship(AFRelationship::Data),
        )
        .expect("associate");
    for _ in 0..2 {
        let saved = editor.save_to_bytes().expect("save");
        let doc = PdfDocument::from_bytes(saved).expect("reopen");
        let files = doc
            .associated_files(AfOwner::Object(ObjectRef::new(6, 0)))
            .expect("read");
        assert_eq!(files.len(), 1, "one entry per save, not one more each time");
        assert_eq!(files[0].data, b"a");
    }
}

#[test]
fn test_a_catalog_or_page_tree_node_takes_no_object_level_file() {
    let mut editor = DocumentEditor::from_bytes(af_pdf()).expect("open");
    let file = || EmbeddedFile::new("x.txt", b"x".to_vec());
    assert!(editor
        .associate_file_with_object(ObjectRef::new(1, 0), file())
        .is_err());
    assert!(editor
        .associate_file_with_object(ObjectRef::new(2, 0), file())
        .is_err());
}

#[test]
fn test_a_three_d_annotation_added_through_the_editor_has_an_indirect_appearance() {
    let mut editor = DocumentEditor::from_bytes(page_pdf(&[TWO_LINES])).expect("open");
    let mut page = editor.get_page(0).expect("page");
    page.add_annotation(ThreeDAnnotation::new(
        Rect::new(80.0, 10.0, 100.0, 100.0),
        ThreeDStream::new(vec![1u8; 8], ThreeDFormat::U3D),
    ));
    editor.save_page(page).expect("stage");
    let saved = editor.save_to_bytes().expect("save");
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    let annots = doc.get_annotations(0).expect("annots");
    let annot = annots
        .iter()
        .find(|a| a.subtype.as_deref() == Some("3D"))
        .expect("the 3D annotation");
    let raw = annot.raw_dict.as_ref().expect("raw dictionary");
    let ap = doc.resolve_object(raw.get("AP").expect("/AP")).expect("ap");
    let n = ap.as_dict().and_then(|d| d.get("N")).expect("/N");
    assert!(matches!(n, Object::Reference(_)), "a stream is an indirect object: {n:?}");
    assert!(matches!(doc.resolve_object(n).expect("form"), Object::Stream { .. }));
}

#[test]
fn test_a_rich_media_annotation_added_through_the_editor_has_an_indirect_appearance() {
    let mut editor = DocumentEditor::from_bytes(page_pdf(&[TWO_LINES])).expect("open");
    let mut page = editor.get_page(0).expect("page");
    page.add_annotation(RichMediaAnnotation::new(
        Rect::new(80.0, 10.0, 100.0, 100.0),
        RichMediaContent::new().add_asset(RichMediaAsset::video("clip.mp4", vec![1u8; 8])),
    ));
    editor.save_page(page).expect("stage");
    let saved = editor.save_to_bytes().expect("save");
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    let annots = doc.get_annotations(0).expect("annots");
    let annot = annots
        .iter()
        .find(|a| a.subtype.as_deref() == Some("RichMedia"))
        .expect("the RichMedia annotation");
    let raw = annot.raw_dict.as_ref().expect("raw dictionary");
    let ap = doc.resolve_object(raw.get("AP").expect("/AP")).expect("ap");
    let n = ap.as_dict().and_then(|d| d.get("N")).expect("/N");
    assert!(matches!(n, Object::Reference(_)), "a stream is an indirect object: {n:?}");
    assert!(matches!(doc.resolve_object(n).expect("form"), Object::Stream { .. }));
}

#[test]
fn test_a_code_the_font_maps_to_no_text_inside_the_match_is_refused() {
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
        /CMapName /T def /CMapType 2 def 1 begincodespacerange <0000> <FFFF> endcodespacerange \
        2 beginbfchar <0001> <0048> <0002> <0065> endbfchar endcmap CMapName currentdict \
        /CMap defineresource pop end end";
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F2 5 0 R >> >> >>"
                .to_vec(),
        ),
        (
            4,
            0,
            stream_body(
                "",
                b"BT /F2 12 Tf 72 700 Td <000100090002> Tj <00010002> Tj <000100> Tj ET",
            ),
        ),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type0 /BaseFont /TestCid /Encoding /Identity-H \
              /DescendantFonts [6 0 R] /ToUnicode 8 0 R >>"
                .to_vec(),
        ),
        (
            6,
            0,
            b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /TestCid \
              /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
              /DW 600 /FontDescriptor 7 0 R >>"
                .to_vec(),
        ),
        (
            7,
            0,
            b"<< /Type /FontDescriptor /FontName /TestCid /Flags 4 /FontBBox [0 0 1000 1000] \
              /ItalicAngle 0 /Ascent 900 /Descent -200 /CapHeight 700 /StemV 80 >>"
                .to_vec(),
        ),
        (8, 0, stream_body("", cmap.as_bytes())),
    ]);
    // The second show is whole codes only, and holds "He": the odd-length
    // third show must not fail an edit that is not about it.
    let mut editor = DocumentEditor::from_bytes(pdf.clone()).expect("open");
    let result = editor.replace_page_text(0, "He", "Hee");
    // "He" is also shown by the first operator with an unmapped code between
    // H and e only if that code maps to no text; either way no code is lost
    // silently: the call is an error or every original code survives.
    match result {
        Ok(_) => {
            let saved = editor.save_to_bytes().expect("save");
            let all: Vec<u8> = shown(&saved).concat();
            assert!(all.windows(2).any(|w| w == [0, 9]), "the unmapped code survives: {all:?}");
        },
        Err(e) => assert!(!e.to_string().is_empty()),
    }
}
