//! An annotation entry may be written as an indirect reference wherever the
//! object could stand; the reader resolves it before using it.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::document::PdfDocument;

fn page_with(annotation_body: &str, extra: &[(u32, &str)]) -> PdfDocument {
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
              /Annots [5 0 R] >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", b"0 g")),
        (5, 0, annotation_body.as_bytes().to_vec()),
    ];
    for (id, body) in extra {
        objects.push((*id, 0, body.as_bytes().to_vec()));
    }
    PdfDocument::from_bytes(build_pdf_from_objects(&objects)).unwrap()
}

#[test]
fn test_annotation_entries_written_as_indirect_objects_are_resolved() {
    let doc = page_with(
        "<< /Type /Annot /Subtype /Square /Rect 9 0 R /F 10 0 R /Contents 11 0 R /C 12 0 R \
         /T 13 0 R /CA 14 0 R /IC 15 0 R /Border 16 0 R >>",
        &[
            (9, "[100 100 200 200]"),
            (10, "2"),
            (11, "(note)"),
            (12, "[1 0 0]"),
            (13, "(author)"),
            (14, "0.5"),
            (15, "[0 1 0]"),
            (16, "[0 0 3]"),
        ],
    );
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots.len(), 1);
    let a = &annots[0];
    assert_eq!(a.rect, Some([100.0, 100.0, 200.0, 200.0]));
    assert!(a.flags.is_hidden());
    assert_eq!(a.contents.as_deref(), Some("note"));
    assert_eq!(a.color, Some(vec![1.0, 0.0, 0.0]));
    assert_eq!(a.author.as_deref(), Some("author"));
    assert_eq!(a.opacity, Some(0.5));
    assert_eq!(a.interior_color, Some(vec![0.0, 1.0, 0.0]));
    assert_eq!(a.border, Some([0.0, 0.0, 3.0]));
}

#[test]
fn test_annotation_array_elements_written_as_indirect_objects_are_resolved() {
    let doc = page_with(
        "<< /Type /Annot /Subtype /Square /Rect [100 9 0 R 200 10 0 R] /C [11 0 R 0 0] >>",
        &[(9, "110"), (10, "210"), (11, "0.25")],
    );
    let a = &doc.get_annotations(0).unwrap()[0];
    assert_eq!(a.rect, Some([100.0, 110.0, 200.0, 210.0]));
    assert_eq!(a.color, Some(vec![0.25, 0.0, 0.0]));
}

#[test]
fn test_annotation_with_direct_entries_reads_as_before() {
    let doc = page_with(
        "<< /Type /Annot /Subtype /Square /Rect [100 100 200 200] /F 2 /Contents (note) \
         /C [1 0 0] >>",
        &[],
    );
    let a = &doc.get_annotations(0).unwrap()[0];
    assert_eq!(a.rect, Some([100.0, 100.0, 200.0, 200.0]));
    assert!(a.flags.is_hidden());
    assert_eq!(a.contents.as_deref(), Some("note"));
    assert_eq!(a.color, Some(vec![1.0, 0.0, 0.0]));
}

/// A reference that leads nowhere reads as an absent entry, not as a value.
#[test]
fn test_annotation_entry_naming_a_missing_object_is_absent() {
    let doc = page_with("<< /Type /Annot /Subtype /Square /Rect 99 0 R /Contents 98 0 R >>", &[]);
    let a = &doc.get_annotations(0).unwrap()[0];
    assert_eq!(a.rect, None);
    assert_eq!(a.contents, None);
}

#[test]
fn test_annotation_border_style_given_through_references_is_resolved() {
    let doc = page_with(
        "<< /Type /Annot /Subtype /Square /Rect [0 0 100 100] /BS 12 0 R >>",
        &[
            (12, "<< /W 13 0 R /S /D /D [14 0 R 2] >>"),
            (13, "4"),
            (14, "6"),
        ],
    );
    let border = doc.get_annotations(0).unwrap()[0]
        .border_style
        .clone()
        .unwrap();
    assert_eq!(border.width, 4.0);
    assert_eq!(border.dash_array, Some(vec![6.0, 2.0]));
}

#[test]
fn test_annotation_border_dash_array_given_through_references_is_resolved() {
    let doc = page_with(
        "<< /Type /Annot /Subtype /Square /Rect [0 0 100 100] /Border [0 0 1 15 0 R] >>",
        &[(15, "[16 0 R 2]"), (16, "7")],
    );
    let border = doc.get_annotations(0).unwrap()[0]
        .border_style
        .clone()
        .unwrap();
    assert_eq!(border.dash_array, Some(vec![7.0, 2.0]));
}

#[test]
fn test_annotation_line_points_and_default_appearance_given_as_indirect_objects() {
    use pdf_oxide::annotations::SubtypeEntries;
    let doc = page_with(
        "<< /Type /Annot /Subtype /Line /Rect [0 0 100 100] /L [10 0 R 20 30 11 0 R] >>",
        &[(10, "5"), (11, "40")],
    );
    match doc.get_annotations(0).unwrap()[0]
        .subtype_entries
        .as_ref()
        .unwrap()
    {
        SubtypeEntries::Line { points, .. } => {
            assert_eq!(points, &Some([5.0, 20.0, 30.0, 40.0]));
        },
        other => panic!("{other:?}"),
    }
    let doc = page_with(
        "<< /Type /Annot /Subtype /FreeText /Rect [0 0 100 100] /DA 10 0 R >>",
        &[(10, "(/Helv 12 Tf 0 g)")],
    );
    match doc.get_annotations(0).unwrap()[0]
        .subtype_entries
        .as_ref()
        .unwrap()
    {
        SubtypeEntries::FreeText {
            default_appearance, ..
        } => {
            assert_eq!(default_appearance.as_deref(), Some("/Helv 12 Tf 0 g"));
        },
        other => panic!("{other:?}"),
    }
}

/// Every element of /InkList names an array of references to one array of
/// numbers: followed everywhere that would be 50 x 50 x 50 objects. The read
/// finishes, loads a bounded number of them and says it stopped.
#[test]
fn test_ink_list_that_multiplies_references_is_read_within_a_bound() {
    let strokes = vec!["20 0 R"; 50].join(" ");
    let inner = vec!["21 0 R"; 50].join(" ");
    let numbers: Vec<String> = (0..50).map(|i| i.to_string()).collect();
    let annotation =
        format!("<< /Type /Annot /Subtype /Ink /Rect [0 0 10 10] /InkList [{strokes}] >>");
    let doc = page_with(
        &annotation,
        &[
            (20, &format!("[{inner}]")),
            (21, &format!("[{}]", numbers.join(" "))),
        ],
    );
    let started = common::cost::thread_cpu();
    let annots = doc.get_annotations(0).unwrap();
    assert!(common::cost::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(5));
    assert_eq!(annots.len(), 1);
    assert!(
        doc.structured_warnings()
            .iter()
            .any(|w| w.message.contains("indirect objects")),
        "{:?}",
        doc.structured_warnings()
    );
}

#[test]
fn test_ordinary_ink_list_is_read_without_a_warning() {
    let doc = page_with(
        "<< /Type /Annot /Subtype /Ink /Rect [0 0 10 10] /InkList [[1 2 3 4] 20 0 R] >>",
        &[(20, "[5 6 7 8]")],
    );
    assert_eq!(doc.get_annotations(0).unwrap().len(), 1);
    assert!(doc.structured_warnings().is_empty());
}

/// A page of `count` annotations, each with `entries`, and the objects `extra`.
fn page_of_annotations(count: u32, entries: &str, extra: &[(u32, String)]) -> PdfDocument {
    let first = 100;
    let refs: Vec<String> = (0..count).map(|i| format!("{} 0 R", first + i)).collect();
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
                 /Annots [{}] >>",
                refs.join(" ")
            )
            .into_bytes(),
        ),
        (4, 0, stream_body("", b"0 g")),
    ];
    for i in 0..count {
        objects.push((first + i, 0, format!("<< /Type /Annot {entries} >>").into_bytes()));
    }
    for (id, body) in extra {
        objects.push((*id, 0, body.clone().into_bytes()));
    }
    PdfDocument::from_bytes(build_pdf_from_objects(&objects)).unwrap()
}

/// A page whose /Annots is `annots` and whose other objects are `objects`.
fn page_from(annots: &str, objects: Vec<(u32, String)>) -> PdfDocument {
    let mut all = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
                 /Annots [{annots}] >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream_body("", b"0 g")),
    ];
    for (id, body) in objects {
        all.push((id, 0, body.into_bytes()));
    }
    PdfDocument::from_bytes(build_pdf_from_objects(&all)).unwrap()
}

fn numbers(count: usize) -> String {
    let items: Vec<String> = (0..count).map(|i| (i % 100).to_string()).collect();
    format!("[{}]", items.join(" "))
}

/// Two thousand annotations name one array that fits the page's allowance
/// twice but not a third time, and each also names a short text: the array
/// resolves for the first ones only, and the text for all of them.
#[test]
fn test_many_annotations_naming_one_large_array_share_one_bounded_budget() {
    let doc = page_of_annotations(
        2_000,
        "/Subtype /Highlight /Rect [0 0 10 10] /QuadPoints 5 0 R /Contents 6 0 R",
        &[(5, numbers(56_000)), (6, "(note)".to_string())],
    );
    let started = common::cost::thread_cpu();
    let annots = doc.get_annotations(0).unwrap();
    assert!(
        common::cost::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(10)
    );
    assert_eq!(annots.len(), 2_000);
    assert!(annots[0].quad_points.is_some(), "the first annotation resolves");
    assert!(annots[1_999].quad_points.is_none(), "the last does not fit what is left");
    let with_quads = annots.iter().filter(|a| a.quad_points.is_some()).count();
    assert!((1..10).contains(&with_quads), "{with_quads} resolved");
    assert!(
        annots.iter().all(|a| a.contents.as_deref() == Some("note")),
        "the refusal of one entry does not stop the others resolving"
    );
    assert!(doc
        .structured_warnings()
        .iter()
        .any(|w| w.message.contains("indirect objects")));
}

/// One annotation with long entries in objects of their own keeps them: a
/// page with few annotations has the allowance one such annotation needs.
#[test]
fn test_a_single_annotation_with_long_indirect_entries_resolves_them() {
    let text = format!("({})", "a".repeat(100_000));
    let doc = page_from(
        "5 0 R",
        vec![
            (
                5,
                "<< /Type /Annot /Subtype /Highlight /Rect [0 0 10 10] \
                 /QuadPoints 6 0 R /Contents 7 0 R >>"
                    .to_string(),
            ),
            (6, numbers(2_000)),
            (7, text),
        ],
    );
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots[0].quad_points.as_ref().map(Vec::len), Some(250));
    assert_eq!(annots[0].contents.as_deref().map(str::len), Some(100_000));
    assert!(!doc
        .structured_warnings()
        .iter()
        .any(|w| w.message.contains("indirect objects")));
}

/// The first annotation names an array too large for the page; the ones after
/// it still resolve their small entries, and the warning names the entry.
#[test]
fn test_an_oversized_entry_does_not_stop_later_annotations_resolving() {
    let count = 50u32;
    let refs: Vec<String> = (0..count).map(|i| format!("{} 0 R", 100 + i)).collect();
    let mut objects = vec![
        (5, numbers(20_000)),
        (6, "[1 2 30 40]".to_string()),
        (7, "[1 0 0]".to_string()),
        (8, "(note)".to_string()),
    ];
    for i in 0..count {
        let entries = if i == 0 {
            "/QuadPoints 5 0 R /Rect 6 0 R"
        } else {
            "/Rect 6 0 R /C 7 0 R /Contents 8 0 R"
        };
        objects.push((100 + i, format!("<< /Type /Annot /Subtype /Highlight {entries} >>")));
    }
    let doc = page_from(&refs.join(" "), objects);
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots.len(), count as usize);
    assert!(annots[0].quad_points.is_none(), "the oversized array is refused");
    for (i, a) in annots.iter().enumerate().skip(1) {
        assert_eq!(a.rect, Some([1.0, 2.0, 30.0, 40.0]), "annotation {i}");
        assert_eq!(a.color, Some(vec![1.0, 0.0, 0.0]), "annotation {i}");
        assert_eq!(a.contents.as_deref(), Some("note"), "annotation {i}");
    }
    let warnings = doc.structured_warnings();
    assert!(
        warnings
            .iter()
            .any(|w| w.message.contains("annotation 0") && w.message.contains("/QuadPoints")),
        "{warnings:?}"
    );
}

/// An annotation named two thousand times in /Annots is read once, and the
/// repeats are reported once.
#[test]
fn test_a_repeated_annotation_reference_is_read_once() {
    let big = format!("({})", "a".repeat(100_000));
    let refs = vec!["5 0 R"; 2_000].join(" ");
    let doc = page_from(
        &refs,
        vec![(
            5,
            format!("<< /Type /Annot /Subtype /Text /Rect [0 0 10 10] /Contents {big} >>"),
        )],
    );
    let started = common::cost::thread_cpu();
    let annots = doc.get_annotations(0).unwrap();
    assert!(common::cost::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(5));
    assert_eq!(annots.len(), 1);
    let repeats = doc
        .structured_warnings()
        .iter()
        .filter(|w| w.message.contains("repeat an earlier annotation"))
        .count();
    assert_eq!(repeats, 1);
}

/// A page of ordinary Highlights, each with its quad points in an object of
/// its own, resolves all of them: the count alone never uses the allowance up.
#[test]
fn test_many_highlights_with_indirect_quad_points_all_resolve() {
    let doc = page_of_annotations(
        1_500,
        "/Subtype /Highlight /Rect [0 0 10 10] /QuadPoints 5 0 R",
        &[(5, "[0 10 10 10 0 0 10 0]".to_string())],
    );
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots.len(), 1_500);
    assert!(annots.iter().all(|a| a.quad_points.is_some()));
    assert!(!doc
        .structured_warnings()
        .iter()
        .any(|w| w.message.contains("indirect objects")));
}

/// An ordinary page, with small indirect entries on every annotation, resolves
/// all of them.
#[test]
fn test_many_ordinary_annotations_with_small_indirect_entries_all_resolve() {
    let doc = page_of_annotations(
        500,
        "/Subtype /Square /Rect 5 0 R /Contents 6 0 R /C 7 0 R",
        &[
            (5, "[1 2 30 40]".to_string()),
            (6, "(note)".to_string()),
            (7, "[1 0 0]".to_string()),
        ],
    );
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots.len(), 500);
    assert!(annots.iter().all(|a| a.rect == Some([1.0, 2.0, 30.0, 40.0])
        && a.contents.as_deref() == Some("note")
        && a.color == Some(vec![1.0, 0.0, 0.0])));
    assert!(!doc
        .structured_warnings()
        .iter()
        .any(|w| w.message.contains("indirect objects")));
}

/// A page of `count` annotations built from `entries(i)`, and the objects
/// `objects`.
fn page_of(
    count: u32,
    entries: impl Fn(u32) -> String,
    objects: Vec<(u32, String)>,
) -> PdfDocument {
    let refs: Vec<String> = (0..count).map(|i| format!("{} 0 R", 100 + i)).collect();
    let mut all = objects;
    for i in 0..count {
        all.push((100 + i, format!("<< /Type /Annot {} >>", entries(i))));
    }
    page_from(&refs.join(" "), all)
}

fn text_stream(len: usize, byte: &str) -> String {
    String::from_utf8(stream_body("", byte.repeat(len).as_bytes())).unwrap()
}

use pdf_oxide::annotation_types::WidgetFieldType;
use pdf_oxide::annotations::{Annotation, SubtypeEntries};
use pdf_oxide::LinkAction;

fn rich_text(a: &Annotation) -> Option<&str> {
    match &a.subtype_entries {
        Some(SubtypeEntries::FreeText { rich_text, .. }) => rich_text.as_deref(),
        _ => None,
    }
}

fn script(a: &Annotation) -> Option<&str> {
    match &a.action {
        Some(LinkAction::JavaScript(js)) => Some(js),
        _ => None,
    }
}

fn overlay_text(a: &Annotation) -> Option<&str> {
    match &a.subtype_entries {
        Some(SubtypeEntries::Redact { overlay_text, .. }) => overlay_text.as_deref(),
        _ => None,
    }
}

/// What a page may copy out of its annotations in all.
const COPIED_CEILING: usize = 16 * 1024 * 1024;

/// How many annotations have the text, and its total length.
fn copied(annots: &[Annotation], text: impl Fn(&Annotation) -> Option<&str>) -> (usize, usize) {
    let lengths: Vec<usize> = annots
        .iter()
        .filter_map(|a| text(a).map(str::len))
        .collect();
    (lengths.len(), lengths.iter().sum())
}

/// Two thousand free text annotations name one rich text stream: it is read
/// once and charged on every use, so the copies stop when the page's
/// allowance is used up.
#[test]
fn test_many_annotations_naming_one_rich_text_stream_hold_a_bounded_amount() {
    let doc = page_of(
        2_000,
        |_| "/Subtype /FreeText /Rect [0 0 10 10] /DA (/Helv 12 Tf) /RC 5 0 R".into(),
        vec![(5, text_stream(100_000, "r"))],
    );
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots.len(), 2_000);
    let (n, bytes) = copied(&annots, rich_text);
    assert!((1..400).contains(&n), "{n} copies");
    assert!(bytes <= COPIED_CEILING, "{bytes} bytes");
}

#[test]
fn test_many_annotations_naming_one_script_stream_hold_a_bounded_amount() {
    let doc = page_of(
        2_000,
        |_| "/Subtype /Link /Rect [0 0 10 10] /A 6 0 R".into(),
        vec![
            (5, text_stream(100_000, "j")),
            (6, "<< /S /JavaScript /JS 5 0 R >>".into()),
        ],
    );
    let annots = doc.get_annotations(0).unwrap();
    let (n, bytes) = copied(&annots, script);
    assert!((1..400).contains(&n), "{n} copies");
    assert!(bytes <= COPIED_CEILING, "{bytes} bytes");
}

#[test]
fn test_many_redactions_naming_one_overlay_text_hold_a_bounded_amount() {
    let doc = page_of(
        2_000,
        |_| "/Subtype /Redact /Rect [0 0 10 10] /OverlayText 5 0 R".into(),
        vec![(5, format!("({})", "o".repeat(100_000)))],
    );
    let annots = doc.get_annotations(0).unwrap();
    let (n, bytes) = copied(&annots, overlay_text);
    assert!((1..400).contains(&n), "{n} copies");
    assert!(bytes <= COPIED_CEILING, "{bytes} bytes");
}

/// The controls: an ordinary annotation still gets its rich text, script and
/// overlay text from objects of their own.
#[test]
fn test_ordinary_indirect_rich_text_script_and_overlay_text_are_read() {
    let doc = page_from(
        "101 0 R 102 0 R 103 0 R",
        vec![
            (5, text_stream(40, "t")),
            (6, "<< /S /JavaScript /JS 5 0 R >>".into()),
            (7, "(covered)".into()),
            (101, "<< /Type /Annot /Subtype /FreeText /Rect [0 0 10 10] /RC 5 0 R >>".into()),
            (102, "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /A 6 0 R >>".into()),
            (
                103,
                "<< /Type /Annot /Subtype /Redact /Rect [0 0 10 10] /OverlayText 7 0 R >>".into(),
            ),
        ],
    );
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(rich_text(&annots[0]).map(str::len), Some(40));
    assert_eq!(script(&annots[1]).map(str::len), Some(40));
    assert_eq!(overlay_text(&annots[2]), Some("covered"));
}

/// Three hundred terminal widgets under one parent that lists them all as
/// kids, then a few annotations with entries in objects of their own: walking
/// the parent chain does not use up the allowance. Every widget keeps what it
/// inherits (§12.7.3.1) and the later entries resolve.
#[test]
fn test_many_widgets_under_one_parent_keep_their_inheritance_and_leave_room() {
    let widgets = 300u32;
    let tail = 3u32;
    let kids: Vec<String> = (0..widgets).map(|i| format!("{} 0 R", 100 + i)).collect();
    let mut objects = vec![
        (5, format!("<< /FT /Tx /Ff 4096 /V (inherited) /Kids [{}] >>", kids.join(" "))),
        (6, "[1 2 30 40]".to_string()),
    ];
    for i in 0..widgets {
        objects.push((
            100 + i,
            "<< /Type /Annot /Subtype /Widget /Parent 5 0 R /Rect [0 0 10 10] >>".to_string(),
        ));
    }
    for i in 0..tail {
        objects.push((1_000 + i, "<< /Type /Annot /Subtype /Square /Rect 6 0 R >>".to_string()));
    }
    let mut refs: Vec<String> = (0..widgets).map(|i| format!("{} 0 R", 100 + i)).collect();
    refs.extend((0..tail).map(|i| format!("{} 0 R", 1_000 + i)));
    let doc = page_from(&refs.join(" "), objects);
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots.len(), (widgets + tail) as usize);
    for (i, a) in annots.iter().take(widgets as usize).enumerate() {
        assert!(matches!(a.field_type, Some(WidgetFieldType::Text)), "widget {i}");
        assert_eq!(a.field_value.as_deref(), Some("inherited"), "widget {i}");
        assert_eq!(a.field_flags, Some(4096), "widget {i}");
    }
    for (i, a) in annots.iter().skip(widgets as usize).enumerate() {
        assert_eq!(a.rect, Some([1.0, 2.0, 30.0, 40.0]), "later annotation {i}");
    }
}

/// A chain of parents that loops, and one that is longer than the limit, end
/// at the limit; and a parent whose inherited value is large is charged for
/// it on every annotation that takes it.
#[test]
fn test_long_cyclic_and_heavy_parent_chains_are_bounded() {
    let mut objects = vec![
        (5, "<< /Parent 6 0 R >>".to_string()),
        (6, "<< /Parent 5 0 R /FT /Tx >>".to_string()),
        (7, format!("<< /FT /Tx /V ({}) >>", "v".repeat(100_000))),
    ];
    let count = 1_500u32;
    for i in 0..count {
        let parent = if i % 2 == 0 { 5 } else { 7 };
        objects.push((
            100 + i,
            format!("<< /Type /Annot /Subtype /Widget /Parent {parent} 0 R /Rect [0 0 10 10] >>"),
        ));
    }
    let refs: Vec<String> = (0..count).map(|i| format!("{} 0 R", 100 + i)).collect();
    let doc = page_from(&refs.join(" "), objects);
    let started = common::cost::thread_cpu();
    let annots = doc.get_annotations(0).unwrap();
    assert!(
        common::cost::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(10)
    );
    assert_eq!(annots.len(), count as usize);
    let held: usize = annots
        .iter()
        .filter_map(|a| a.field_value.as_ref())
        .map(String::len)
        .sum();
    assert!(held <= 16 * 1024 * 1024, "{held} bytes of inherited values");
    assert!(
        matches!(annots[0].field_type, Some(WidgetFieldType::Text)),
        "the cycle still yields its type"
    );
}
