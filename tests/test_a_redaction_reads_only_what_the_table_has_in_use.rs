//! An object the cross-reference table marks as free is null to another reader (ISO
//! 32000-1:2008 §7.3.10). This one reads it, and a page drawn with it can show its text
//! elsewhere than another reader does: a redaction is then refused, not reported as done.

use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::redaction::RedactionOptions;

/// Where a reader of the table shows the text, which the freed object moves away.
const REGION: [f32; 4] = [10.0, 190.0, 200.0, 220.0];
/// Where it is once the freed object is read.
const MOVED: [f32; 4] = [10.0, 90.0, 200.0, 120.0];

fn stream(entries: &str, content: &str) -> String {
    format!("<< {entries} /Length {} >>\nstream\n{content}\nendstream", content.len())
}

/// How the table states an object.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Stated {
    InUse,
    /// Free from the start, as in a damaged table.
    Free,
    /// Freed by an update of the file, with the generation the number takes next.
    FreedLater {
        next: u16,
    },
    /// In use, and held by an object stream.
    InObjectStream,
}

/// [`file`] with object `number` in an object stream, which a cross-reference stream lists.
fn file_with_an_object_stream(bodies: &[String], number: usize) -> Vec<u8> {
    let holder = bodies.len() + 1;
    let header = format!("{number} 0 ");
    let held = stream(
        &format!("/Type /ObjStm /N 1 /First {}", header.len()),
        &format!("{header}{}", bodies[number - 1]),
    );
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut rows = vec![0, 0, 0, 0, 0, 0xFF];
    let mut row = |kind: u8, place: usize| {
        rows.push(kind);
        rows.extend_from_slice(&u32::try_from(place).expect("a small file").to_be_bytes());
        rows.push(0);
    };
    for (n, body) in (1..).zip(bodies.iter().chain([&held])) {
        if n == number {
            row(2, holder);
            continue;
        }
        row(1, pdf.len());
        pdf.extend_from_slice(format!("{n} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let table = pdf.len();
    row(1, table);
    pdf.extend_from_slice(
        format!(
            "{} 0 obj\n<< /Type /XRef /W [1 4 1] /Size {} /Root 1 0 R /Length {} >>\nstream\n",
            holder + 1,
            holder + 2,
            rows.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&rows);
    pdf.extend_from_slice(format!("\nendstream\nendobj\nstartxref\n{table}\n%%EOF\n").as_bytes());
    pdf
}

/// A file of the objects `bodies`, from number 1, whose table states `number` as `stated` says.
fn file(bodies: &[String], number: usize, stated: Stated) -> Vec<u8> {
    if stated == Stated::InObjectStream {
        return file_with_an_object_stream(bodies, number);
    }
    let size = bodies.len() + 1;
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut rows = String::from("0000000000 65535 f \n");
    for (n, body) in (1..).zip(bodies) {
        if n == number && stated == Stated::Free {
            rows.push_str("0000000000 00001 f \n");
        } else {
            rows.push_str(&format!("{:010} 00000 n \n", pdf.len()));
        }
        pdf.extend_from_slice(format!("{n} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let mut add_table = |rows: &str, previous: Option<usize>| {
        let table = pdf.len();
        let previous = previous.map_or(String::new(), |at| format!("/Prev {at} "));
        pdf.extend_from_slice(
            format!(
                "xref\n{rows}trailer\n<< /Size {size} /Root 1 0 R {previous}>>\n\
                 startxref\n{table}\n%%EOF\n"
            )
            .as_bytes(),
        );
        table
    };
    let first = add_table(&format!("0 {size}\n{rows}"), None);
    if let Stated::FreedLater { next } = stated {
        add_table(&format!("{number} 1\n0000000000 {next:05} f \n"), Some(first));
    }
    pdf
}

const FREED_LATER: Stated = Stated::FreedLater { next: 1 };

/// A page drawn with object 4, which moves what follows down and which the page names by
/// `reference`, and object 5, its text.
fn page_of_streams(reference: &str, stated: Stated) -> Vec<u8> {
    let bodies = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] \
             /Resources << /Font << /F1 6 0 R >> >> /Contents [{reference} 5 0 R] >>"
        ),
        stream("", "1 0 0 1 0 -100 cm"),
        stream("", "BT /F1 12 Tf 20 200 Td (hidden) Tj ET"),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    file(&bodies, 4, stated)
}

fn page_of_two_streams(is_in_use: bool) -> Vec<u8> {
    page_of_streams(
        "4 0 R",
        if is_in_use {
            Stated::InUse
        } else {
            Stated::Free
        },
    )
}

/// A page whose own resources, object 7, which it names by `reference`, name a form that draws
/// the text low. Where they are null the page has those of its parent, whose form of the same
/// name draws it high.
fn page_with_resources(reference: &str, stated: Stated) -> Vec<u8> {
    let form = |y: u32| {
        stream(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 {} 300 {}] \
                 /Resources << /Font << /F1 6 0 R >> >>",
                y - 5,
                y + 15
            ),
            &format!("BT /F1 12 Tf 20 {y} Td (hidden) Tj ET"),
        )
    };
    let bodies = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 /Resources << /XObject << /Fm0 8 0 R >> >> >>"
            .to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Resources {reference} \
             /Contents 4 0 R >>"
        ),
        stream("", "/Fm0 Do"),
        "null".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /XObject << /Fm0 9 0 R >> >>".to_string(),
        form(200),
        form(100),
    ];
    file(&bodies, 7, stated)
}

/// The text left of a page from which `region` was redacted.
fn redacted(pdf: Vec<u8>, region: [f32; 4]) -> Result<String, String> {
    let mut editor = DocumentEditor::from_bytes(pdf).expect("opens");
    editor
        .add_redaction(0, region, None)
        .and_then(|()| editor.apply_redactions_destructive(RedactionOptions::default()))
        .map_err(|e| e.to_string())?;
    let saved = editor.save_to_bytes().expect("saves");
    let text = PdfDocument::from_bytes(saved).and_then(|document| document.extract_text(0));
    Ok(text.expect("reads").trim().to_string())
}

const REFUSAL: &str = "Invalid operation: page 0 is drawn with an object the file's \
                       cross-reference table does not have in use; another reader takes it for \
                       null and may show the page differently, so what a region covers is not \
                       certain. Save the document, and redact the saved file";

#[test]
fn test_a_page_drawn_with_a_freed_object_is_not_redacted() {
    for region in [REGION, MOVED] {
        assert_eq!(redacted(page_of_two_streams(false), region), Err(REFUSAL.to_string()));
    }
}

/// The generation is part of what names an object: where the page names object 4 with another
/// than the table has, other readers take it for null too.
#[test]
fn test_a_page_drawn_with_another_generation_is_not_redacted() {
    for (reference, stated) in [("4 1 R", FREED_LATER), ("4 7 R", Stated::InUse)] {
        for region in [REGION, MOVED] {
            assert_eq!(
                redacted(page_of_streams(reference, stated), region),
                Err(REFUSAL.to_string()),
                "{reference}"
            );
        }
    }
}

/// An object an update deleted is null to this reader as well: the text is where others show
/// it.
#[test]
fn test_a_page_whose_object_was_deleted_is_redacted_as_it_is_shown() {
    let pdf = || page_of_streams("4 0 R", FREED_LATER);
    assert_eq!(redacted(pdf(), REGION), Ok(String::new()));
    assert_eq!(redacted(pdf(), MOVED), Ok("hidden".to_string()));
}

/// The dictionary of the page's resources may be the object the table has not in use. Where
/// another reader shows the text, this one finds none.
#[test]
fn test_a_page_whose_resources_are_a_freed_object_is_not_redacted() {
    for (reference, stated) in [
        ("7 0 R", Stated::Free),
        ("7 7 R", Stated::InUse),
        ("7 7 R", Stated::InObjectStream),
    ] {
        let pdf = page_with_resources(reference, stated);
        assert_eq!(redacted(pdf, REGION), Err(REFUSAL.to_string()), "{reference} {stated:?}");
    }
    for stated in [Stated::InUse, Stated::InObjectStream] {
        let pdf = page_with_resources("7 0 R", stated);
        assert_eq!(redacted(pdf, REGION), Ok("hidden".to_string()), "{stated:?}");
    }
}

#[test]
fn test_the_same_page_with_the_object_in_use_is_redacted() {
    assert_eq!(redacted(page_of_two_streams(true), REGION), Ok("hidden".to_string()));
    assert_eq!(redacted(page_of_two_streams(true), MOVED), Ok(String::new()));
}

/// The file as an editor saves it that changes nothing.
fn saved(pdf: Vec<u8>) -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(pdf).expect("opens");
    editor.save_to_bytes().expect("saves")
}

/// What the refusal advises: the saved file has the object in use, and names it as it is there.
#[test]
fn test_the_page_is_redacted_once_it_is_saved() {
    for pdf in [
        page_of_two_streams(false),
        page_of_streams("4 7 R", Stated::InUse),
    ] {
        let saved = saved(pdf);
        assert_eq!(redacted(saved.clone(), REGION), Ok("hidden".to_string()));
        assert_eq!(redacted(saved, MOVED), Ok(String::new()));
    }
    for (reference, stated) in [
        ("7 0 R", Stated::Free),
        ("7 7 R", Stated::InUse),
        ("7 7 R", Stated::InObjectStream),
    ] {
        let saved = saved(page_with_resources(reference, stated));
        let at = where_the_text_is(saved.clone());
        assert_eq!(at, [100.0], "{reference} {stated:?}");
        assert_eq!(redacted(saved, REGION), Ok("hidden".to_string()), "{reference} {stated:?}");
    }
}

/// How high the texts of the page are.
fn where_the_text_is(pdf: Vec<u8>) -> Vec<f32> {
    let document = PdfDocument::from_bytes(pdf).expect("opens");
    let spans = document.extract_spans(0).expect("reads");
    spans.iter().map(|span| span.bbox.y).collect()
}

/// An object an update deleted stays deleted in the saved file: also where its number is
/// written, for a reference with the generation that this reader reads it by.
#[test]
fn test_a_deleted_object_does_not_come_back_with_a_save() {
    for reference in ["4 0 R", "4 1 R", "4 0 R 4 1 R"] {
        let saved = saved(page_of_streams(reference, FREED_LATER));
        assert_eq!(where_the_text_is(saved), [200.0], "{reference}");
    }
    for (reference, next) in [("7 1 R /PieceInfo 7 0 R", 1), ("7 2 R /PieceInfo 7 1 R", 2)] {
        // The second save is of what the first has written.
        let once = saved(page_with_resources(reference, Stated::FreedLater { next }));
        for pdf in [once.clone(), saved(once)] {
            let document = PdfDocument::from_bytes(pdf.clone()).expect("opens");
            let page = document.load_object(ObjectRef::new(3, 0)).expect("reads");
            let named = ["Resources", "PieceInfo"].map(|key| {
                let value = page.as_dict().and_then(|page| page.get(key));
                let value = value.map(|value| document.resolve_object(value).expect("resolves"));
                value.is_some_and(|value| value != Object::Null)
            });
            assert_eq!(named, [true, false], "{reference}");
            assert_eq!(where_the_text_is(pdf), [100.0], "{reference}");
        }
    }
}

/// A page from which nothing is to go is saved as it is, whatever it is drawn with.
#[test]
fn test_a_page_with_no_region_does_not_stop_the_redaction_of_another() {
    let bodies = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 7 0 R] /Count 2 /MediaBox [0 0 300 300] \
         /Resources << /Font << /F1 6 0 R >> >> >>"
            .to_string(),
        "<< /Type /Page /Parent 2 0 R /Contents 5 0 R /Annots [<< /Type /Annot \
         /Subtype /Redact /Rect [10 190 200 220] >>] >>"
            .to_string(),
        stream("", "1 0 0 1 0 -100 cm"),
        stream("", "BT /F1 12 Tf 20 200 Td (hidden) Tj ET"),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /Contents [4 7 R 5 0 R] >>".to_string(),
    ];
    let pdf = file(&bodies, 4, Stated::InUse);
    let mut editor = DocumentEditor::from_bytes(pdf).expect("opens");
    editor.apply_all_redactions().expect("is marked");
    let saved = editor.save_to_bytes().expect("saves");
    let document = PdfDocument::from_bytes(saved).expect("opens");
    let texts = [0, 1].map(|page| document.extract_text(page).expect("reads"));
    assert_eq!(texts.each_ref().map(|text| text.trim()), ["", "hidden"]);
}

/// A refusal leaves nothing behind: asked again, the redaction is refused again, and what is
/// saved has the page as it was.
#[test]
fn test_a_refused_redaction_is_refused_again_and_changes_nothing() {
    let editor = || {
        let pdf = page_of_streams("4 7 R", Stated::InUse);
        let mut editor = DocumentEditor::from_bytes(pdf).expect("opens");
        editor.add_redaction(0, REGION, None).expect("is added");
        editor
    };
    let refused = || Err(REFUSAL.to_string());

    let mut marked = editor();
    marked.apply_all_redactions().expect("is marked");
    for _ in 0..2 {
        assert_eq!(marked.save_to_bytes().map_err(|e| e.to_string()), refused());
    }

    let mut applied = editor();
    for _ in 0..2 {
        let report = applied.apply_redactions_destructive(RedactionOptions::default());
        assert_eq!(report.map(|_| Vec::new()).map_err(|e| e.to_string()), refused());
    }
    let saved = applied.save_to_bytes().expect("saves");
    assert_eq!(where_the_text_is(saved), [100.0]);
}
