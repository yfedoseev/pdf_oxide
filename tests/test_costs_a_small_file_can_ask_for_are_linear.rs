//! What a file, or a text to convert, costs grows with its size and not with
//! the square of it.

mod common;

use common::cost::{assert_linear, thread_cpu};
use pdf_oxide::api::Pdf;
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::object::ObjectRef;
use pdf_oxide::xfa::XfaParser;
use pdf_oxide::PdfDocument;
use std::time::Duration;

fn cost<T>(work: impl FnOnce() -> T) -> Duration {
    let start = thread_cpu();
    std::hint::black_box(work());
    thread_cpu() - start
}

#[test]
fn test_markdown_with_unclosed_delimiters_converts_in_linear_time() {
    for opening in ["[", "`a ", "*a ", "**a ", "[a]"] {
        let text = |count: usize| opening.repeat(count);
        let convert = |text: String| cost(|| Pdf::from_markdown(&text).map(drop));
        assert_linear(16, || convert(text(2_000)), || convert(text(32_000)));
    }
}

/// `count` objects after a page tree, none of which ends with `endobj`; each
/// is followed by `after`.
fn without_endobj(count: usize, after: &str) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    let first = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_string(),
    ];
    let rest = (0..count).map(|n| format!("<< /Number {n} >>"));
    for (index, object) in first.into_iter().chain(rest).enumerate() {
        offsets.push(pdf.len());
        pdf.extend(format!("{} 0 obj\n{object}{after}", index + 1).into_bytes());
    }
    let start = pdf.len();
    let size = offsets.len() + 1;
    pdf.extend(format!("\nxref\n0 {size}\n0000000000 65535 f \n").into_bytes());
    for offset in offsets {
        pdf.extend(format!("{offset:010} 00000 n \n").into_bytes());
    }
    pdf.extend(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n", start + 1)
            .into_bytes(),
    );
    pdf
}

#[test]
fn test_objects_without_endobj_are_read_in_linear_time() {
    let read_all = |pdf: &[u8], count: usize| {
        cost(|| {
            let doc = PdfDocument::from_bytes(pdf.to_vec()).unwrap();
            for n in 0..count {
                let object = doc.load_object(ObjectRef::new(4 + n as u32, 0)).unwrap();
                let number = object.as_dict().unwrap()["Number"].as_integer();
                assert_eq!(number, Some(n as i64));
            }
        })
    };
    let (small, large) = (without_endobj(1_000, "\n"), without_endobj(16_000, "\n"));
    assert_linear(16, || read_all(&small, 1_000), || read_all(&large, 16_000));
}

#[test]
fn test_objects_that_share_one_line_stop_being_read_once_they_cost_too_much() {
    // Some 800 KB in one line: read whole for each object, it is 30 GB.
    const COUNT: usize = 40_000;
    let whole = without_endobj(COUNT, " ");
    let end = whole.windows(6).position(|w| w == b"\nxref\n").unwrap();
    let mut broken = whole.clone();
    let first = whole.windows(7).position(|w| w == b"/Number").unwrap();
    for at in first..end {
        if broken[at..].starts_with(b">>") {
            broken[at + 1] = b')';
        }
    }
    // A damaged object alone is null, not refused: only its cost refuses it.
    for (what, pdf) in [("whole", whole), ("broken", broken)] {
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        let refused = (0..COUNT)
            .filter(|n| doc.load_object(ObjectRef::new(4 + *n as u32, 0)).is_err())
            .count();
        assert!(refused > COUNT / 2, "{refused} of {COUNT} {what} objects were refused");
    }
}

#[test]
fn test_many_pages_are_linearized_in_linear_time() {
    let save = |pages: usize| {
        let pdf = common::build_pdf_with_page_extras(pages, |_| String::new());
        let options = SaveOptions {
            linearize: true,
            ..SaveOptions::default()
        };
        let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
        cost(|| editor.save_to_bytes_with_options(options).unwrap())
    };
    assert_linear(16, || save(250), || save(4_000));
}

#[test]
fn test_form_data_of_many_fields_is_applied_in_linear_time() {
    let form = |fields: usize| {
        let list = |entry: &dyn Fn(usize) -> String| (0..fields).map(entry).collect::<String>();
        let template = list(&|n| format!("<field name=\"f{n}\"></field>"));
        let data = list(&|n| format!("<f{n}>v{n}</f{n}>"));
        format!(
            "<xdp:xdp><template><subform name=\"other\">{template}</subform></template>\
             <xfa:datasets><xfa:data><form>{data}</form></xfa:data></xfa:datasets></xdp:xdp>"
        )
    };
    let fill = |xml: &str| {
        cost(|| {
            let form = XfaParser::new().parse(xml.as_bytes()).unwrap();
            let last = form.fields.last().expect("a field");
            assert_eq!(last.value.as_deref(), Some(last.name.replace('f', "v").as_str()));
        })
    };
    let (small, large) = (form(500), form(8_000));
    assert_linear(16, || fill(&small), || fill(&large));
}

#[test]
fn test_form_data_nested_deeply_is_refused() {
    const DEPTH: usize = 20_000;
    let data = format!("{}x{}", "<a>".repeat(DEPTH), "</a>".repeat(DEPTH));
    let template = "<subform name=\"a\"><field name=\"b\"/>".repeat(DEPTH);
    for xml in [
        format!("<xfa:datasets><xfa:data>{data}</xfa:data></xfa:datasets>"),
        format!("<template>{template}{}</template>", "</subform>".repeat(DEPTH)),
    ] {
        assert!(XfaParser::new().parse(xml.as_bytes()).is_err());
    }
}
