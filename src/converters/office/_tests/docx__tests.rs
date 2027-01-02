use super::*;

#[test]
fn test_get_text() {
    let mut para = DocumentParagraph::default();
    para.runs.push(TextRun {
        text: "Hello ".to_string(),
        style: TextStyle::default(),
    });
    para.runs.push(TextRun {
        text: "World".to_string(),
        style: TextStyle {
            bold: true,
            ..Default::default()
        },
    });

    assert_eq!(para.get_text(), "Hello World");
}

#[test]
fn test_text_run_default() {
    let run = TextRun::default();
    assert!(run.text.is_empty());
    assert!(!run.style.bold);
}

/// An attribute is found among very many in time that grows with their number,
/// not with its square.
#[test]
fn test_an_attribute_is_found_among_very_many() {
    let many: String = (0..60_000).map(|i| format!(" a{i}=\"\"")).collect();
    let element = format!("w:jc{many} w:val=\"center\"");
    let element = BytesStart::from_content(element.as_str(), "w:jc".len());
    let started = crate::test_clock::thread_cpu();
    assert_eq!(get_attribute(&element, "val").as_deref(), Some("center"));
    let taken = crate::test_clock::thread_cpu().saturating_sub(started);
    assert!(taken < std::time::Duration::from_secs(5), "{taken:?}");
}
