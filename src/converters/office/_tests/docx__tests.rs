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
