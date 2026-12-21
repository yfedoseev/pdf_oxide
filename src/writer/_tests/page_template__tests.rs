use super::*;

#[test]
fn test_placeholder_tokens() {
    assert_eq!(Placeholder::PageNumber.token(), "{page}");
    assert_eq!(Placeholder::TotalPages.token(), "{pages}");
    assert_eq!(Placeholder::Date.token(), "{date}");
}

#[test]
fn test_placeholder_parse() {
    let text = "Page {page} of {pages}";
    let placeholders = Placeholder::parse_all(text);

    assert_eq!(placeholders.len(), 2);
    assert_eq!(placeholders[0].1, Placeholder::PageNumber);
    assert_eq!(placeholders[1].1, Placeholder::TotalPages);
}

#[test]
fn test_hf_element_resolve() {
    let element = ArtifactElement::center("Page {page} of {pages}");
    let context = PlaceholderContext::new(5, 10);

    let resolved = element.resolve(&context);
    assert_eq!(resolved, "Page 5 of 10");
}

#[test]
fn test_artifact_creation() {
    let hf = Artifact::new()
        .with_left("Document Title")
        .with_right("{page}");

    assert!(hf.left.is_some());
    assert!(hf.center.is_none());
    assert!(hf.right.is_some());
}

#[test]
fn test_page_template() {
    let template = PageTemplate::new()
        .header(Artifact::center("My Document"))
        .footer(Artifact::right("{page} of {pages}"));

    assert!(template.header.is_some());
    assert!(template.footer.is_some());
    assert!(!template.is_empty());
}

#[test]
fn test_skip_first_page() {
    let template = PageTemplate::new()
        .header(Artifact::center("Header"))
        .skip_first_page();

    assert!(template.get_header(1).is_none());
    assert!(template.get_header(2).is_some());
}

#[test]
fn test_first_page_template() {
    let template = PageTemplate::new()
        .header(Artifact::center("Regular Header"))
        .first_page_header(Artifact::center("Title Page"));

    let first = template.get_header(1).unwrap();
    let second = template.get_header(2).unwrap();

    assert_eq!(first.center.as_ref().unwrap().text, "Title Page");
    assert_eq!(second.center.as_ref().unwrap().text, "Regular Header");
}

#[test]
fn test_page_number_formats() {
    assert_eq!(PageNumberFormat::page_x(), "Page {page}");
    assert_eq!(PageNumberFormat::page_x_of_y(), "Page {page} of {pages}");
    assert_eq!(PageNumberFormat::x_slash_y(), "{page} / {pages}");
}

#[test]
fn test_hf_style() {
    let style = ArtifactStyle::new()
        .font("Times-Roman", 12.0)
        .bold()
        .color(0.5, 0.5, 0.5)
        .with_separator(1.0);

    assert_eq!(style.font_name, "Times-Roman");
    assert_eq!(style.font_size, 12.0);
    assert!(matches!(style.font_weight, FontWeight::Bold));
    assert!(style.separator_line);
}

#[test]
fn test_placeholder_context_with_metadata() {
    let context = PlaceholderContext::new(1, 10)
        .with_title("My Document")
        .with_author("John Doe");

    let element = ArtifactElement::center("{title} by {author}");
    let resolved = element.resolve(&context);

    assert_eq!(resolved, "My Document by John Doe");
}
