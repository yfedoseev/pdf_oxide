use super::*;

#[test]
fn test_pptx_converter_new() {
    let config = OfficeConfig::default();
    let converter = PptxConverter::new(config);
    assert_eq!(converter.config.default_font, "Helvetica");
}

#[test]
fn test_slide_content_default() {
    let slide = SlideContent {
        number: 1,
        title: Some("Test Title".to_string()),
        text_boxes: vec![],
    };
    assert_eq!(slide.number, 1);
    assert_eq!(slide.title, Some("Test Title".to_string()));
}

/// The kind of a placeholder is found among very many attributes in time that
/// grows with their number, not with its square.
#[test]
fn test_a_title_is_found_by_an_attribute_among_very_many() {
    use std::io::Write;
    let many: String = (0..60_000).map(|i| format!(" a{i}=\"\"")).collect();
    let slide = format!(
        "<p:sld><p:sp><p:ph{many} type=\"title\"></p:ph><p:txBody><a:p><a:r><a:t>Heading</a:t>\
         </a:r></a:p></p:txBody></p:sp></p:sld>"
    );
    let mut file = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    file.start_file("ppt/slides/slide1.xml", zip::write::SimpleFileOptions::default())
        .expect("entry");
    file.write_all(slide.as_bytes()).expect("slide");
    let mut archive = ZipArchive::new(file.finish().expect("archive")).expect("open");
    let started = crate::test_clock::thread_cpu();
    let slide = PptxConverter::new(OfficeConfig::default())
        .parse_slide(&mut archive, 1)
        .expect("slide");
    let taken = crate::test_clock::thread_cpu().saturating_sub(started);
    assert_eq!(slide.title.as_deref(), Some("Heading"));
    assert!(taken < std::time::Duration::from_secs(5), "{taken:?}");
}
