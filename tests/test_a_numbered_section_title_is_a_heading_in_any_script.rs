//! A section title led by its dotted number (`2.3 Optimization`) is a
//! heading in any script, whether the script's letters have case or not:
//! `2.3 研究方法` is a section as `2.3 Методы` is.

mod common;

use common::scripts::{type0_page, Placed};
use pdf_oxide::PdfDocument;

#[test]
fn test_a_numbered_section_title_is_a_heading_in_any_script() {
    let mut failures = Vec::new();
    for title in [
        "2.3 Optimization",
        "2.3 Методы оценки",
        "2.3 研究方法",
        "2.3 研究の方法",
        "2.3 วิธีการวิจัย",
    ] {
        let mut runs = vec![Placed {
            x: 72.0,
            y: 700.0,
            size: 16.0,
            text: title.to_string(),
        }];
        for k in 0..6 {
            runs.push(Placed {
                x: 72.0,
                y: 660.0 - 13.0 * k as f32,
                size: 10.0,
                text: "the river and the field in the light of the morning".to_string(),
            });
        }
        let doc = PdfDocument::from_bytes(type0_page(&runs, false)).unwrap();
        let md = doc.to_markdown(0, &Default::default()).unwrap();
        if !md.lines().any(|l| l.starts_with('#') && l.contains(title)) {
            failures.push(format!("{title:?} is no heading: {md:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
