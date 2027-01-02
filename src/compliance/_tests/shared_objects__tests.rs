//! What many places of a file name is looked at once by the validations and the conversion.

use crate::compliance::{validate_pdf_x, PdfXLevel, XComplianceError, XErrorCode};
use crate::document::PdfDocument;
use crate::error::Result;

/// A file of `objects`, numbered from 1; the first is the catalog.
fn file_of(objects: &[String]) -> Vec<u8> {
    use std::fmt::Write as _;
    let mut file = "%PDF-1.7\n".to_string();
    let mut table = format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for (at, object) in objects.iter().enumerate() {
        writeln!(table, "{:010} 00000 n ", file.len()).expect("written");
        write!(file, "{} 0 obj\n{object}\nendobj\n", at + 1).expect("written");
    }
    let start = file.len();
    write!(
        file,
        "{table}trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n",
        objects.len() + 1
    )
    .expect("written");
    file.into_bytes()
}

/// Two pages with `of_page` each, and `objects` from number 5 on.
fn two_pages(of_page: &str, objects: &[&str]) -> Vec<u8> {
    let page = format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] {of_page} >>");
    let mut all = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        page.clone(),
        page,
    ];
    all.extend(objects.iter().map(|object| (*object).to_string()));
    file_of(&all)
}

#[test]
fn test_an_annotation_is_looked_at_once() -> Result<()> {
    let annotation = "<< /Type /Annot /Subtype /Sound /Rect [0 0 9 9] >>";
    let warned = |of_page: &str, objects: &[&str]| -> Result<_> {
        let document = PdfDocument::from_bytes(two_pages(of_page, objects))?;
        let result = validate_pdf_x(&document, PdfXLevel::X4)?;
        let of_annotations = result
            .warnings
            .iter()
            .filter(|warning| warning.code == XErrorCode::AnnotationNotAllowed)
            .map(|warning| (warning.page, warning.message.clone()))
            .collect::<Vec<_>>();
        Ok((result.stats.annotations_checked, of_annotations))
    };
    let message = "Annotation type 'Sound' may not be allowed in PDF/X".to_string();
    let list = format!("[{}]", "5 0 R ".repeat(3000));
    let in_page = format!("/Annots {list}");
    assert_eq!(warned(&in_page, &[annotation])?, (1, vec![(Some(0), message.clone())]));
    assert_eq!(
        warned("/Annots 6 0 R", &[annotation, &list])?,
        (1, vec![(Some(0), message.clone())])
    );
    // Those written in the pages are another one each.
    let in_page = format!("/Annots [{annotation}]");
    assert_eq!(
        warned(&in_page, &[])?,
        (2, vec![(Some(0), message.clone()), (Some(1), message)])
    );
    Ok(())
}

/// Forms that share their resources use no more transparency than one of them.
#[test]
fn test_resources_that_forms_share_are_scanned_once() -> Result<()> {
    let form = "<< /Type /XObject /Subtype /Form /BBox [0 0 9 9] /Resources 7 0 R /Length 0 >>\n\
                stream\n\nendstream";
    let bytes = two_pages(
        "/Resources << /XObject << /A 5 0 R /B 6 0 R >> >>",
        &[form, form, "<< /ExtGState << /G << /ca 0.5 >> >> >>"],
    );
    let document = PdfDocument::from_bytes(bytes)?;
    let mut found = Vec::new();
    super::transparency::PageTransparency::of(&document).each_on_page(0, |one| {
        found.push(one.describe());
        true
    })?;
    assert_eq!(found, ["ExtGState 'G' sets /ca 0.5 (less than fully opaque)"]);
    Ok(())
}

/// Each page is told of what it uses, and resources that pages share are read once.
#[test]
fn test_resources_that_pages_share_are_scanned_once() -> Result<()> {
    let bytes = two_pages(
        "/Resources 5 0 R",
        &[
            "<< /XObject << /I 6 0 R >> /ExtGState << /G << /ca 0.5 >> >> >>",
            "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /SMask 7 0 R /Length 0 >>\n\
             stream\n\nendstream",
            "null",
        ],
    );
    let document = PdfDocument::from_bytes(bytes)?;
    let mut transparency = super::transparency::PageTransparency::of(&document);
    let mut loads = Vec::new();
    for page in 0..2 {
        let before = document
            .object_loads
            .load(std::sync::atomic::Ordering::Relaxed);
        let mut found = Vec::new();
        transparency.each_on_page(page, |one| {
            found.push(one.describe());
            true
        })?;
        let expected = [
            "ExtGState 'G' sets /ca 0.5 (less than fully opaque)",
            "image XObject 'I' carries a soft mask (/SMask)",
        ];
        assert_eq!(found, expected);
        loads.push(
            document
                .object_loads
                .load(std::sync::atomic::Ordering::Relaxed)
                - before,
        );
    }
    assert!(loads[1] + 2 <= loads[0], "{loads:?}");
    Ok(())
}

/// Fonts of one name are one font to embed, with the same outcome for all of them.
#[cfg(feature = "rendering")]
#[test]
fn test_a_font_named_by_many_objects_is_embedded_once() -> Result<()> {
    use crate::compliance::{convert_to_pdf_a, types::ErrorCode, ActionType, PdfALevel};
    let font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";
    let bytes =
        two_pages("/Resources << /Font << /A 5 0 R /B 6 0 R /C 7 0 R >> >>", &[font, font, font]);
    let result = convert_to_pdf_a(&mut PdfDocument::from_bytes(bytes)?, PdfALevel::A2b)?;
    let embedded = result
        .actions
        .iter()
        .filter(|action| action.action_type == ActionType::EmbeddedFont)
        .count();
    let refused = result
        .errors
        .iter()
        .filter(|error| error.error_code == ErrorCode::FontNotEmbedded)
        .count();
    assert_eq!(embedded + refused, 1);
    Ok(())
}

/// What a file names is quoted in a finding as far as it can be read.
#[test]
fn test_a_finding_does_not_quote_a_name_of_any_length() {
    let message = XComplianceError::new(XErrorCode::AnnotationNotAllowed, "n".repeat(1 << 20));
    assert_eq!(message.message, "n".repeat(1000) + "\u{2026}");
}

/// A validation that lists no more stops the walk, and what is kept of the resources that
/// pages share is bounded in all of them together.
#[test]
fn test_a_walk_of_transparency_stops_and_keeps_a_bounded_list() -> Result<()> {
    use std::sync::atomic::Ordering::Relaxed;
    const SHARED_STATES: usize = 60_000;
    let states: String = (0..SHARED_STATES)
        .map(|i| format!("/G{i} 9 0 R "))
        .collect();
    let resources = format!("<< /ExtGState << {states} >> >>");
    let page = |own: u32| {
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Resources {own} 0 R >>")
    };
    let bytes = file_of(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R 6 0 R] /Count 4 >>".to_string(),
        page(7),
        page(7),
        page(8),
        page(8),
        resources.clone(),
        resources,
        "<< /ca 0.5 >>".to_string(),
    ]);
    let document = PdfDocument::from_bytes(bytes)?;
    let mut transparency = super::transparency::PageTransparency::of(&document);
    let mut walked = Vec::new();
    for page in 0..4 {
        let before = document.object_loads.load(Relaxed);
        let mut found = 0;
        let goes_on = transparency.each_on_page(page, |_| {
            found += 1;
            true
        })?;
        let is_read = document.object_loads.load(Relaxed) - before >= SHARED_STATES;
        walked.push((found, goes_on, is_read));
    }
    // The second list has no room beside the first, and is made again.
    assert_eq!(
        walked,
        [
            (SHARED_STATES, true, true),
            (SHARED_STATES, true, false),
            (SHARED_STATES, true, true),
            (SHARED_STATES, true, true)
        ]
    );
    let mut found = 0;
    let goes_on = transparency.each_on_page(0, |_| {
        found += 1;
        found < 3
    })?;
    assert_eq!((found, goes_on), (3, false));
    Ok(())
}
