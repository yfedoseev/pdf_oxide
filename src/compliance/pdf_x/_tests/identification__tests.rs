//! How a file says which PDF/X level it is.
//!
//! Up to PDF/X-3 the Info dictionary says it: `/GTS_PDFXVersion` holds the
//! level, and PDF/X-1a:2001 alone is version `PDF/X-1:2001` with the level in
//! `/GTS_PDFXConformance`. XMP metadata is required from PDF/X-4 on.
//!
//! The file: one empty page and an Info dictionary with the given keys.

use super::*;

fn identification_errors(level: PdfXLevel, info: Option<&str>) -> Vec<XErrorCode> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_string(),
    ];
    let mut trailer = String::new();
    if let Some(info) = info {
        objects.push(format!("<< /Trapped /False {info} >>"));
        trailer = "/Info 4 0 R".to_string();
    }
    let mut pdf = "%PDF-1.4\n".to_string();
    let mut offsets = Vec::new();
    for (i, object) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf += &format!("{} 0 obj\n{object}\nendobj\n", i + 1);
    }
    let xref = pdf.len();
    let size = objects.len() + 1;
    pdf += &format!("xref\n0 {size}\n0000000000 65535 f \n");
    for offset in offsets {
        pdf += &format!("{offset:010} 00000 n \n");
    }
    pdf +=
        &format!("trailer\n<< /Size {size} /Root 1 0 R {trailer} >>\nstartxref\n{xref}\n%%EOF\n");
    let document = PdfDocument::from_bytes(pdf.into_bytes()).unwrap();
    let result = validate_pdf_x(&document, level).unwrap();
    result
        .errors
        .iter()
        .map(|e| e.code)
        .filter(|c| {
            matches!(
                c,
                XErrorCode::GtsPdfxVersionMissing
                    | XErrorCode::GtsPdfxConformanceMissing
                    | XErrorCode::XmpMetadataMissing
            )
        })
        .collect()
}

#[test]
fn test_the_version_key_alone_identifies_a_1a_2003_or_x3_file() {
    for (level, info) in [
        (PdfXLevel::X1a2003, "/GTS_PDFXVersion (PDF/X-1a:2003)"),
        (PdfXLevel::X32002, "/GTS_PDFXVersion (PDF/X-3:2002)"),
        (PdfXLevel::X32003, "/GTS_PDFXVersion (PDF/X-3:2003)"),
    ] {
        assert_eq!(identification_errors(level, Some(info)), [], "{level}");
    }
}

#[test]
fn test_a_1a_2001_file_has_a_version_and_a_conformance_level() {
    let level = PdfXLevel::X1a2001;
    let both = "/GTS_PDFXVersion (PDF/X-1:2001) /GTS_PDFXConformance (PDF/X-1a:2001)";
    assert_eq!(identification_errors(level, Some(both)), []);
    assert_eq!(
        identification_errors(level, Some("/GTS_PDFXVersion (PDF/X-1:2001)")),
        [XErrorCode::GtsPdfxConformanceMissing]
    );
}

#[test]
fn test_a_file_that_names_another_level_or_none_is_not_of_the_level() {
    let level = PdfXLevel::X1a2003;
    for info in [Some("/GTS_PDFXVersion (PDF/X-3:2003)"), Some(""), None] {
        assert_eq!(
            identification_errors(level, info),
            [XErrorCode::GtsPdfxVersionMissing],
            "{info:?}"
        );
    }
}

#[test]
fn test_an_x4_file_is_identified_in_its_metadata() {
    assert_eq!(identification_errors(PdfXLevel::X4, Some("")), [XErrorCode::XmpMetadataMissing]);
}
