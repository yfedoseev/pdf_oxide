//! A link's file specification is read by its dictionary and string rules.
//!
//! ISO 32000-1 §7.11.3 (Table 44): `/UF` is the preferred, Unicode name;
//! `/F` is a file specification string, or a URL when `/FS` is `/URL`
//! (§7.11.5); `/Unix`, `/Mac` and `/DOS` stand in when `/F` is absent.
//! §7.11.2: a file specification string is split into components on
//! SOLIDUS, a REVERSE SOLIDUS escaping the byte after it. A GoToR action
//! took `/F` as a raw string: a dictionary with only `/UF` or a platform
//! entry lost its target, and a URL was indistinguishable from a path.

use pdf_oxide::annotations::LinkAction;
use pdf_oxide::file_spec::FileSpecification;
use pdf_oxide::PdfDocument;

fn page_with_remote_links() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Annots [4 0 R 5 0 R 6 0 R 7 0 R] >>"
            .to_string(),
        // /UF (UTF-16BE "Résumé.pdf") wins over the ASCII /F.
        "<< /Type /Annot /Subtype /Link /Rect [72 700 200 720] \
         /A << /S /GoToR /D [0 /Fit] /F << /Type /Filespec /F (Resume.pdf) \
         /UF <FEFF005200E900730075006D00E9002E007000640066> >> >> >>"
            .to_string(),
        // A URL file system: /F is a URL, not a path.
        "<< /Type /Annot /Subtype /Link /Rect [72 650 200 670] \
         /A << /S /GoToR /D [0 /Fit] /F << /Type /Filespec /FS /URL \
         /F (https://example.com/docs/a.pdf) >> >> >>"
            .to_string(),
        // Only the obsolescent /Unix entry names the file.
        "<< /Type /Annot /Subtype /Link /Rect [72 600 200 620] \
         /A << /S /GoToR /D [0 /Fit] /F << /Type /Filespec /Unix (docs/b.pdf) >> >> >>"
            .to_string(),
        // A string whose second component holds an escaped SOLIDUS.
        "<< /Type /Annot /Subtype /Link /Rect [72 550 200 570] \
         /A << /S /GoToR /D [0 /Fit] /F (../in\\\\/out.pdf) >> >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn remote_file(action: &Option<LinkAction>) -> &str {
    match action {
        Some(LinkAction::GoToRemote { file, .. }) => file,
        other => panic!("not a GoToR action: {other:?}"),
    }
}

#[test]
fn test_remote_link_file_specifications_follow_table_44() {
    let doc = PdfDocument::from_bytes(page_with_remote_links()).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots.len(), 4);

    assert_eq!(remote_file(&annots[0].action), "Résumé.pdf", "/UF was not preferred");

    assert_eq!(remote_file(&annots[1].action), "https://example.com/docs/a.pdf");
    assert_eq!(
        annots[1].file_specification,
        Some(FileSpecification::Url("https://example.com/docs/a.pdf".to_string())),
        "a /FS /URL specification was read as a file path"
    );

    assert_eq!(remote_file(&annots[2].action), "docs/b.pdf", "the /Unix entry was ignored");

    let Some(FileSpecification::File { path, .. }) = &annots[3].file_specification else {
        panic!("no file specification: {:?}", annots[3].file_specification);
    };
    assert!(!path.is_absolute());
    assert_eq!(path.components(), [b"..".to_vec(), b"in/out.pdf".to_vec()]);
}
