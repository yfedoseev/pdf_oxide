//! Every entry the reader exposes survives a save.
//!
//! The editor writes a full rewrite by copying what the catalog and pages
//! reach, and an incremental update by appending what changed; neither may
//! lose an entry it does not touch. One document carries the entries the
//! read API returns — optional content, viewer settings, actions, document
//! JavaScript, embedded and associated files, page-piece data, extensions,
//! web capture, slide shows, signature-field constraints, a 3D annotation,
//! and per page a thumbnail, transition, display duration, user unit, tab
//! order, viewports, separation information and boundary boxes — and each
//! read must return the same value after a full save, an incremental save,
//! and a save after an unrelated edit.

use pdf_oxide::associated_files::AfOwner;
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::piece_info::PieceOwner;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let xmp = r#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title><rdf:Alt><rdf:li xml:lang="x-default">Kept</rdf:li></rdf:Alt></dc:title></rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>"#;
    let thumb = vec![0x40u8; 8 * 8];
    let content = "BT /F1 12 Tf 20 100 Td (Body) Tj ET";
    let mut objects: Vec<Vec<u8>> = vec![
        // 1: catalog
        b"<< /Type /Catalog /Pages 2 0 R /Metadata 10 0 R \
           /OCProperties << /OCGs [11 0 R] /D << /OFF [11 0 R] /Order [11 0 R] >> >> \
           /ViewerPreferences << /HideToolbar true /Direction /R2L >> \
           /PageMode /UseOutlines /PageLayout /TwoColumnLeft \
           /OpenAction [3 0 R /Fit] \
           /AA << /WC << /S /JavaScript /JS (app.alert\\(1\\)) >> >> \
           /Names << /JavaScript << /Names [(init) 12 0 R] >> \
                     /EmbeddedFiles << /Names [(a.txt) 13 0 R] >> \
                     /AlternatePresentations << /Names [(Show) 15 0 R] >> \
                     /URLS << /Names [(http://example.com/) 18 0 R] >> >> \
           /SpiderInfo << /V 1.0 >> \
           /Collection << /Type /Collection /View /D >> \
           /AF [13 0 R] \
           /PieceInfo << /SyntheticApp << /LastModified (D:20200101000000Z) /Private 5 >> >> \
           /Extensions << /ADBE << /BaseVersion /1.7 /ExtensionLevel 3 >> >> \
           /AcroForm << /Fields [17 0 R] /SigFlags 1 >> >>"
            .to_vec(),
        // 2: pages
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        // 3: page
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /TrimBox [10 10 290 290] \
           /BleedBox [5 5 295 295] /Contents 4 0 R \
           /Resources << /Font << /F1 19 0 R >> >> /Annots [5 0 R 17 0 R] /Thumb 8 0 R \
           /Trans << /Type /Trans /S /Dissolve /D 2 >> /Dur 5 /UserUnit 2 /Tabs /S \
           /AA << /O << /S /JavaScript /JS (var o = 1;) >> >> \
           /VP [<< /Type /Viewport /BBox [0 0 100 100] /Name (view) >>] \
           /SeparationInfo << /Pages [3 0 R] /DeviceColorant /Cyan >> \
           /PieceInfo << /SyntheticApp << /LastModified (D:20210101000000Z) /Private 1 >> >> \
           /LastModified (D:20210101000000Z) /AF [13 0 R] >>"
            .to_vec(),
        // 4: content
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        // 5: 3D annotation
        b"<< /Type /Annot /Subtype /3D /Rect [100 100 200 200] /3DD 6 0 R /3DV 0 >>".to_vec(),
        // 6: 3D stream
        b"<< /Type /3D /Subtype /U3D /VA [<< /Type /3DView /XN (Front) /IN (f) >>] \
           /AN << /Subtype /Linear /PC 2 >> /Length 3 >>\nstream\nU3D\nendstream"
            .to_vec(),
        // 7: unused
        b"null".to_vec(),
        // 8: thumbnail
        {
            let mut s = format!(
                "<< /Width 8 /Height 8 /ColorSpace /DeviceGray /BitsPerComponent 8 /Length {} >>\nstream\n",
                thumb.len()
            )
            .into_bytes();
            s.extend_from_slice(&thumb);
            s.extend_from_slice(b"\nendstream");
            s
        },
        // 9: unused
        b"null".to_vec(),
        // 10: XMP
        format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{xmp}\nendstream",
            xmp.len()
        )
        .into_bytes(),
        // 11: optional content group
        b"<< /Type /OCG /Name (Layer) >>".to_vec(),
        // 12: JavaScript action
        b"<< /S /JavaScript /JS (var x = 1;) >>".to_vec(),
        // 13: file specification
        b"<< /Type /Filespec /F (a.txt) /UF (a.txt) /EF << /F 14 0 R >> /AFRelationship /Data \
           /RF << /F 20 0 R >> >>"
            .to_vec(),
        // 14: embedded file
        b"<< /Type /EmbeddedFile /Length 5 >>\nstream\nhello\nendstream".to_vec(),
        // 15: slide show
        b"<< /Type /SlideShow /Subtype /Embedded /Resources << /Names [(a.txt) 13 0 R] >> \
           /StartResource (a.txt) >>"
            .to_vec(),
        // 16: unused
        b"null".to_vec(),
        // 17: signature field
        b"<< /FT /Sig /T (sig) /Type /Annot /Subtype /Widget /Rect [0 0 0 0] /P 3 0 R \
           /Lock << /Type /SigFieldLock /Action /All >> \
           /SV << /Type /SV /Ff 1 /SubFilter [/adbe.pkcs7.detached] >> >>"
            .to_vec(),
        // 18: web capture content set
        b"<< /Type /SpiderContentSet /S /SPS /ID <01> /O [3 0 R] /SI << /AU (http://example.com/) >> >>"
            .to_vec(),
        // 19: font
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        // 20: related files array; 21: its file
        b"[(a.part) 21 0 R]".to_vec(),
        b"<< /Type /EmbeddedFile /Length 4 >>\nstream\npart\nendstream".to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter_mut().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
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

/// Each read, by name, as its debug text.
fn reads(doc: &PdfDocument) -> Vec<(&'static str, String)> {
    macro_rules! read {
        ($name:expr, $e:expr) => {
            ($name, format!("{:?}", $e))
        };
    }
    vec![
        read!("open_action", doc.open_action().unwrap()),
        read!("document_additional_actions", doc.document_additional_actions().unwrap()),
        read!("page_additional_actions", doc.page_additional_actions(0).unwrap()),
        read!("document_javascript", doc.document_javascript().unwrap()),
        read!("viewer_settings", doc.viewer_settings().unwrap()),
        read!("pdf_extensions", doc.pdf_extensions().unwrap()),
        read!("optional_content", doc.optional_content().unwrap()),
        read!("related_files", doc.related_files().unwrap()),
        read!("associated_files_doc", doc.associated_files(AfOwner::Document).unwrap()),
        read!("associated_files_page", doc.associated_files(AfOwner::Page(0)).unwrap()),
        read!("piece_info_doc", doc.piece_info(PieceOwner::Document).unwrap()),
        read!("piece_info_page", doc.piece_info(PieceOwner::Page(0)).unwrap()),
        read!("page_last_modified", doc.page_last_modified(0).unwrap()),
        read!("web_capture", doc.web_capture().unwrap()),
        read!("alternate_presentations", doc.alternate_presentations().unwrap()),
        read!("signature_field_constraints", doc.signature_field_constraints().unwrap()),
        read!("three_d", doc.three_d(0).unwrap()),
        read!("page_thumbnail", doc.page_thumbnail(0).unwrap().is_some()),
        read!("page_transition", doc.page_transition(0).unwrap()),
        read!("page_display_duration", doc.page_display_duration(0).unwrap()),
        read!("page_user_unit", doc.page_user_unit(0).unwrap()),
        read!("page_tab_order", doc.page_tab_order(0).unwrap()),
        read!("page_viewports", doc.page_viewports(0).unwrap()),
        read!("separation_info", doc.separation_info(0).unwrap()),
        read!("trim_box", doc.get_page_boundary_box(0, "TrimBox").unwrap()),
        read!("bleed_box", doc.get_page_boundary_box(0, "BleedBox").unwrap()),
        read!("xmp_title", doc.effective_metadata().unwrap().title),
    ]
}

/// The reads of a saved file that differ from the original's, skipping
/// the reads named in `changed` (what the edit itself changes).
fn differences(saved: Vec<u8>, changed: &[&str]) -> Vec<String> {
    let before = reads(&PdfDocument::from_bytes(pdf()).unwrap());
    let after = reads(&PdfDocument::from_bytes(saved).unwrap());
    before
        .into_iter()
        .zip(after)
        .filter(|((name, _), _)| !changed.contains(name))
        .filter(|((_, a), (_, b))| a != b)
        .map(|((name, a), (_, b))| format!("{name}:\n  before {a}\n  after  {b}"))
        .collect()
}

fn save_incremental(editor: &mut DocumentEditor, dir: &tempfile::TempDir) -> Vec<u8> {
    let out = dir.path().join("out.pdf");
    editor
        .save_with_options(&out, SaveOptions::incremental())
        .unwrap();
    std::fs::read(out).unwrap()
}

fn open(dir: &tempfile::TempDir) -> DocumentEditor {
    let input = dir.path().join("in.pdf");
    std::fs::write(&input, pdf()).unwrap();
    DocumentEditor::open(&input).unwrap()
}

/// The document carries every entry: no read comes back empty, so the
/// comparisons below compare something.
#[test]
fn test_every_read_has_a_value() {
    let empty: Vec<String> = reads(&PdfDocument::from_bytes(pdf()).unwrap())
        .into_iter()
        .filter(|(_, v)| v == "None" || v == "[]" || v == "false" || v.starts_with("Some([])"))
        .map(|(name, v)| format!("{name}: {v}"))
        .collect();
    assert!(empty.is_empty(), "{}", empty.join("\n"));
}

#[test]
fn test_a_full_save_keeps_every_read() {
    let dir = tempfile::tempdir().unwrap();
    let saved = open(&dir).save_to_bytes().unwrap();
    let diff = differences(saved, &[]);
    assert!(diff.is_empty(), "{}", diff.join("\n"));
}

#[test]
fn test_an_incremental_save_keeps_every_read() {
    let dir = tempfile::tempdir().unwrap();
    let mut editor = open(&dir);
    editor.set_title("Edited");
    let saved = save_incremental(&mut editor, &dir);
    let diff = differences(saved, &["xmp_title"]);
    assert!(diff.is_empty(), "{}", diff.join("\n"));
}

#[test]
fn test_a_full_save_after_unrelated_edits_keeps_every_read() {
    let dir = tempfile::tempdir().unwrap();
    let mut editor = open(&dir);
    editor.set_title("Edited");
    editor.set_page_rotation(0, 90).unwrap();
    let saved = editor.save_to_bytes().unwrap();
    let diff = differences(saved, &["xmp_title"]);
    assert!(diff.is_empty(), "{}", diff.join("\n"));
}
