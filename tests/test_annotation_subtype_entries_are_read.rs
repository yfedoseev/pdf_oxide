//! Each annotation subtype's own entries are read, with their defaults.
//!
//! ISO 32000-1 §12.5.6: a FreeText annotation has its default appearance,
//! quadding, rich text, callout and intent (Table 174), a Line its points,
//! line endings, leaders and caption (Table 175), a Link its highlighting
//! mode and previous URI action (Table 173), a FileAttachment its file and
//! icon (Table 184), a Sound its sound and icon (Table 185), a Screen its
//! title and action (Table 187), and a 3D annotation its artwork and view
//! (Table 298). `Annotation` had no field for any of them.

use pdf_oxide::annotations::{LinkAction, SubtypeEntries};
use pdf_oxide::file_spec::FileSpecification;
use pdf_oxide::object::ObjectRef;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let annots = [
        "<< /Type /Annot /Subtype /FreeText /Rect [10 10 100 40] /DA (/Helv 12 Tf 0 g) /Q 1 \
         /RC (<p>Hello</p>) /CL [10 10 50 50 60 40] /IT /FreeTextCallout /BE << /S /C /I 1 >> \
         /RD [1 2 3 4] /LE /OpenArrow >>",
        "<< /Type /Annot /Subtype /Line /Rect [0 0 100 100] /L [10 20 90 80] \
         /LE [/Circle /ClosedArrow] /LL 5 /Cap true /CP /Top /IT /LineDimension >>",
        "<< /Type /Annot /Subtype /Line /Rect [0 0 100 100] /L [0 0 1 1] >>",
        "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /H /P \
         /PA << /S /URI /URI (https://example.com/old) >> >>",
        "<< /Type /Annot /Subtype /FileAttachment /Rect [0 0 10 10] /Name /Paperclip \
         /FS << /Type /Filespec /F (data.csv) >> >>",
        "<< /Type /Annot /Subtype /Sound /Rect [0 0 10 10] /Sound 12 0 R >>",
        "<< /Type /Annot /Subtype /Screen /Rect [0 0 10 10] /T (Player) \
         /A << /S /Rendition /OP 0 /AN 9 0 R >> >>",
        "<< /Type /Annot /Subtype /3D /Rect [0 0 10 10] /3DD 13 0 R /3DI false /3DB [0 0 5 5] >>",
    ];
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [{}] >>",
            (4..4 + annots.len())
                .map(|n| format!("{n} 0 R"))
                .collect::<Vec<_>>()
                .join(" ")
        ),
    ];
    objects.extend(annots.iter().map(|a| a.to_string()));
    objects.push("<< /Type /Sound /R 8000 /Length 0 >>\nstream\n\nendstream".to_string());
    objects.push("<< /Type /3D /Subtype /U3D /Length 0 >>\nstream\n\nendstream".to_string());
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_subtype_entries_are_read_with_their_defaults() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    let entries: Vec<SubtypeEntries> = annots
        .iter()
        .map(|a| a.subtype_entries.clone().expect("no subtype entries"))
        .collect();

    let SubtypeEntries::FreeText {
        default_appearance,
        quadding,
        rich_text,
        callout,
        intent,
        border_effect,
        rect_differences,
        line_ending,
        ..
    } = &entries[0]
    else {
        panic!("not FreeText: {:?}", entries[0]);
    };
    assert_eq!(default_appearance.as_deref(), Some("/Helv 12 Tf 0 g"));
    assert_eq!(*quadding, 1);
    assert_eq!(rich_text.as_deref(), Some("<p>Hello</p>"));
    assert_eq!(callout, &vec![10.0, 10.0, 50.0, 50.0, 60.0, 40.0]);
    assert_eq!(intent.as_deref(), Some("FreeTextCallout"));
    let effect = border_effect.as_ref().expect("no border effect");
    assert_eq!((effect.style.as_str(), effect.intensity), ("C", 1.0));
    assert_eq!(*rect_differences, Some([1.0, 2.0, 3.0, 4.0]));
    assert_eq!(line_ending, "OpenArrow");

    let SubtypeEntries::Line {
        points,
        line_endings,
        leader_length,
        caption,
        caption_position,
        intent,
        ..
    } = &entries[1]
    else {
        panic!("not Line: {:?}", entries[1]);
    };
    assert_eq!(*points, Some([10.0, 20.0, 90.0, 80.0]));
    assert_eq!(line_endings, &["Circle".to_string(), "ClosedArrow".to_string()]);
    assert_eq!(*leader_length, 5.0);
    assert!(*caption);
    assert_eq!(caption_position, "Top");
    assert_eq!(intent.as_deref(), Some("LineDimension"));

    // **The control.** A bare line takes Table 175's defaults.
    let SubtypeEntries::Line {
        line_endings,
        caption,
        caption_position,
        caption_offset,
        ..
    } = &entries[2]
    else {
        panic!("not Line: {:?}", entries[2]);
    };
    assert_eq!(line_endings, &["None".to_string(), "None".to_string()]);
    assert!(!*caption);
    assert_eq!(caption_position, "Inline");
    assert_eq!(*caption_offset, [0.0, 0.0]);

    assert_eq!(
        entries[3],
        SubtypeEntries::Link {
            highlight: "P".to_string(),
            previous_uri_action: Some(LinkAction::Uri("https://example.com/old".to_string())),
        }
    );
    assert_eq!(
        entries[4],
        SubtypeEntries::FileAttachment {
            icon: "Paperclip".to_string(),
        }
    );
    assert_eq!(
        annots[4]
            .file_specification
            .as_ref()
            .map(FileSpecification::name),
        Some("data.csv"),
        "a file attachment's /FS was not read"
    );
    let SubtypeEntries::Sound {
        sound,
        params,
        icon,
    } = &entries[5]
    else {
        panic!("not a sound: {:?}", entries[5]);
    };
    assert_eq!(*sound, Some(ObjectRef::new(12, 0)));
    assert_eq!(icon, "Speaker");
    // Table 294: /R as written, the other entries their defaults.
    let params = params.as_ref().expect("the sound stream's parameters");
    assert_eq!(
        (
            params.rate,
            params.channels,
            params.bits,
            params.encoding.as_str(),
            params.compression.as_deref()
        ),
        (Some(8000.0), 1, 8, "Raw", None)
    );
    assert_eq!(
        entries[6],
        SubtypeEntries::Screen {
            title: Some("Player".to_string()),
            action: Some(LinkAction::Rendition {
                operation: Some(0),
                annotation: Some(ObjectRef::new(9, 0)),
                javascript: None,
                rendition: None,
            }),
            appearance_characteristics: None,
        }
    );
    let SubtypeEntries::ThreeD {
        artwork,
        interactive,
        view_box,
        ..
    } = &entries[7]
    else {
        panic!("not 3D: {:?}", entries[7]);
    };
    assert_eq!(*artwork, Some(ObjectRef::new(13, 0)));
    assert!(!*interactive);
    assert_eq!(*view_box, Some([0.0, 0.0, 5.0, 5.0]));
}
