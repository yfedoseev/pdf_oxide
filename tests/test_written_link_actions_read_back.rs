//! Every action type the writer offers reads back as written.
//!
//! ISO 32000-1 §12.6.4, Table 198: GoToE, Thread, Named, Hide, SubmitForm,
//! ResetForm, ImportData, Trans, Movie, Sound, SetOCGState and GoTo3DView
//! actions, URI `/IsMap`, and `/Next` chains (§12.6.2). The writer could
//! produce only URI, GoTo, GoToR, Launch and JavaScript.

use pdf_oxide::annotations::{ActionTarget, EmbeddedTarget, LinkAction as Read};
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::{EmbeddedTargetStep, LinkAction, LinkAnnotation, PdfWriter, SoundData};
use pdf_oxide::PdfDocument;

fn actions() -> Vec<LinkAction> {
    vec![
        LinkAction::UriIsMap("https://example.com/map".to_string()),
        LinkAction::GoToEmbedded {
            file: None,
            target: vec![EmbeddedTargetStep::child("attachment.pdf")],
            page: 2,
        },
        LinkAction::Thread {
            file: None,
            title: "Story".to_string(),
        },
        LinkAction::Named("NextPage".to_string()),
        LinkAction::Hide {
            fields: vec!["name".to_string()],
            hide: false,
        },
        LinkAction::SubmitForm {
            url: "https://example.com/submit".to_string(),
            fields: vec!["name".to_string()],
            flags: 4,
        },
        LinkAction::ResetForm {
            fields: Vec::new(),
            flags: 0,
        },
        LinkAction::ImportData("values.fdf".to_string()),
        LinkAction::Trans {
            style: "Dissolve".to_string(),
            duration: 1.5,
        },
        LinkAction::Movie {
            title: "Intro".to_string(),
            operation: "Play".to_string(),
        },
        LinkAction::SetOcgState {
            state: vec![("Toggle".to_string(), vec![ObjectRef::new(99, 0)])],
            preserve_rb: true,
        },
        LinkAction::GoTo3DView {
            annotation: ObjectRef::new(98, 0),
            view: "Front".to_string(),
        },
        LinkAction::Chain(vec![
            LinkAction::Named("FirstPage".to_string()),
            LinkAction::Sound(SoundData::new(vec![1u8, 2, 3, 4], 8000)),
            LinkAction::JavaScript("app.beep(0);".to_string()),
        ]),
    ]
}

fn pdf() -> Vec<u8> {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(612.0, 792.0);
        for (i, action) in actions().into_iter().enumerate() {
            let y = 700.0 - 30.0 * i as f32;
            page.add_annotation(LinkAnnotation::with_action(
                Rect::new(72.0, y, 100.0, 20.0),
                action,
            ));
        }
    }
    writer.finish().expect("the writer finishes")
}

#[test]
fn test_written_actions_read_back() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    let read: Vec<Read> = annots.iter().map(|a| a.action.clone().unwrap()).collect();

    assert_eq!(read[0], Read::Uri("https://example.com/map".to_string()));
    assert!(annots[0].uri_is_map, "/IsMap was not written");
    let Read::GoToEmbedded { target, .. } = &read[1] else {
        panic!("not GoToE: {:?}", read[1]);
    };
    assert_eq!(
        target,
        &vec![EmbeddedTarget {
            parent: false,
            name: Some("attachment.pdf".to_string()),
            page: None,
            annotation: None,
        }]
    );
    assert_eq!(
        read[2],
        Read::Thread {
            file: None,
            thread: Some(ActionTarget::Name("Story".to_string())),
            bead: None,
        }
    );
    assert_eq!(read[3], Read::Named("NextPage".to_string()));
    assert_eq!(
        read[4],
        Read::Hide {
            targets: vec![ActionTarget::Name("name".to_string())],
            hide: false,
        }
    );
    assert_eq!(
        read[5],
        Read::SubmitForm {
            url: Some("https://example.com/submit".to_string()),
            fields: vec![ActionTarget::Name("name".to_string())],
            flags: 4,
        }
    );
    assert_eq!(
        read[6],
        Read::ResetForm {
            fields: Vec::new(),
            flags: 0,
        }
    );
    assert_eq!(
        read[7],
        Read::ImportData {
            file: Some("values.fdf".to_string()),
        }
    );

    // A movie action is read whole (§12.6.4.9, Table 209): the movie it
    // names by title and what it does to it.
    assert!(
        matches!(
            &read[9],
            Read::Movie { annotation: None, title: Some(t), operation, .. }
                if t == "Intro" && operation == "Play"
        ),
        "{:?}",
        read[9]
    );
    for (i, kind) in [(8, "Trans"), (11, "GoTo3DView")] {
        assert_eq!(
            read[i],
            Read::Other {
                action_type: kind.to_string()
            }
        );
    }
    let raw_of = |i: usize| annots[i].raw_dict.clone().expect("raw dictionary");
    let trans = raw_of(8)["A"].as_dict().unwrap()["Trans"].clone();
    assert_eq!(trans.as_dict().unwrap().get("S"), Some(&Object::Name("Dissolve".to_string())));
    assert_eq!(
        raw_of(9)["A"].as_dict().unwrap().get("Operation"),
        Some(&Object::Name("Play".to_string()))
    );
    assert_eq!(
        read[10],
        Read::SetOcgState {
            state: vec![("Toggle".to_string(), vec![ObjectRef::new(99, 0)])],
            preserve_rb: true,
        }
    );
    assert_eq!(
        raw_of(11)["A"].as_dict().unwrap().get("TA"),
        Some(&Object::Reference(ObjectRef::new(98, 0)))
    );

    // The chain: FirstPage, then /Next [Sound, JavaScript], the Sound
    // action pointing at its stream.
    assert_eq!(read[12], Read::Named("FirstPage".to_string()));
    let raw = annots[12].raw_dict.as_ref().expect("raw dictionary");
    let action = raw.get("A").and_then(Object::as_dict).expect("/A");
    let Some(Object::Array(next)) = action.get("Next") else {
        panic!("no /Next chain: {action:?}");
    };
    let sound = next[0].as_dict().expect("Sound action");
    assert_eq!(sound.get("S"), Some(&Object::Name("Sound".to_string())));
    let stream: ObjectRef = sound["Sound"].as_reference().expect("/Sound");
    let data = doc
        .load_object(stream)
        .unwrap()
        .decode_stream_data()
        .unwrap();
    assert_eq!(data, vec![1u8, 2, 3, 4]);
    let js = next[1].as_dict().expect("JavaScript action");
    assert_eq!(js.get("S"), Some(&Object::Name("JavaScript".to_string())));
}
