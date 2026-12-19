//! Selector renditions and media players are written.
//!
//! ISO 32000-1 §13.2.3.3, Table 272: a selector rendition lists renditions
//! in order of preference, the first viable one playing; §13.2.7, Tables
//! 290-292: a media players dictionary names the players that must, may or
//! must not play the media, each by a software identifier. The writer could
//! produce neither, so a screen annotation offered exactly one rendition
//! and no player preference.

use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::writer::{
    MediaClip, MediaPlayParams, MediaPlayers, MediaRendition, PdfWriter, ScreenAnnotation,
    SoftwareIdentifier,
};
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let players = MediaPlayers {
        must_use: vec![SoftwareIdentifier::new("vnd.adobe.swname:ADBE_Acrobat")
            .with_versions(vec![9], Vec::new())],
        not_used: vec![SoftwareIdentifier::new("vnd.example:OldPlayer")],
        ..Default::default()
    };
    let primary =
        MediaRendition::new(MediaClip::new("clip.webm", vec![1u8; 8]).with_mime_type("video/webm"))
            .with_play_params(MediaPlayParams::new().with_players(players));
    let fallback =
        MediaRendition::new(MediaClip::new("clip.mp4", vec![2u8; 8]).with_mime_type("video/mp4"));
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(612.0, 792.0);
        page.add_annotation(
            ScreenAnnotation::new(Rect::new(72.0, 400.0, 160.0, 90.0), primary)
                .with_alternative(fallback),
        );
    }
    writer.finish().expect("the writer finishes")
}

#[test]
fn test_a_screen_with_an_alternative_plays_a_selector_rendition() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    let raw = annots[0].raw_dict.as_ref().expect("raw dictionary");
    let action = raw.get("A").and_then(Object::as_dict).expect("an action");
    let selector = doc
        .load_object(action["R"].as_reference().expect("/R"))
        .unwrap();
    let selector = selector.as_dict().unwrap();
    assert_eq!(selector.get("S"), Some(&Object::Name("SR".to_string())));
    let Some(Object::Array(choices)) = selector.get("R") else {
        panic!("no rendition list: {selector:?}");
    };
    assert_eq!(choices.len(), 2, "both renditions are offered");

    let first = doc.load_object(choices[0].as_reference().unwrap()).unwrap();
    let first = first.as_dict().unwrap();
    assert_eq!(first.get("S"), Some(&Object::Name("MR".to_string())));
    let clip = doc.load_object(first["C"].as_reference().unwrap()).unwrap();
    assert_eq!(clip.as_dict().unwrap().get("CT"), Some(&Object::text_string("video/webm")));

    // The primary's play parameters carry its media players (Table 279 /PL).
    let play = first
        .get("P")
        .and_then(Object::as_dict)
        .expect("play parameters");
    let players = play.get("PL").and_then(Object::as_dict).expect("/PL");
    let Some(Object::Array(must)) = players.get("MU") else {
        panic!("no /MU: {players:?}");
    };
    let pid = must[0].as_dict().unwrap()["PID"].as_dict().unwrap().clone();
    assert_eq!(pid.get("U"), Some(&Object::String(b"vnd.adobe.swname:ADBE_Acrobat".to_vec())));
    assert_eq!(pid.get("L"), Some(&Object::Array(vec![Object::Integer(9)])));
    assert!(players.contains_key("NU"));

    let second = doc.load_object(choices[1].as_reference().unwrap()).unwrap();
    let clip = doc
        .load_object(second.as_dict().unwrap()["C"].as_reference().unwrap())
        .unwrap();
    assert_eq!(clip.as_dict().unwrap().get("CT"), Some(&Object::text_string("video/mp4")));
}
