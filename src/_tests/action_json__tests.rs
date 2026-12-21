use super::*;
use crate::object::ObjectRef;

#[test]
fn test_an_explicit_destination_keeps_its_page_fit_and_null_params() {
    let v = open_action_value(&OpenAction::Destination(LinkDestination::Explicit {
        page: 2,
        fit_type: "XYZ".into(),
        params: vec![None, Some(700.0), Some(2.0)],
    }));
    assert_eq!(
        v,
        json!({ "kind": "destination", "destination": {
            "type": "explicit", "page": 2, "fit": "XYZ", "params": [null, 700.0, 2.0]
        }})
    );
}

#[test]
fn test_an_action_is_typed_by_its_s_name() {
    let cases = [
        (LinkAction::Uri("https://example.com".into()), "URI"),
        (LinkAction::Named("NextPage".into()), "Named"),
        (LinkAction::JavaScript("app.alert(1)".into()), "JavaScript"),
        (
            LinkAction::GoToRemote {
                file: "other.pdf".into(),
                destination: None,
            },
            "GoToR",
        ),
        (
            LinkAction::SetOcgState {
                state: vec![("OFF".into(), vec![ObjectRef::new(7, 0)])],
                preserve_rb: true,
            },
            "SetOCGState",
        ),
        (
            LinkAction::Other {
                action_type: "Trans".into(),
            },
            "Trans",
        ),
    ];
    for (a, name) in cases {
        let v = open_action_value(&OpenAction::Action(a));
        assert_eq!(v["kind"], "action");
        assert_eq!(v["action"]["type"], name, "{v}");
    }
}

#[test]
fn test_action_targets_name_an_object_a_name_or_an_index() {
    let v = action_value(&LinkAction::Hide {
        targets: vec![
            ActionTarget::Object(ObjectRef::new(9, 1)),
            ActionTarget::Name("total".into()),
            ActionTarget::Index(3),
        ],
        hide: false,
    });
    assert_eq!(
        v["targets"],
        json!([{ "object": { "id": 9, "gen": 1 } }, { "name": "total" }, { "index": 3 }])
    );
    assert_eq!(v["hide"], false);
}

#[test]
fn test_a_named_destination_carries_its_name() {
    let v = destination_value(&LinkDestination::Named("chapter".into()));
    assert_eq!(v, json!({ "type": "named", "name": "chapter" }));
}
