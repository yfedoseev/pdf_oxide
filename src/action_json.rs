//! The JSON form of destinations and actions that the language bindings
//! hand to their callers (the catalog's `/OpenAction`, §12.3.2 and §12.6).
//!
//! Every destination and action is an object with a `type` field. An
//! action's `type` is its `/S` name (Table 198), so a caller matches on the
//! name the specification uses:
//!
//! - destination: `{"type": "named", "name"}` or
//!   `{"type": "explicit", "page", "fit", "params"}` (`page` 0-based,
//!   `params` with `null` for a `null` entry, Table 151);
//! - action: `{"type": "URI", "uri"}`, `{"type": "GoTo", "destination"}`,
//!   `GoToR` (`file`, `destination`), `GoToE` (`file`, `destination`,
//!   `target`), `Launch` (`file`), `Thread` (`file`, `thread`, `bead`),
//!   `Named` (`name`), `JavaScript` (`script`), `Hide` (`targets`, `hide`),
//!   `SubmitForm` (`url`, `fields`, `flags`), `ResetForm` (`fields`,
//!   `flags`), `ImportData` (`file`), `SetOCGState` (`state`,
//!   `preserve_rb`), `Rendition` (`operation`, `annotation`, `javascript`,
//!   `rendition`), `Sound` (`sound`, `params`, `volume`, `synchronous`,
//!   `repeat`, `mix`), `Movie` (`annotation`, `title`, `operation`, `activation`),
//!   and any other `/S` name with no further fields;
//! - an action target (a field, annotation, thread or bead) is
//!   `{"object": {"id", "gen"}}`, `{"name"}` or `{"index"}`;
//! - the open action is `{"kind": "destination", "destination"}` or
//!   `{"kind": "action", "action"}`.

use crate::annotations::{ActionTarget, EmbeddedTarget, LinkAction, LinkDestination, OpenAction};
use serde_json::{json, Value};

fn destination(d: &LinkDestination) -> Value {
    match d {
        LinkDestination::Named(name) => json!({ "type": "named", "name": name }),
        LinkDestination::Explicit {
            page,
            fit_type,
            params,
        } => json!({ "type": "explicit", "page": page, "fit": fit_type, "params": params }),
    }
}

fn optional_destination(d: &Option<LinkDestination>) -> Value {
    d.as_ref().map_or(Value::Null, destination)
}

fn target(t: &ActionTarget) -> Value {
    match t {
        ActionTarget::Object(r) => json!({ "object": { "id": r.id, "gen": r.gen } }),
        ActionTarget::Name(name) => json!({ "name": name }),
        ActionTarget::Index(i) => json!({ "index": i }),
    }
}

fn optional_target(t: &Option<ActionTarget>) -> Value {
    t.as_ref().map_or(Value::Null, target)
}

fn targets(ts: &[ActionTarget]) -> Value {
    ts.iter().map(target).collect()
}

fn embedded_target(t: &EmbeddedTarget) -> Value {
    json!({
        "parent": t.parent,
        "name": t.name,
        "page": optional_target(&t.page),
        "annotation": optional_target(&t.annotation),
    })
}

fn action(a: &LinkAction) -> Value {
    match a {
        LinkAction::Uri(uri) => json!({ "type": "URI", "uri": uri }),
        LinkAction::GoTo(d) => json!({ "type": "GoTo", "destination": destination(d) }),
        LinkAction::GoToRemote { file, destination } => json!({
            "type": "GoToR",
            "file": file,
            "destination": optional_destination(destination),
        }),
        LinkAction::GoToEmbedded {
            file,
            destination,
            target,
        } => json!({
            "type": "GoToE",
            "file": file,
            "destination": optional_destination(destination),
            "target": target.iter().map(embedded_target).collect::<Value>(),
        }),
        LinkAction::Launch { file } => json!({ "type": "Launch", "file": file }),
        LinkAction::Thread { file, thread, bead } => json!({
            "type": "Thread",
            "file": file,
            "thread": optional_target(thread),
            "bead": optional_target(bead),
        }),
        LinkAction::Named(name) => json!({ "type": "Named", "name": name }),
        LinkAction::JavaScript(script) => json!({ "type": "JavaScript", "script": script }),
        LinkAction::Hide { targets: t, hide } => {
            json!({ "type": "Hide", "targets": targets(t), "hide": hide })
        },
        LinkAction::SubmitForm { url, fields, flags } => json!({
            "type": "SubmitForm",
            "url": url,
            "fields": targets(fields),
            "flags": flags,
        }),
        LinkAction::ResetForm { fields, flags } => {
            json!({ "type": "ResetForm", "fields": targets(fields), "flags": flags })
        },
        LinkAction::ImportData { file } => json!({ "type": "ImportData", "file": file }),
        LinkAction::SetOcgState { state, preserve_rb } => json!({
            "type": "SetOCGState",
            "state": state
                .iter()
                .map(|(op, groups)| json!({ "state": op, "groups": groups }))
                .collect::<Value>(),
            "preserve_rb": preserve_rb,
        }),
        LinkAction::Rendition {
            operation,
            annotation,
            javascript,
            rendition,
        } => json!({
            "type": "Rendition",
            "operation": operation,
            "annotation": annotation,
            "javascript": javascript,
            "rendition": serde_json::to_value(rendition).unwrap_or(Value::Null),
        }),
        LinkAction::Sound {
            sound,
            params,
            volume,
            synchronous,
            repeat,
            mix,
        } => json!({
            "type": "Sound",
            "sound": sound,
            "params": serde_json::to_value(params).unwrap_or(Value::Null),
            "volume": volume,
            "synchronous": synchronous,
            "repeat": repeat,
            "mix": mix,
        }),
        LinkAction::Movie {
            annotation,
            title,
            operation,
            activation,
        } => json!({
            "type": "Movie",
            "annotation": annotation,
            "title": title,
            "operation": operation,
            "activation": serde_json::to_value(activation).unwrap_or(Value::Null),
        }),
        LinkAction::Other { action_type } => json!({ "type": action_type }),
    }
}

/// The JSON form of a document's open action (see the module docs).
pub fn open_action_value(open: &OpenAction) -> Value {
    match open {
        OpenAction::Destination(d) => {
            json!({ "kind": "destination", "destination": destination(d) })
        },
        OpenAction::Action(a) => json!({ "kind": "action", "action": action(a) }),
    }
}

/// The JSON form of a destination (see the module docs).
pub fn destination_value(d: &LinkDestination) -> Value {
    destination(d)
}

/// The JSON form of an action (see the module docs).
pub fn action_value(a: &LinkAction) -> Value {
    action(a)
}

#[cfg(test)]
mod tests {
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
}
