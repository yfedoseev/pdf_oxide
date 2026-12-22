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
#[path = "_tests/action_json__tests.rs"]
mod tests;
