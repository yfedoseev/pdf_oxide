//! The document and page reads the language bindings reach as JSON: one
//! entry point, [`read_json`], that answers each by name, and the
//! serialisers the read modules' `Serialize` derives use for bytes and PDF
//! objects.
//!
//! Each read's JSON is its Rust type serialised with serde: a struct is an
//! object of its fields by their Rust names, `Option::None` is `null`, a
//! unit enum variant is its name (`"Dissolve"`) and a variant with data is
//! `{"Variant": data}`. Two encodings are fixed here:
//!
//! - a byte string (an embedded file, a 3D stream, an identifier) is
//!   base64, standard alphabet with padding (RFC 4648 §4);
//! - a PDF object kept as written is `null`, a boolean, a number,
//!   `{"name": "N"}`, `{"string": "text"}` (a text string decoded as
//!   §7.9.2.2 says), an array, `{"dict": {...}}`, `{"stream": {"dict":
//!   {...}, "length": n}}` or `{"ref": {"id", "gen"}}`.
//!
//! The names [`read_json`] answers, with the page argument each takes
//! (`-` none, `page` a page index, `page?` a page index or none for the
//! document) and the string argument (`arg`):
//!
//! | name | page | arg | answer |
//! |---|---|---|---|
//! | `effective_metadata` | - | - | the document information with the XMP metadata's precedence applied (§14.3.2) |
//! | `file_identifier` | - | - | the trailer `/ID` pair, or `null` |
//! | `optional_content` | - | - | `/OCProperties`, or `null` |
//! | `document_actions` | - | - | the catalog's `/AA`: `[{event, action}]` |
//! | `signature_field_constraints` | - | - | `/Lock` and `/SV` of each signature field |
//! | `extensions` | - | - | the catalog's `/Extensions` |
//! | `collection_items` | - | - | the portable collection's items |
//! | `alternate_presentations` | - | - | the slide shows |
//! | `related_files` | - | - | `/RF` arrays: `[{name, files: [{name, data}]}]` |
//! | `document_javascript` | - | - | `[{name, script}]` |
//! | `web_capture` | - | - | the web capture information, or `null` |
//! | `name_tree` | - | tree key (`Dests`, `AP`, `JavaScript`, `Pages`, `Templates`, `IDS`, `URLS`, `EmbeddedFiles`, `AlternatePresentations`, `Renditions`) | `[{name, value}]` |
//! | `structure_element` | - | the element's `/ID` | the element, or `null` |
//! | `associated_files` | page? | - | the `/AF` files of the page or the document |
//! | `piece_info` | page? | - | the `/PieceInfo` of the page or the document |
//! | `xmp_metadata` | page | - | the page's own XMP, or `null` |
//! | `thumbnail` | page | - | `{width, height, png}`, or `null` |
//! | `transition` | page | - | `/Trans`, or `null` |
//! | `user_unit` | page | - | `/UserUnit` (1 when absent) |
//! | `tab_order` | page | - | `/Tabs`, or `null` |
//! | `display_duration` | page | - | `/Dur`, or `null` |
//! | `last_modified` | page | - | `/LastModified`, or `null` |
//! | `font_descriptors` | page | - | the descriptors of the page's fonts |
//! | `viewports` | page | - | `/VP` |
//! | `separation_info` | page | - | `/SeparationInfo`, or `null` |
//! | `box_color_info` | page | - | `/BoxColorInfo`, or `null` |
//! | `page_actions` | page | - | the page's `/AA`: `[{event, action}]` |
//! | `three_d` | page | - | the page's 3D annotations |
//! | `rich_media` | page | - | the page's rich media annotations |

use crate::document::PdfDocument;
use crate::error::{Error, Result};
use crate::object::Object;
use base64::Engine as _;
use serde::Serializer;
use serde_json::{json, Map, Value};

/// Every name [`read_json`] answers.
pub const READ_NAMES: [&str; 29] = [
    "effective_metadata",
    "file_identifier",
    "optional_content",
    "document_actions",
    "signature_field_constraints",
    "extensions",
    "collection_items",
    "alternate_presentations",
    "related_files",
    "document_javascript",
    "web_capture",
    "name_tree",
    "structure_element",
    "associated_files",
    "piece_info",
    "xmp_metadata",
    "thumbnail",
    "transition",
    "user_unit",
    "tab_order",
    "display_duration",
    "last_modified",
    "font_descriptors",
    "viewports",
    "separation_info",
    "box_color_info",
    "page_actions",
    "three_d",
    "rich_media",
];

fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// Serialise a byte string as base64.
pub(crate) fn base64_bytes<S: Serializer>(
    bytes: &[u8],
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    s.serialize_str(&b64(bytes))
}

/// Serialise an optional byte string as base64 or `null`.
pub(crate) fn base64_opt<S: Serializer>(
    bytes: &Option<Vec<u8>>,
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    match bytes {
        Some(b) => s.serialize_str(&b64(b)),
        None => s.serialize_none(),
    }
}

/// Serialise a list of byte strings as base64 strings.
pub(crate) fn base64_list<S: Serializer>(
    list: &[Vec<u8>],
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    s.collect_seq(list.iter().map(|b| b64(b)))
}

/// The JSON form of a PDF object (see the module documentation).
pub fn object_value(o: &Object) -> Value {
    match o {
        Object::Null => Value::Null,
        Object::Boolean(b) => Value::Bool(*b),
        Object::Integer(i) => json!(i),
        Object::Real(r) => json!(r),
        Object::String(bytes) => json!({ "string": crate::text_string::decode_text_string(bytes) }),
        Object::Name(n) => json!({ "name": n }),
        Object::Array(items) => Value::Array(items.iter().map(object_value).collect()),
        Object::Dictionary(d) => json!({ "dict": dict_value(d.iter()) }),
        Object::Stream { dict, data } => {
            json!({ "stream": { "dict": dict_value(dict.iter()), "length": data.len() } })
        },
        Object::Reference(r) => json!({ "ref": { "id": r.id, "gen": r.gen } }),
    }
}

fn dict_value<'a>(entries: impl Iterator<Item = (&'a String, &'a Object)>) -> Value {
    let mut sorted: Vec<_> = entries.collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    Value::Object(
        sorted
            .into_iter()
            .map(|(k, v)| (k.clone(), object_value(v)))
            .collect::<Map<String, Value>>(),
    )
}

/// Serialise an optional PDF object in its JSON form, or `null`.
pub(crate) fn object_opt<S: Serializer>(
    o: &Option<Object>,
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    match o {
        Some(o) => serde::Serialize::serialize(&object_value(o), s),
        None => s.serialize_none(),
    }
}

/// Serialise an optional action in the shape of [`crate::action_json`], or
/// `null`.
pub(crate) fn link_action_opt<S: Serializer>(
    a: &Option<crate::annotations::LinkAction>,
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    match a {
        Some(a) => serde::Serialize::serialize(&crate::action_json::action_value(a), s),
        None => s.serialize_none(),
    }
}

fn to_value<T: serde::Serialize>(value: &T) -> Result<Value> {
    serde_json::to_value(value)
        .map_err(|e| Error::InvalidOperation(format!("the read could not be serialised: {e}")))
}

fn actions(list: &[(String, crate::annotations::LinkAction)]) -> Value {
    Value::Array(
        list.iter()
            .map(|(event, action)| {
                json!({ "event": event, "action": crate::action_json::action_value(action) })
            })
            .collect(),
    )
}

fn name_tree_named(key: &str) -> Option<crate::names::NameTree> {
    use crate::names::NameTree;
    [
        NameTree::Dests,
        NameTree::AP,
        NameTree::JavaScript,
        NameTree::Pages,
        NameTree::Templates,
        NameTree::Ids,
        NameTree::Urls,
        NameTree::EmbeddedFiles,
        NameTree::AlternatePresentations,
        NameTree::Renditions,
    ]
    .into_iter()
    .find(|t| t.key() == key)
}

fn structure_element_value(e: &crate::structure::StructElem) -> Value {
    let kind = match &e.struct_type {
        crate::structure::StructType::Custom(name) => name.clone(),
        other => format!("{other:?}"),
    };
    json!({
        "type": kind,
        "source_role": e.source_role,
        "page": e.page,
        "lang": e.lang.as_deref(),
        "alt_text": e.alt_text,
        "expansion": e.expansion,
        "actual_text": e.actual_text,
        "id": e.id.as_deref().map(b64),
        "children": e.children.len(),
    })
}

fn invalid(msg: String) -> Error {
    Error::InvalidOperation(msg)
}

/// Answer the read `name` (see the module documentation) as JSON.
///
/// `page` is the page index of a page read, `None` for a document read, and
/// either for `associated_files` and `piece_info`; `arg` is the tree key of
/// `name_tree` and the `/ID` of `structure_element`, and `None` otherwise.
///
/// # Errors
///
/// [`Error::InvalidOperation`] for a name outside [`READ_NAMES`], a page
/// index given to a document read or missing from a page read, or an `arg`
/// missing, unknown or given where none is taken; otherwise the error of
/// the read itself (a page out of range among them).
pub fn read_json(
    doc: &PdfDocument,
    name: &str,
    page: Option<usize>,
    arg: Option<&str>,
) -> Result<Value> {
    if !READ_NAMES.contains(&name) {
        return Err(invalid(format!(
            "unknown read `{name}`; the reads are {}",
            READ_NAMES.join(", ")
        )));
    }
    let takes_arg = matches!(name, "name_tree" | "structure_element");
    let arg = match (takes_arg, arg) {
        (true, Some(a)) => a,
        (true, None) => return Err(invalid(format!("the read `{name}` needs an argument"))),
        (false, Some(_)) => return Err(invalid(format!("the read `{name}` takes no argument"))),
        (false, None) => "",
    };
    let owner_read = matches!(name, "associated_files" | "piece_info");
    let page_read = matches!(
        name,
        "xmp_metadata"
            | "thumbnail"
            | "transition"
            | "user_unit"
            | "tab_order"
            | "display_duration"
            | "last_modified"
            | "font_descriptors"
            | "viewports"
            | "separation_info"
            | "box_color_info"
            | "page_actions"
            | "three_d"
            | "rich_media"
    );
    match (page_read, owner_read, page) {
        (true, _, None) => return Err(invalid(format!("the read `{name}` needs a page index"))),
        (false, false, Some(_)) => {
            return Err(invalid(format!("the read `{name}` is of the document and takes no page")))
        },
        _ => {},
    }
    // A page read always has a page (checked above); 0 is never read for
    // the others.
    let doc_owner = page.is_none();
    let page = page.unwrap_or(0);
    Ok(match name {
        "effective_metadata" => to_value(&doc.effective_metadata()?)?,
        "file_identifier" => match doc.file_identifier() {
            Some((a, b)) => json!([b64(&a), b64(&b)]),
            None => Value::Null,
        },
        "optional_content" => to_value(&doc.optional_content()?)?,
        "document_actions" => actions(&doc.document_additional_actions()?),
        "signature_field_constraints" => to_value(&doc.signature_field_constraints()?)?,
        "extensions" => to_value(&doc.pdf_extensions()?)?,
        "collection_items" => to_value(&doc.collection_items()?)?,
        "alternate_presentations" => to_value(&doc.alternate_presentations()?)?,
        "related_files" => Value::Array(
            doc.related_files()?
                .iter()
                .map(|(name, files)| {
                    let files: Vec<Value> = files
                        .iter()
                        .map(|(f, data)| json!({ "name": f, "data": b64(data) }))
                        .collect();
                    json!({ "name": name, "files": files })
                })
                .collect(),
        ),
        "document_javascript" => Value::Array(
            doc.document_javascript()?
                .iter()
                .map(|(name, script)| json!({ "name": name, "script": script }))
                .collect(),
        ),
        "web_capture" => to_value(&doc.web_capture()?)?,
        "name_tree" => {
            let tree = name_tree_named(arg)
                .ok_or_else(|| invalid(format!("unknown name tree `{arg}`")))?;
            Value::Array(
                doc.name_tree(tree)?
                    .iter()
                    .map(|(n, v)| json!({ "name": n, "value": object_value(v) }))
                    .collect(),
            )
        },
        "structure_element" => doc
            .structure_element_by_id(arg.as_bytes())?
            .as_ref()
            .map_or(Value::Null, structure_element_value),
        "associated_files" => {
            use crate::associated_files::AfOwner;
            let owner = if doc_owner {
                AfOwner::Document
            } else {
                AfOwner::Page(page)
            };
            to_value(&doc.associated_files(owner)?)?
        },
        "piece_info" => {
            use crate::piece_info::PieceOwner;
            let owner = if doc_owner {
                PieceOwner::Document
            } else {
                PieceOwner::Page(page)
            };
            to_value(&doc.piece_info(owner)?)?
        },
        "xmp_metadata" => to_value(&doc.page_xmp_metadata(page)?)?,
        "thumbnail" => match doc.page_thumbnail(page)? {
            Some(image) => json!({
                "width": image.width(),
                "height": image.height(),
                "png": b64(&image.to_png_bytes()?),
            }),
            None => Value::Null,
        },
        "transition" => to_value(&doc.page_transition(page)?)?,
        "user_unit" => json!(doc.page_user_unit(page)?),
        "tab_order" => to_value(&doc.page_tab_order(page)?)?,
        "display_duration" => json!(doc.page_display_duration(page)?),
        "last_modified" => to_value(&doc.page_last_modified(page)?)?,
        "font_descriptors" => to_value(&doc.page_font_descriptors(page)?)?,
        "viewports" => to_value(&doc.page_viewports(page)?)?,
        "separation_info" => to_value(&doc.separation_info(page)?)?,
        "box_color_info" => to_value(&doc.page_box_color_info(page)?)?,
        "page_actions" => actions(&doc.page_additional_actions(page)?),
        "three_d" => to_value(&doc.three_d(page)?)?,
        "rich_media" => to_value(&doc.rich_media(page)?)?,
        other => return Err(invalid(format!("the read `{other}` has no answer"))),
    })
}
