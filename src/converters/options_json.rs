//! The JSON form of [`ConversionOptions`] that the C ABI and the language
//! bindings pass to the Markdown, HTML and plain-text conversions.
//!
//! An object whose keys are option names; a key left out keeps its
//! [`ConversionOptions::default`] value. A key the library does not know, or
//! a value of the wrong type, is an error rather than ignored, so a misspelt
//! option cannot pass for one that took effect.
//!
//! | key | value |
//! |---|---|
//! | `preserve_layout` | bool |
//! | `detect_headings` | bool |
//! | `extract_tables` | bool |
//! | `table_mode` | `"full"`, `"ruled-only"` or `"off"` |
//! | `include_images` | bool |
//! | `image_output_dir` | string or `null` |
//! | `embed_images` | bool |
//! | `include_form_fields` | bool |
//! | `include_artifacts` | bool |
//! | `strip_running_headers_footers` | bool |
//! | `expand_ligatures` | bool |
//! | `max_image_pixels` | non-negative integer or `null` |
//! | `reading_order` | `"top_to_bottom"`, `"column_aware"` or `"structure"` |

use super::{ConversionOptions, ReadingOrderMode, TableMode};
use crate::error::{Error, Result};
use serde_json::Value;

/// Every key [`ConversionOptions::from_json`] reads.
pub const CONVERSION_OPTION_KEYS: [&str; 13] = [
    "preserve_layout",
    "detect_headings",
    "extract_tables",
    "table_mode",
    "include_images",
    "image_output_dir",
    "embed_images",
    "include_form_fields",
    "include_artifacts",
    "strip_running_headers_footers",
    "expand_ligatures",
    "max_image_pixels",
    "reading_order",
];

fn invalid(key: &str, expected: &str, value: &Value) -> Error {
    Error::InvalidOperation(format!("conversion option `{key}` must be {expected}, not {value}"))
}

fn boolean(key: &str, value: &Value) -> Result<bool> {
    value
        .as_bool()
        .ok_or_else(|| invalid(key, "a boolean", value))
}

impl ConversionOptions {
    /// The options a JSON object names, on top of the defaults (see
    /// [`crate::converters::options_json`] for the keys). An empty string
    /// is the defaults.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] when the text is not a JSON object, names
    /// a key outside [`CONVERSION_OPTION_KEYS`], or gives a value of the
    /// wrong type or outside the values the key takes.
    pub fn from_json(json: &str) -> Result<Self> {
        if json.trim().is_empty() {
            return Ok(Self::default());
        }
        let value: Value = serde_json::from_str(json).map_err(|e| {
            Error::InvalidOperation(format!("conversion options are not JSON: {e}"))
        })?;
        Self::from_json_value(&value)
    }

    /// [`Self::from_json`] on a parsed value; `null` is the defaults.
    ///
    /// # Errors
    ///
    /// As [`Self::from_json`].
    pub fn from_json_value(value: &Value) -> Result<Self> {
        let mut options = Self::default();
        let map = match value {
            Value::Null => return Ok(options),
            Value::Object(map) => map,
            other => {
                return Err(Error::InvalidOperation(format!(
                    "conversion options must be a JSON object, not {other}"
                )))
            },
        };
        for (key, v) in map {
            let key = key.as_str();
            match key {
                "preserve_layout" => options.preserve_layout = boolean(key, v)?,
                "detect_headings" => options.detect_headings = boolean(key, v)?,
                "extract_tables" => options.extract_tables = boolean(key, v)?,
                "include_images" => options.include_images = boolean(key, v)?,
                "embed_images" => options.embed_images = boolean(key, v)?,
                "include_form_fields" => options.include_form_fields = boolean(key, v)?,
                "include_artifacts" => options.include_artifacts = boolean(key, v)?,
                "strip_running_headers_footers" => {
                    options.strip_running_headers_footers = boolean(key, v)?
                },
                "expand_ligatures" => options.expand_ligatures = boolean(key, v)?,
                "table_mode" => {
                    options.table_mode = match v.as_str() {
                        Some(mode) => mode.parse::<TableMode>()?,
                        None => return Err(invalid(key, "a string", v)),
                    }
                },
                "image_output_dir" => {
                    options.image_output_dir = match v {
                        Value::Null => None,
                        Value::String(s) => Some(s.clone()),
                        _ => return Err(invalid(key, "a string or null", v)),
                    }
                },
                "max_image_pixels" => {
                    options.max_image_pixels = match v {
                        Value::Null => None,
                        _ => Some(
                            v.as_u64()
                                .ok_or_else(|| invalid(key, "a non-negative integer", v))?,
                        ),
                    }
                },
                "reading_order" => {
                    options.reading_order_mode = match v.as_str() {
                        Some("top_to_bottom") => ReadingOrderMode::TopToBottomLeftToRight,
                        Some("column_aware") => ReadingOrderMode::ColumnAware,
                        Some("structure") => {
                            ReadingOrderMode::StructureTreeFirst { mcid_order: vec![] }
                        },
                        _ => {
                            return Err(invalid(
                                key,
                                "\"top_to_bottom\", \"column_aware\" or \"structure\"",
                                v,
                            ))
                        },
                    }
                },
                other => {
                    return Err(Error::InvalidOperation(format!(
                        "unknown conversion option `{other}`; the options are {}",
                        CONVERSION_OPTION_KEYS.join(", ")
                    )))
                },
            }
        }
        Ok(options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_and_null_options_are_the_defaults() {
        assert_eq!(ConversionOptions::from_json("").unwrap(), ConversionOptions::default());
        assert_eq!(ConversionOptions::from_json("null").unwrap(), ConversionOptions::default());
        assert_eq!(ConversionOptions::from_json("{}").unwrap(), ConversionOptions::default());
    }

    #[test]
    fn test_every_key_sets_its_option() {
        let o = ConversionOptions::from_json(
            r#"{"preserve_layout": true, "detect_headings": false, "extract_tables": false,
                "table_mode": "ruled-only", "include_images": true,
                "image_output_dir": "out", "embed_images": false,
                "include_form_fields": false, "include_artifacts": false,
                "strip_running_headers_footers": true, "expand_ligatures": true,
                "max_image_pixels": 10, "reading_order": "column_aware"}"#,
        )
        .unwrap();
        assert!(o.preserve_layout && !o.detect_headings && !o.extract_tables);
        assert_eq!(o.table_mode, TableMode::RuledOnly);
        assert!(o.include_images && !o.embed_images);
        assert_eq!(o.image_output_dir.as_deref(), Some("out"));
        assert!(!o.include_form_fields && !o.include_artifacts);
        assert!(o.strip_running_headers_footers && o.expand_ligatures);
        assert_eq!(o.max_image_pixels, Some(10));
        assert_eq!(o.reading_order_mode, ReadingOrderMode::ColumnAware);
    }

    #[test]
    fn test_an_unknown_key_or_a_wrong_type_is_refused() {
        for bad in [
            r#"{"include_artefacts": false}"#,
            r#"{"preserve_layout": "yes"}"#,
            r#"{"table_mode": "some"}"#,
            r#"{"max_image_pixels": -1}"#,
            r#"{"reading_order": "content_stream"}"#,
            r#"[true]"#,
            "{not json",
        ] {
            assert!(
                matches!(ConversionOptions::from_json(bad), Err(Error::InvalidOperation(_))),
                "{bad} was accepted"
            );
        }
    }
}
