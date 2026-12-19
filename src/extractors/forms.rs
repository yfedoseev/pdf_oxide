//! AcroForm field extraction.
//!
//! Extracts form fields from PDF documents that use AcroForms (Interactive Forms).
//! See ISO 32000-1:2008, Section 12.7 - Interactive Forms.

use crate::document::PdfDocument;
use crate::error::{Error, Result};
use crate::object::{Object, ObjectRef};

/// A form field extracted from a PDF AcroForm.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FormField {
    /// Field name from /T key
    pub name: String,
    /// Field type from /FT key
    pub field_type: FieldType,
    /// Field value from /V key
    pub value: FieldValue,
    /// Tooltip/description from /TU key
    pub tooltip: Option<String>,
    /// Full qualified name (for hierarchical fields)
    pub full_name: String,
    /// Field bounding box from /Rect key [x1, y1, x2, y2]
    pub bounds: Option<[f64; 4]>,

    // === Additional properties for modification support ===
    /// Object reference for updating existing fields
    pub object_ref: Option<ObjectRef>,
    /// Field flags from /Ff key (ReadOnly, Required, NoExport, etc.)
    pub flags: Option<u32>,
    /// Default value from /DV key
    pub default_value: Option<FieldValue>,
    /// Maximum length for text fields from /MaxLen key
    pub max_length: Option<u32>,
    /// Text alignment from /Q key (0=left, 1=center, 2=right)
    pub alignment: Option<u32>,
    /// Default appearance string from /DA key
    pub default_appearance: Option<String>,
    /// Border style from /BS key
    pub border_style: Option<BorderStyle>,
    /// Appearance characteristics from /MK key
    pub appearance_chars: Option<AppearanceCharacteristics>,
    /// A choice field's options from /Opt (Table 231), in order.
    pub options: Vec<ChoiceOption>,
    /// A list box's first visible option, from /TI (Table 231).
    pub top_index: Option<u32>,
    /// The selected options' indices into `options`, from /I (Table 231).
    pub selected_indices: Vec<u32>,
    /// The field's mapping name for data export, from /TM (Table 220).
    pub mapping_name: Option<String>,
    /// The rich-text (XHTML) value, from /RV (§12.7.3.4, Table 222), as
    /// written: a text string, or a stream's text.
    pub rich_value: Option<String>,
    /// The default style string for rich text, from /DS (Table 222).
    pub default_style: Option<String>,
}

impl FormField {
    /// The number of cells of a comb field (Table 228: the Comb flag, bit 25
    /// of `/Ff`, with a `/MaxLen`): the field is that many equally spaced
    /// positions, one character in each. `None` for any other field, and for a
    /// field that also sets Multiline, Password or FileSelect, which the Comb
    /// flag is meaningful only without.
    pub fn comb_cells(&self) -> Option<u32> {
        if self.field_type != FieldType::Text {
            return None;
        }
        comb_cells(self.flags.unwrap_or(0), self.max_length)
    }
}

/// The cells of a text field with flags `flags` and `/MaxLen` `max_len`
/// (Table 228), see [`FormField::comb_cells`].
pub(crate) fn comb_cells(flags: u32, max_len: Option<u32>) -> Option<u32> {
    use field_flags::{COMB, MULTILINE, PASSWORD};
    const FILE_SELECT: u32 = 1 << 20;
    if flags & COMB == 0 || flags & (MULTILINE | PASSWORD | FILE_SELECT) != 0 {
        return None;
    }
    max_len.filter(|&n| n > 0)
}

/// One option of a choice field (Table 231 /Opt): the value exported when it
/// is chosen, and the text shown for it. An option given as a single string
/// is both.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChoiceOption {
    /// The export value.
    pub export: String,
    /// The text shown.
    pub display: String,
}

/// Field type from /FT key in field dictionary.
#[derive(Debug, Clone, PartialEq)]
pub enum FieldType {
    /// Button field (/Btn) - checkbox, radio button, push button
    Button,
    /// Text field (/Tx) - single or multi-line text
    Text,
    /// Choice field (/Ch) - list box or combo box
    Choice,
    /// Signature field (/Sig)
    Signature,
    /// Unknown/unrecognized field type
    Unknown(String),
}

/// Field value from /V key in field dictionary.
#[derive(Debug, Clone, PartialEq)]
pub enum FieldValue {
    /// Text string value
    Text(String),
    /// Boolean value (for checkboxes)
    Boolean(bool),
    /// Name value (for radio buttons, choice fields)
    Name(String),
    /// Array of values (for multi-select list boxes)
    Array(Vec<String>),
    /// No value present
    None,
}

/// Border style from /BS dictionary (PDF Table 166).
#[derive(Debug, Clone, PartialEq)]
pub struct BorderStyle {
    /// Border width in points
    pub width: f32,
    /// Border style type
    pub style: BorderStyleType,
    /// Dash pattern for dashed borders, in points (Table 166 `/D`, default
    /// `[3]` for a dashed style)
    pub dash_array: Option<Vec<f32>>,
}

impl Default for BorderStyle {
    fn default() -> Self {
        Self {
            width: 1.0,
            style: BorderStyleType::Solid,
            dash_array: None,
        }
    }
}

/// Border style type from /S key in /BS dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum BorderStyleType {
    /// Solid border
    #[default]
    Solid,
    /// Dashed border
    Dashed,
    /// Beveled border (3D effect, raised)
    Beveled,
    /// Inset border (3D effect, recessed)
    Inset,
    /// Underline only
    Underline,
}

impl BorderStyleType {
    /// Parse from PDF name.
    pub fn from_pdf_name(name: &str) -> Self {
        match name {
            "S" => BorderStyleType::Solid,
            "D" => BorderStyleType::Dashed,
            "B" => BorderStyleType::Beveled,
            "I" => BorderStyleType::Inset,
            "U" => BorderStyleType::Underline,
            _ => BorderStyleType::Solid,
        }
    }

    /// Convert to PDF name.
    pub fn to_pdf_name(&self) -> &'static str {
        match self {
            BorderStyleType::Solid => "S",
            BorderStyleType::Dashed => "D",
            BorderStyleType::Beveled => "B",
            BorderStyleType::Inset => "I",
            BorderStyleType::Underline => "U",
        }
    }
}

/// Appearance characteristics from /MK dictionary (PDF Table 189).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AppearanceCharacteristics {
    /// Background color (BG) - RGB values 0.0-1.0
    pub background_color: Option<[f32; 3]>,
    /// Border color (BC) - RGB values 0.0-1.0
    pub border_color: Option<[f32; 3]>,
    /// Normal caption (CA) - text shown on button
    pub caption: Option<String>,
    /// Rollover caption (RC) - text shown when hovering
    pub rollover_caption: Option<String>,
    /// Alternate caption (AC) - text shown when pressed
    pub alternate_caption: Option<String>,
    /// Rotation angle in degrees (R)
    pub rotation: Option<u32>,
}

/// Field flag constants from PDF Table 221.
pub mod field_flags {
    /// Field is read-only (bit 1)
    pub const READ_ONLY: u32 = 1;
    /// Field is required (bit 2)
    pub const REQUIRED: u32 = 1 << 1;
    /// Field should not be exported (bit 3)
    pub const NO_EXPORT: u32 = 1 << 2;

    // Text field flags (PDF Table 228)
    /// Text field allows multiple lines (bit 13)
    pub const MULTILINE: u32 = 1 << 12;
    /// Text field is a password field (bit 14)
    pub const PASSWORD: u32 = 1 << 13;
    /// Text field does not scroll (bit 24)
    pub const DO_NOT_SCROLL: u32 = 1 << 23;
    /// Text field allows comb formatting (bit 25)
    pub const COMB: u32 = 1 << 24;
    /// Text field is a rich text field (bit 26)
    pub const RICH_TEXT: u32 = 1 << 25;

    // Button field flags (PDF Table 226)
    /// Button is a push button (bit 17)
    pub const PUSH_BUTTON: u32 = 1 << 16;
    /// Radio button (bit 16)
    pub const RADIO: u32 = 1 << 15;
    /// Radio buttons in group are exclusive (bit 26)
    pub const RADIOS_IN_UNISON: u32 = 1 << 25;

    // Choice field flags (PDF Table 230)
    /// Choice is a combo box (bit 18)
    pub const COMBO: u32 = 1 << 17;
    /// Choice field is editable (bit 19)
    pub const EDIT: u32 = 1 << 18;
    /// Choice field is sorted (bit 20)
    pub const SORT: u32 = 1 << 19;
    /// Choice field allows multiple selection (bit 22)
    pub const MULTI_SELECT: u32 = 1 << 21;
    /// Do not spell check (bit 23)
    pub const DO_NOT_SPELL_CHECK: u32 = 1 << 22;
    /// Commit on change (bit 27)
    pub const COMMIT_ON_SEL_CHANGE: u32 = 1 << 26;
}

/// AcroForm extractor.
pub struct FormExtractor;

/// How deep a form field tree may nest before the walk stops.
///
/// **This limit is ours, not the specification's**: §12.7.3.1 does not bound
/// the depth of `/Kids`. It exists so a tree that reaches itself ends.
const MAX_FIELD_DEPTH: usize = 64;
/// The most field-tree nodes one read of a document's fields visits.
const MAX_FIELD_NODES: usize = 1 << 20;

/// The inheritable entries in force at a field (ISO 32000-1:2008 Table 220,
/// §12.7.3.3, Table 229): the nearest ancestor's, unless the field sets its
/// own.
#[derive(Clone, Default)]
struct Inherited {
    values: Vec<(&'static str, Object)>,
}

impl Inherited {
    const KEYS: [&'static str; 7] = ["FT", "Ff", "V", "DV", "DA", "Q", "MaxLen"];

    fn get(&self, key: &str) -> Option<&Object> {
        self.values.iter().find(|(k, _)| *k == key).map(|(_, v)| v)
    }

    fn set(&mut self, key: &str, value: Object) {
        let Some(&key) = Self::KEYS.iter().find(|k| **k == key) else {
            return;
        };
        match self.values.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = value,
            None => self.values.push((key, value)),
        }
    }
}

impl FormExtractor {
    /// Helper function to resolve an Object (handles indirect references).
    ///
    /// If the object is an indirect reference, loads it. Otherwise returns clone.
    fn resolve_object(doc: &PdfDocument, obj: &Object) -> Result<Object> {
        if let Some(ref_val) = obj.as_reference() {
            doc.load_object(ref_val)
        } else {
            Ok(obj.clone())
        }
    }

    /// Decode a text string (§7.9.2.2) with the crate's one decoder.
    fn decode_text_string(bytes: &[u8]) -> Option<String> {
        Some(crate::text_string::decode_text_string(bytes))
    }

    /// Extract all form fields from a PDF document.
    ///
    /// This function:
    /// 1. Gets the document catalog
    /// 2. Looks for /AcroForm dictionary
    /// 3. Extracts /Fields array
    /// 4. Recursively processes field hierarchy
    ///
    /// # Arguments
    ///
    /// * `doc` - The PDF document to extract fields from
    ///
    /// # Returns
    ///
    /// A vector of form fields, or an error if extraction fails.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use pdf_oxide::document::PdfDocument;
    /// use pdf_oxide::extractors::forms::FormExtractor;
    ///
    /// let mut doc = PdfDocument::open("form.pdf")?;
    /// let fields = FormExtractor::extract_fields(&mut doc)?;
    ///
    /// for field in &fields {
    ///     println!("Field: {} = {:?}", field.name, field.value);
    /// }
    /// # Ok::<(), pdf_oxide::error::Error>(())
    /// ```
    pub fn extract_fields(doc: &PdfDocument) -> Result<Vec<FormField>> {
        // Field names and values are encrypted strings: a locked document
        // refuses.
        doc.require_strings_readable()?;
        // Get document catalog
        let catalog = doc.catalog()?;
        let catalog_dict = catalog
            .as_dict()
            .ok_or_else(|| Error::InvalidPdf("Catalog is not a dictionary".to_string()))?;

        // Check if AcroForm exists
        let acroform_ref = match catalog_dict.get("AcroForm") {
            Some(obj) => obj,
            None => {
                // No AcroForm in this document
                return Ok(Vec::new());
            },
        };

        // Resolve AcroForm dictionary
        let acroform = Self::resolve_object(doc, acroform_ref)?;
        let acroform_dict = acroform
            .as_dict()
            .ok_or_else(|| Error::InvalidPdf("AcroForm is not a dictionary".to_string()))?;

        // Get Fields array
        let fields_ref = match acroform_dict.get("Fields") {
            Some(obj) => obj,
            None => {
                // AcroForm exists but has no fields
                return Ok(Vec::new());
            },
        };

        // Resolve fields array
        let fields_obj = Self::resolve_object(doc, fields_ref)?;
        let fields_array = fields_obj
            .as_array()
            .ok_or_else(|| Error::InvalidPdf("AcroForm /Fields is not an array".to_string()))?;

        // §12.7.3.3: the interactive form dictionary's /DA and /Q are the
        // document-wide defaults for variable text.
        let mut defaults = Inherited::default();
        for key in ["DA", "Q"] {
            if let Some(value) = acroform_dict.get(key) {
                defaults.set(key, Self::resolve_object(doc, value)?);
            }
        }

        // Extract fields recursively, each field once. The fields without a
        // /Parent are walked first: a field the array also lists beside its
        // parent is then reached through the parent, which gives its full
        // name and the values it inherits (§12.7.3.2).
        let mut result = Vec::new();
        let mut visited = std::collections::HashSet::new();
        let has_parent = |f: &Object| {
            Self::resolve_object(doc, f)
                .ok()
                .and_then(|o| o.as_dict().map(|d| d.contains_key("Parent")))
                .unwrap_or(false)
        };
        let mut ordered: Vec<&Object> = fields_array.iter().filter(|f| !has_parent(f)).collect();
        ordered.extend(fields_array.iter().filter(|f| has_parent(f)));
        for field_ref in ordered {
            Self::extract_field_recursive(
                doc,
                field_ref,
                "",
                &defaults,
                0,
                &mut visited,
                &mut result,
            )?;
        }

        Ok(result)
    }

    /// Recursively extract a field and its children.
    ///
    /// PDF forms can have hierarchical field structure using /Kids arrays.
    /// This function handles:
    /// - Terminal fields (with /FT and /V)
    /// - Non-terminal fields (with /Kids but no /FT)
    /// - Inherited properties from parent fields
    ///
    /// # Arguments
    ///
    /// * `doc` - The PDF document
    /// * `field_ref` - Reference to the field object
    /// * `parent_name` - Full qualified name of parent field (for hierarchy)
    /// * `result` - Vector to accumulate extracted fields
    fn extract_field_recursive(
        doc: &PdfDocument,
        field_ref: &Object,
        parent_name: &str,
        parent: &Inherited,
        depth: usize,
        visited: &mut std::collections::HashSet<crate::object::ObjectRef>,
        result: &mut Vec<FormField>,
    ) -> Result<()> {
        // A /Kids chain that leads back to itself would recurse until the
        // stack ran out.
        if depth > MAX_FIELD_DEPTH {
            log::warn!("form field tree is nested deeper than {MAX_FIELD_DEPTH} levels; skipped");
            return Ok(());
        }
        // Capture object reference for later modification support
        let object_ref = field_ref.as_reference();
        // The field tree is a tree (§12.7.3.1): a field named twice — twice in
        // one /Kids array, as its own kid, or in /Fields and under a parent —
        // is read once, where it is first reached. Followed every time, a
        // field listing itself twice made calls doubling at every level of
        // the depth cap.
        if let Some(r) = object_ref {
            if !visited.insert(r) {
                return Ok(());
            }
        }
        // A field written inline has no object number to remember; the walk
        // as a whole is bounded instead, so nesting cannot multiply it.
        if visited.len() + result.len() > MAX_FIELD_NODES {
            log::warn!(
                "form field tree has more than {MAX_FIELD_NODES} nodes; the rest is skipped"
            );
            return Ok(());
        }

        // Resolve field dictionary
        let field = Self::resolve_object(doc, field_ref)?;
        let field_dict = match field.as_dict() {
            Some(d) => d,
            None => return Ok(()), // Skip if not a dictionary
        };

        // §12.7.3.1, Table 220, and §12.7.3.3: FT, Ff, V, DV, DA, Q and
        // MaxLen a field leaves out are its nearest ancestor's (DA and Q
        // falling back to the AcroForm's).
        let mut inherited = parent.clone();
        for key in Inherited::KEYS {
            if let Some(value) = field_dict.get(key) {
                inherited.set(key, Self::resolve_object(doc, value)?);
            }
        }

        // Get field name from /T (partial name)
        let partial_name = field_dict
            .get("T")
            .and_then(|obj| Self::resolve_object(doc, obj).ok())
            .and_then(|obj| obj.as_string().map(|s| s.to_vec()))
            .and_then(|bytes| Self::decode_text_string(&bytes))
            .unwrap_or_default();

        // Build full qualified name
        let full_name = if parent_name.is_empty() {
            partial_name.clone()
        } else if partial_name.is_empty() {
            parent_name.to_string()
        } else {
            format!("{}.{}", parent_name, partial_name)
        };

        // Recurse into Kids and also emit a row for parent fields
        // that carry a /T name, matching pypdf's traversal. The
        // previous behaviour recursed into Kids and dropped any
        // parent without an explicit /FT, which under-counted IRS
        // AcroForms by 15–30% (parent dictionaries for grouped
        // fields like multi-digit SSN boxes have /T but no /FT —
        // pypdf surfaces them, we did not).
        if let Some(kids_ref) = field_dict.get("Kids") {
            // An indirect /Kids array reached again (an inline kid naming its
            // parent's array) is not walked twice; the field itself is still
            // read below.
            let walked_before = kids_ref.as_reference().is_some_and(|r| !visited.insert(r));
            let kids = if walked_before {
                Object::Null
            } else {
                Self::resolve_object(doc, kids_ref)?
            };
            if let Some(kids_array) = kids.as_array() {
                for kid_ref in kids_array {
                    Self::extract_field_recursive(
                        doc,
                        kid_ref,
                        &full_name,
                        &inherited,
                        depth + 1,
                        visited,
                        result,
                    )?;
                }
            }
        }

        // Extract field type. Whether the dictionary is a field of its own is
        // decided by its own /FT and /T (a kid with neither is a widget of its
        // parent); the type it reports is the inherited one.
        let field_type_of = |ft: Option<&Object>| {
            ft.and_then(|obj| obj.as_name().map(|s| s.to_string()))
                .map(|name| Self::parse_field_type(&name))
                .unwrap_or(FieldType::Unknown("".to_string()))
        };
        let own_field_type = field_type_of(
            field_dict
                .get("FT")
                .and_then(|obj| Self::resolve_object(doc, obj).ok())
                .as_ref(),
        );
        let field_type = field_type_of(inherited.get("FT"));

        // only skip the parent when it has NEITHER /FT
        // NOR /T. A parent with /T but no /FT (logical grouping like
        // `topmostSubform[0].Page1[0].FilingStatus[0]`) IS surfaced in
        // results, matching pypdf's behaviour. The terminal kids that
        // already got their own row carry the actual /V (checkbox
        // /Off/Yes state).
        // A dictionary with neither its own /FT nor a /T is not a field of
        // its own: an anonymous parent, or a widget of its parent field
        // (which inherits /FT from it but is not a second field).
        let own_ft = !matches!(own_field_type, FieldType::Unknown(ref s) if s.is_empty());
        if !own_ft && partial_name.is_empty() {
            return Ok(());
        }

        // Extract field value
        let value = inherited
            .get("V")
            .map(|obj| Self::parse_field_value(obj, &field_type))
            .unwrap_or(FieldValue::None);
        // A button with no /V may still show a state: its widget's /AS is
        // the appearance the page draws (§12.5.5), and a producer that sets
        // only that has checked the box all the same.
        let value = match value {
            FieldValue::None if field_type == FieldType::Button => {
                Self::widget_appearance_state(doc, field_dict)
                    .map(|state| Self::parse_field_value(&Object::Name(state), &field_type))
                    .unwrap_or(FieldValue::None)
            },
            v => v,
        };

        // Extract tooltip
        let tooltip = field_dict
            .get("TU")
            .and_then(|obj| Self::resolve_object(doc, obj).ok())
            .and_then(|obj| obj.as_string().map(|s| s.to_vec()))
            .and_then(|bytes| Self::decode_text_string(&bytes));

        // §12.7.3.1: /Rect, /BS and /MK are widget entries. A field that is
        // not its own widget takes them from its first widget kid.
        let kid_widget: Option<std::collections::HashMap<String, Object>> =
            if field_dict.contains_key("Rect") {
                None
            } else {
                field_dict
                    .get("Kids")
                    .and_then(|k| Self::resolve_object(doc, k).ok())
                    .and_then(|k| k.as_array().cloned())
                    .unwrap_or_default()
                    .iter()
                    .filter_map(|k| Self::resolve_object(doc, k).ok())
                    .filter_map(|k| k.as_dict().cloned())
                    .find(|k| k.get("Subtype").and_then(Object::as_name) == Some("Widget"))
            };
        let widget_dict = kid_widget.as_ref().unwrap_or(field_dict);

        // Extract field bounds from /Rect [x1, y1, x2, y2]
        let bounds = widget_dict
            .get("Rect")
            .and_then(|obj| Self::resolve_object(doc, obj).ok())
            .and_then(|obj| obj.as_array().cloned())
            .and_then(|arr| {
                if arr.len() == 4 {
                    let mut coords = Vec::with_capacity(4);
                    for item in &arr {
                        let val = match item {
                            Object::Integer(i) => Some(*i as f64),
                            Object::Real(f) => Some(*f),
                            _ => None,
                        }?;
                        coords.push(val);
                    }
                    // §7.9.5: a widget's /Rect may give either diagonal, and
                    // these bounds are public API.
                    Some(crate::geometry::normalized_corners(
                        coords[0], coords[1], coords[2], coords[3],
                    ))
                } else {
                    None
                }
            });

        // Extract field flags /Ff
        let flags = inherited.get("Ff").and_then(|obj| match obj {
            Object::Integer(i) => u32::try_from(*i).ok(),
            _ => None,
        });

        // Extract default value /DV
        let default_value = inherited
            .get("DV")
            .map(|obj| Self::parse_field_value(obj, &field_type));

        // Extract max length /MaxLen (text fields only)
        let max_length = inherited.get("MaxLen").and_then(|obj| match obj {
            Object::Integer(i) => u32::try_from(*i).ok(),
            _ => None,
        });

        // Extract text alignment /Q (0=left, 1=center, 2=right)
        let alignment = inherited.get("Q").and_then(|obj| match obj {
            Object::Integer(i) => u32::try_from(*i).ok(),
            _ => None,
        });

        // Extract default appearance /DA
        let default_appearance = inherited
            .get("DA")
            .and_then(|obj| obj.as_string().map(|s| s.to_vec()))
            .and_then(|bytes| Self::decode_text_string(&bytes));

        // Extract border style /BS
        let border_style = widget_dict
            .get("BS")
            .and_then(|obj| Self::resolve_object(doc, obj).ok())
            .and_then(|obj| Self::parse_border_style(&obj));

        // Extract appearance characteristics /MK
        let appearance_chars = widget_dict
            .get("MK")
            .and_then(|obj| Self::resolve_object(doc, obj).ok())
            .and_then(|obj| Self::parse_appearance_characteristics(doc, &obj));

        // Table 231: /Opt holds text strings or [export display] pairs.
        let text = |o: &Object| {
            Self::resolve_object(doc, o)
                .ok()
                .and_then(|o| o.as_string().map(|s| s.to_vec()))
                .and_then(|b| Self::decode_text_string(&b))
        };
        let options: Vec<ChoiceOption> = field_dict
            .get("Opt")
            .and_then(|obj| Self::resolve_object(doc, obj).ok())
            .and_then(|obj| obj.as_array().cloned())
            .map(|opts| {
                opts.iter()
                    .filter_map(|opt| match Self::resolve_object(doc, opt).ok()? {
                        Object::Array(pair) if pair.len() == 2 => Some(ChoiceOption {
                            export: text(&pair[0])?,
                            display: text(&pair[1])?,
                        }),
                        other => text(&other).map(|t| ChoiceOption {
                            export: t.clone(),
                            display: t,
                        }),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let index = |o: &Object| match o {
            Object::Integer(i) => u32::try_from(*i).ok(),
            _ => None,
        };
        let top_index = field_dict
            .get("TI")
            .and_then(|obj| Self::resolve_object(doc, obj).ok())
            .and_then(|obj| index(&obj));
        let selected_indices = field_dict
            .get("I")
            .and_then(|obj| Self::resolve_object(doc, obj).ok())
            .and_then(|obj| obj.as_array().cloned())
            .map(|a| a.iter().filter_map(index).collect())
            .unwrap_or_default();
        let mapping_name = field_dict.get("TM").and_then(text);
        // §12.7.3.4: /RV is a text string or a stream of text.
        let rich_value =
            field_dict
                .get("RV")
                .and_then(|obj| match Self::resolve_object(doc, obj).ok()? {
                    stream @ Object::Stream { .. } => {
                        let bytes = stream.decode_stream_data().ok()?;
                        Some(
                            Self::decode_text_string(&bytes)
                                .unwrap_or_else(|| String::from_utf8_lossy(&bytes).into_owned()),
                        )
                    },
                    other => text(&other),
                });
        let default_style = field_dict.get("DS").and_then(text);

        // Create form field
        let form_field = FormField {
            name: partial_name,
            field_type,
            value,
            tooltip,
            full_name,
            bounds,
            object_ref,
            flags,
            default_value,
            max_length,
            alignment,
            default_appearance,
            border_style,
            appearance_chars,
            options,
            top_index,
            selected_indices,
            mapping_name,
            rich_value,
            default_style,
        };

        result.push(form_field);
        Ok(())
    }

    /// Parse field type from /FT value.
    fn parse_field_type(ft: &str) -> FieldType {
        match ft {
            "Btn" => FieldType::Button,
            "Tx" => FieldType::Text,
            "Ch" => FieldType::Choice,
            "Sig" => FieldType::Signature,
            _ => FieldType::Unknown(ft.to_string()),
        }
    }

    /// Parse field value from /V object.
    fn parse_field_value(obj: &Object, field_type: &FieldType) -> FieldValue {
        match obj {
            Object::String(bytes) => {
                // Text string value - may be UTF-16BE or PDFDocEncoding
                if let Some(text) = Self::decode_text_string(bytes) {
                    FieldValue::Text(text)
                } else {
                    FieldValue::None
                }
            },
            Object::Name(name) => {
                // Name value (for radio buttons, choice fields)
                if *field_type == FieldType::Button {
                    // `/Off` is the only reserved off-state name.
                    //
                    // §12.7.4.2.3 (`pdf.md:29113`): "The appearance for the off
                    // state is optional but, if present, **shall** be stored in
                    // the appearance dictionary under the name **Off**. **Yes**
                    // **should** be used as the name for the on state." `Off` is
                    // a *shall*; `Yes` is only a *should*, so the on-state name
                    // is the producer's choice.
                    //
                    // And `pdf.md:29117`: "The **V** entry … holds a name object
                    // representing the check box's **appearance state**, which
                    // shall be used to select the appropriate appearance from
                    // the appearance dictionary." `/V` is an appearance-state
                    // selector, not a boolean — the value is meaningful *as a
                    // name*, which is what `FieldValue::Name` carries.
                    //
                    // `"No"` used to sit in the off arm beside `"Off"`, a guess
                    // at English semantics where the spec reserves exactly one
                    // name. A checkbox whose on-state export value is `/No` then
                    // read as `Boolean(false)` — indistinguishable from an
                    // unanswered field.
                    if name == "Yes" || name == "On" {
                        FieldValue::Boolean(true)
                    } else if name == "Off" {
                        FieldValue::Boolean(false)
                    } else {
                        FieldValue::Name(name.clone())
                    }
                } else {
                    FieldValue::Name(name.clone())
                }
            },
            Object::Array(array) => {
                // Array of values (for multi-select list boxes)
                let values: Vec<String> = array
                    .iter()
                    .filter_map(|item| match item {
                        Object::String(bytes) => Self::decode_text_string(bytes),
                        Object::Name(name) => Some(name.clone()),
                        _ => None,
                    })
                    .collect();
                FieldValue::Array(values)
            },
            Object::Boolean(b) => {
                // Boolean value
                FieldValue::Boolean(*b)
            },
            _ => FieldValue::None,
        }
    }

    /// The appearance state a button's widgets show: the first `/AS` that is
    /// not `Off`, else `Off` when a widget states one. The field may be its
    /// own widget, or its widgets may be its kids.
    fn widget_appearance_state(
        doc: &PdfDocument,
        field_dict: &std::collections::HashMap<String, Object>,
    ) -> Option<String> {
        let own = field_dict
            .get("AS")
            .and_then(|a| a.as_name())
            .map(str::to_string);
        let kids = field_dict
            .get("Kids")
            .and_then(|k| Self::resolve_object(doc, k).ok())
            .and_then(|k| k.as_array().cloned())
            .unwrap_or_default();
        let states = own.into_iter().chain(kids.iter().filter_map(|kid| {
            let kid = Self::resolve_object(doc, kid).ok()?;
            kid.as_dict()?.get("AS")?.as_name().map(str::to_string)
        }));
        let mut seen_off = false;
        for state in states {
            if state != "Off" {
                return Some(state);
            }
            seen_off = true;
        }
        seen_off.then(|| "Off".to_string())
    }

    /// Parse border style from /BS dictionary.
    pub(crate) fn parse_border_style(obj: &Object) -> Option<BorderStyle> {
        let dict = obj.as_dict()?;

        let width = dict
            .get("W")
            .and_then(|o| match o {
                Object::Integer(i) => Some(*i as f32),
                Object::Real(f) => Some(*f as f32),
                _ => None,
            })
            .unwrap_or(1.0);

        let style = dict
            .get("S")
            .and_then(|o| o.as_name())
            .map(BorderStyleType::from_pdf_name)
            .unwrap_or(BorderStyleType::Solid);

        // Table 166: dash lengths are numbers, and /D defaults to [3] for a
        // dashed border.
        let dash_array = dict
            .get("D")
            .and_then(|o| o.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| match item {
                        Object::Integer(i) => Some(*i as f32),
                        Object::Real(f) => Some(*f as f32),
                        _ => None,
                    })
                    .collect()
            })
            .or_else(|| (style == BorderStyleType::Dashed).then(|| vec![3.0]));

        Some(BorderStyle {
            width,
            style,
            dash_array,
        })
    }

    /// Parse appearance characteristics from /MK dictionary.
    fn parse_appearance_characteristics(
        doc: &PdfDocument,
        obj: &Object,
    ) -> Option<AppearanceCharacteristics> {
        let dict = obj.as_dict()?;

        let parse_color = |arr: &[Object]| -> Option<[f32; 3]> {
            if arr.len() == 3 {
                let r = match &arr[0] {
                    Object::Integer(i) => *i as f32,
                    Object::Real(f) => *f as f32,
                    _ => return None,
                };
                let g = match &arr[1] {
                    Object::Integer(i) => *i as f32,
                    Object::Real(f) => *f as f32,
                    _ => return None,
                };
                let b = match &arr[2] {
                    Object::Integer(i) => *i as f32,
                    Object::Real(f) => *f as f32,
                    _ => return None,
                };
                Some([r, g, b])
            } else {
                None
            }
        };

        let background_color = dict
            .get("BG")
            .and_then(|o| Self::resolve_object(doc, o).ok())
            .and_then(|o| o.as_array().cloned())
            .and_then(|arr| parse_color(&arr));

        let border_color = dict
            .get("BC")
            .and_then(|o| Self::resolve_object(doc, o).ok())
            .and_then(|o| o.as_array().cloned())
            .and_then(|arr| parse_color(&arr));

        let caption = dict
            .get("CA")
            .and_then(|o| Self::resolve_object(doc, o).ok())
            .and_then(|o| o.as_string().map(|s| s.to_vec()))
            .and_then(|bytes| Self::decode_text_string(&bytes));

        let rollover_caption = dict
            .get("RC")
            .and_then(|o| Self::resolve_object(doc, o).ok())
            .and_then(|o| o.as_string().map(|s| s.to_vec()))
            .and_then(|bytes| Self::decode_text_string(&bytes));

        let alternate_caption = dict
            .get("AC")
            .and_then(|o| Self::resolve_object(doc, o).ok())
            .and_then(|o| o.as_string().map(|s| s.to_vec()))
            .and_then(|bytes| Self::decode_text_string(&bytes));

        let rotation = dict.get("R").and_then(|o| match o {
            Object::Integer(i) => Some(*i as u32),
            _ => None,
        });

        Some(AppearanceCharacteristics {
            background_color,
            border_color,
            caption,
            rollover_caption,
            alternate_caption,
            rotation,
        })
    }

    /// Export form field data to FDF format.
    ///
    /// Extracts all form fields from the document and writes them to an FDF file.
    ///
    /// # Arguments
    ///
    /// * `doc` - The PDF document to extract fields from
    /// * `output_path` - Path to write the FDF file
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::document::PdfDocument;
    /// use pdf_oxide::extractors::forms::FormExtractor;
    ///
    /// let mut doc = PdfDocument::open("form.pdf")?;
    /// FormExtractor::export_fdf(&mut doc, "form_data.fdf")?;
    /// ```
    pub fn export_fdf(doc: &PdfDocument, output_path: impl AsRef<std::path::Path>) -> Result<()> {
        std::fs::write(output_path, Self::fdf_bytes(doc)?)?;
        Ok(())
    }

    /// The document's form field data as FDF bytes, built in memory.
    pub fn fdf_bytes(doc: &PdfDocument) -> Result<Vec<u8>> {
        crate::fdf::FdfWriter::from_fields(Self::extract_fields(doc)?).to_bytes()
    }

    /// The document's form field data as XFDF bytes, built in memory.
    pub fn xfdf_bytes(doc: &PdfDocument) -> Result<Vec<u8>> {
        Ok(crate::fdf::XfdfWriter::from_fields(Self::extract_fields(doc)?).to_bytes())
    }

    /// Export form field data to XFDF format.
    ///
    /// Extracts all form fields from the document and writes them to an XFDF file.
    ///
    /// # Arguments
    ///
    /// * `doc` - The PDF document to extract fields from
    /// * `output_path` - Path to write the XFDF file
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::document::PdfDocument;
    /// use pdf_oxide::extractors::forms::FormExtractor;
    ///
    /// let mut doc = PdfDocument::open("form.pdf")?;
    /// FormExtractor::export_xfdf(&mut doc, "form_data.xfdf")?;
    /// ```
    pub fn export_xfdf(doc: &PdfDocument, output_path: impl AsRef<std::path::Path>) -> Result<()> {
        std::fs::write(output_path, Self::xfdf_bytes(doc)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A field whose widget is a kid takes /Rect, /MK and /BS from it.
    #[test]
    fn test_widget_entries_from_a_kid_widget() {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 99 99] /Annots [5 0 R] >>",
            "<< /FT /Tx /T (f) /Kids [5 0 R] >>",
            "<< /Parent 4 0 R /Subtype /Widget /Rect [1 2 3 4] /BS << /W 3 >> >>",
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        let doc = crate::document::PdfDocument::from_bytes(pdf).unwrap();
        let fields = FormExtractor::extract_fields(&doc).unwrap();
        let f = fields.iter().find(|f| f.full_name == "f").unwrap();
        assert_eq!(f.bounds, Some([1.0, 2.0, 3.0, 4.0]));
        assert_eq!(f.border_style.as_ref().map(|b| b.width), Some(3.0));
    }

    /// A field's own entry overrides its ancestor's; the others are kept,
    /// and keys outside the inheritable set are not recorded.
    #[test]
    fn test_inherited_entries_overlay_by_key() {
        let mut parent = Inherited::default();
        parent.set("FT", Object::Name("Tx".to_string()));
        parent.set("Q", Object::Integer(1));
        let mut child = parent.clone();
        child.set("Q", Object::Integer(2));
        child.set("Opt", Object::Integer(9));
        assert_eq!(child.get("FT"), Some(&Object::Name("Tx".to_string())));
        assert_eq!(child.get("Q"), Some(&Object::Integer(2)));
        assert_eq!(parent.get("Q"), Some(&Object::Integer(1)));
        assert_eq!(child.get("Opt"), None);
    }

    #[test]
    fn test_parse_field_type() {
        assert_eq!(FormExtractor::parse_field_type("Btn"), FieldType::Button);
        assert_eq!(FormExtractor::parse_field_type("Tx"), FieldType::Text);
        assert_eq!(FormExtractor::parse_field_type("Ch"), FieldType::Choice);
        assert_eq!(FormExtractor::parse_field_type("Sig"), FieldType::Signature);
        assert!(matches!(FormExtractor::parse_field_type("Unknown"), FieldType::Unknown(_)));
    }

    /// A selected button whose export value is `/No` reports that value, not
    /// `Boolean(false)`.
    ///
    /// §12.7.4.2.3 reserves exactly one off-state name: the off appearance
    /// "shall be stored … under the name **Off**", while "**Yes** **should** be
    /// used as the name for the on state". `Off` is a *shall*, `Yes` only a
    /// *should* — so `/No` is as legitimate an on-state as `/Yes`, and `/V` is
    /// an appearance-state selector rather than a boolean.
    #[test]
    fn test_a_selected_no_button_reports_its_export_value() {
        let obj = Object::Name("No".to_string());
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
        assert!(
            matches!(value, FieldValue::Name(ref n) if n == "No"),
            "a /No on-state must keep its name, not collapse to false: {value:?}"
        );
    }

    /// Only `/Off` means unselected. Every other name is an export value.
    #[test]
    fn test_only_off_means_unselected() {
        let off =
            FormExtractor::parse_field_value(&Object::Name("Off".to_string()), &FieldType::Button);
        assert!(matches!(off, FieldValue::Boolean(false)), "{off:?}");

        for name in ["No", "Nein", "2", "Choice1", "off"] {
            let v = FormExtractor::parse_field_value(
                &Object::Name(name.to_string()),
                &FieldType::Button,
            );
            assert!(
                matches!(v, FieldValue::Name(ref n) if n == name),
                "/{name} is an export value, not the reserved off state: {v:?}"
            );
        }
    }

    /// The guard against over-fixing: existing callers depend on the two
    /// conventional on-state names still reporting true.
    #[test]
    fn test_yes_and_on_still_report_true() {
        for name in ["Yes", "On"] {
            let v = FormExtractor::parse_field_value(
                &Object::Name(name.to_string()),
                &FieldType::Button,
            );
            assert!(matches!(v, FieldValue::Boolean(true)), "/{name}: {v:?}");
        }
    }

    /// The assertion the issue is actually about: a selected `/No` must be
    /// distinguishable from a field nobody answered.
    #[test]
    fn test_an_unset_button_is_distinguishable_from_a_selected_no() {
        let selected =
            FormExtractor::parse_field_value(&Object::Name("No".to_string()), &FieldType::Button);
        let unset =
            FormExtractor::parse_field_value(&Object::Name("Off".to_string()), &FieldType::Button);
        assert_ne!(
            format!("{selected:?}"),
            format!("{unset:?}"),
            "a selected /No and an unanswered field must not read the same"
        );
    }

    #[test]
    fn test_parse_field_value_string() {
        let obj = Object::String(b"John Doe".to_vec());
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Text);
        assert!(matches!(value, FieldValue::Text(ref s) if s == "John Doe"));
    }

    #[test]
    fn test_parse_field_value_boolean() {
        // Test checkbox "Yes" name
        let obj = Object::Name("Yes".to_string());
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
        assert!(matches!(value, FieldValue::Boolean(true)));

        // Test checkbox "Off" name
        let obj = Object::Name("Off".to_string());
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
        assert!(matches!(value, FieldValue::Boolean(false)));
    }

    #[test]
    fn test_parse_field_value_array() {
        let obj = Object::Array(vec![
            Object::String(b"Option1".to_vec()),
            Object::String(b"Option2".to_vec()),
        ]);
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Choice);
        assert!(matches!(
            value,
            FieldValue::Array(ref v) if v.len() == 2 && v[0] == "Option1"
        ));
    }

    // === FormField construction tests ===

    #[test]
    fn test_form_field_construction_minimal() {
        let field = FormField {
            name: "field1".to_string(),
            field_type: FieldType::Text,
            value: FieldValue::None,
            tooltip: None,
            full_name: "field1".to_string(),
            bounds: None,
            object_ref: None,
            flags: None,
            default_value: None,
            max_length: None,
            alignment: None,
            default_appearance: None,
            border_style: None,
            options: Vec::new(),
            top_index: None,
            selected_indices: Vec::new(),
            mapping_name: None,
            rich_value: None,
            default_style: None,
            appearance_chars: None,
        };
        assert_eq!(field.name, "field1");
        assert_eq!(field.field_type, FieldType::Text);
        assert_eq!(field.value, FieldValue::None);
        assert!(field.tooltip.is_none());
        assert!(field.bounds.is_none());
        assert!(field.object_ref.is_none());
        assert!(field.flags.is_none());
    }

    #[test]
    fn test_form_field_construction_full() {
        let field = FormField {
            name: "name".to_string(),
            field_type: FieldType::Text,
            value: FieldValue::Text("John".to_string()),
            tooltip: Some("Enter name".to_string()),
            full_name: "form.name".to_string(),
            bounds: Some([10.0, 20.0, 200.0, 40.0]),
            object_ref: Some(ObjectRef::new(5, 0)),
            flags: Some(field_flags::REQUIRED),
            default_value: Some(FieldValue::Text("Default".to_string())),
            max_length: Some(100),
            alignment: Some(1),
            default_appearance: Some("/Helv 12 Tf 0 g".to_string()),
            border_style: Some(BorderStyle::default()),
            options: Vec::new(),
            top_index: None,
            selected_indices: Vec::new(),
            mapping_name: None,
            rich_value: None,
            default_style: None,
            appearance_chars: Some(AppearanceCharacteristics::default()),
        };
        assert_eq!(field.full_name, "form.name");
        assert_eq!(field.bounds.unwrap()[0], 10.0);
        assert_eq!(field.object_ref.unwrap().id, 5);
        assert_eq!(field.flags.unwrap(), field_flags::REQUIRED);
        assert_eq!(field.max_length.unwrap(), 100);
        assert_eq!(field.alignment.unwrap(), 1);
        assert!(field.default_appearance.is_some());
        assert!(field.border_style.is_some());
        assert!(field.appearance_chars.is_some());
    }

    // === FieldType tests ===

    #[test]
    fn test_field_type_equality() {
        assert_eq!(FieldType::Button, FieldType::Button);
        assert_eq!(FieldType::Text, FieldType::Text);
        assert_eq!(FieldType::Choice, FieldType::Choice);
        assert_eq!(FieldType::Signature, FieldType::Signature);
        assert_ne!(FieldType::Button, FieldType::Text);
    }

    #[test]
    fn test_field_type_unknown_variant() {
        let unknown = FieldType::Unknown("Custom".to_string());
        assert!(matches!(unknown, FieldType::Unknown(ref s) if s == "Custom"));
        // Two Unknown with same string should be equal
        assert_eq!(FieldType::Unknown("X".to_string()), FieldType::Unknown("X".to_string()));
        // Two Unknown with different strings should differ
        assert_ne!(FieldType::Unknown("X".to_string()), FieldType::Unknown("Y".to_string()));
    }

    #[test]
    fn test_field_type_clone() {
        let ft = FieldType::Button;
        let cloned = ft.clone();
        assert_eq!(ft, cloned);
    }

    // === FieldValue tests ===

    #[test]
    fn test_field_value_text() {
        let val = FieldValue::Text("hello".to_string());
        assert!(matches!(val, FieldValue::Text(ref s) if s == "hello"));
    }

    #[test]
    fn test_field_value_boolean_true() {
        let val = FieldValue::Boolean(true);
        assert!(matches!(val, FieldValue::Boolean(true)));
    }

    #[test]
    fn test_field_value_boolean_false() {
        let val = FieldValue::Boolean(false);
        assert!(matches!(val, FieldValue::Boolean(false)));
    }

    #[test]
    fn test_field_value_name() {
        let val = FieldValue::Name("Option1".to_string());
        assert!(matches!(val, FieldValue::Name(ref s) if s == "Option1"));
    }

    #[test]
    fn test_field_value_array_empty() {
        let val = FieldValue::Array(vec![]);
        assert!(matches!(val, FieldValue::Array(ref v) if v.is_empty()));
    }

    #[test]
    fn test_field_value_none() {
        let val = FieldValue::None;
        assert!(matches!(val, FieldValue::None));
    }

    #[test]
    fn test_field_value_clone() {
        let val = FieldValue::Text("test".to_string());
        let cloned = val.clone();
        assert_eq!(val, cloned);
    }

    // === parse_field_value edge cases ===

    #[test]
    fn test_parse_field_value_button_on() {
        let obj = Object::Name("On".to_string());
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
        assert!(matches!(value, FieldValue::Boolean(true)));
    }

    /// This test used to assert `/No` → `Boolean(false)` — it was pinning the
    /// defect, and it is the likely reason an earlier report was closed
    /// unmerged: the correct fix turns this red.
    ///
    /// §12.7.4.2.3 reserves `Off` with a *shall* and only *should*s `Yes`, so
    /// `/No` is an on-state name like any other and `/V` is an appearance-state
    /// selector rather than a boolean.
    #[test]
    fn test_parse_field_value_button_no() {
        let obj = Object::Name("No".to_string());
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
        assert!(
            matches!(value, FieldValue::Name(ref n) if n == "No"),
            "/No is an export value, not the reserved off state: {value:?}"
        );
    }

    #[test]
    fn test_parse_field_value_button_custom_name() {
        // A radio button with a custom name value (not Yes/On/No/Off)
        let obj = Object::Name("RadioOption3".to_string());
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
        assert!(matches!(value, FieldValue::Name(ref s) if s == "RadioOption3"));
    }

    #[test]
    fn test_parse_field_value_name_for_choice() {
        let obj = Object::Name("SelectedItem".to_string());
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Choice);
        assert!(matches!(value, FieldValue::Name(ref s) if s == "SelectedItem"));
    }

    #[test]
    fn test_parse_field_value_name_for_text_field() {
        let obj = Object::Name("SomeName".to_string());
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Text);
        assert!(matches!(value, FieldValue::Name(ref s) if s == "SomeName"));
    }

    #[test]
    fn test_parse_field_value_boolean_object() {
        let obj = Object::Boolean(true);
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
        assert!(matches!(value, FieldValue::Boolean(true)));

        let obj = Object::Boolean(false);
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
        assert!(matches!(value, FieldValue::Boolean(false)));
    }

    #[test]
    fn test_parse_field_value_null_returns_none() {
        let obj = Object::Null;
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Text);
        assert!(matches!(value, FieldValue::None));
    }

    #[test]
    fn test_parse_field_value_integer_returns_none() {
        let obj = Object::Integer(42);
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Text);
        assert!(matches!(value, FieldValue::None));
    }

    #[test]
    fn test_parse_field_value_array_with_names() {
        let obj = Object::Array(vec![
            Object::Name("Item1".to_string()),
            Object::Name("Item2".to_string()),
        ]);
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Choice);
        match value {
            FieldValue::Array(v) => {
                assert_eq!(v.len(), 2);
                assert_eq!(v[0], "Item1");
                assert_eq!(v[1], "Item2");
            },
            _ => panic!("Expected Array"),
        }
    }

    #[test]
    fn test_parse_field_value_array_mixed_types() {
        // Array with mixed types - non-string/name items should be filtered out
        let obj = Object::Array(vec![
            Object::String(b"Text".to_vec()),
            Object::Integer(42), // Should be filtered out
            Object::Name("Name".to_string()),
        ]);
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Choice);
        match value {
            FieldValue::Array(v) => {
                assert_eq!(v.len(), 2);
                assert_eq!(v[0], "Text");
                assert_eq!(v[1], "Name");
            },
            _ => panic!("Expected Array"),
        }
    }

    // === BorderStyle tests ===

    #[test]
    fn test_border_style_default() {
        let bs = BorderStyle::default();
        assert_eq!(bs.width, 1.0);
        assert_eq!(bs.style, BorderStyleType::Solid);
        assert!(bs.dash_array.is_none());
    }

    #[test]
    fn test_border_style_custom() {
        let bs = BorderStyle {
            width: 2.5,
            style: BorderStyleType::Dashed,
            dash_array: Some(vec![3.0, 2.0]),
        };
        assert_eq!(bs.width, 2.5);
        assert_eq!(bs.style, BorderStyleType::Dashed);
        assert_eq!(bs.dash_array.as_ref().unwrap(), &vec![3.0, 2.0]);
    }

    #[test]
    fn test_border_style_type_from_pdf_name_all_variants() {
        assert_eq!(BorderStyleType::from_pdf_name("S"), BorderStyleType::Solid);
        assert_eq!(BorderStyleType::from_pdf_name("D"), BorderStyleType::Dashed);
        assert_eq!(BorderStyleType::from_pdf_name("B"), BorderStyleType::Beveled);
        assert_eq!(BorderStyleType::from_pdf_name("I"), BorderStyleType::Inset);
        assert_eq!(BorderStyleType::from_pdf_name("U"), BorderStyleType::Underline);
    }

    #[test]
    fn test_border_style_type_from_pdf_name_unknown() {
        // Unknown names should default to Solid
        assert_eq!(BorderStyleType::from_pdf_name("X"), BorderStyleType::Solid);
        assert_eq!(BorderStyleType::from_pdf_name(""), BorderStyleType::Solid);
    }

    #[test]
    fn test_border_style_type_to_pdf_name() {
        assert_eq!(BorderStyleType::Solid.to_pdf_name(), "S");
        assert_eq!(BorderStyleType::Dashed.to_pdf_name(), "D");
        assert_eq!(BorderStyleType::Beveled.to_pdf_name(), "B");
        assert_eq!(BorderStyleType::Inset.to_pdf_name(), "I");
        assert_eq!(BorderStyleType::Underline.to_pdf_name(), "U");
    }

    #[test]
    fn test_border_style_type_roundtrip() {
        let variants = vec![
            BorderStyleType::Solid,
            BorderStyleType::Dashed,
            BorderStyleType::Beveled,
            BorderStyleType::Inset,
            BorderStyleType::Underline,
        ];
        for v in variants {
            let name = v.to_pdf_name();
            let back = BorderStyleType::from_pdf_name(name);
            assert_eq!(v, back);
        }
    }

    #[test]
    fn test_border_style_type_default() {
        let bst: BorderStyleType = Default::default();
        assert_eq!(bst, BorderStyleType::Solid);
    }

    // === AppearanceCharacteristics tests ===

    #[test]
    fn test_appearance_characteristics_default() {
        let ac = AppearanceCharacteristics::default();
        assert!(ac.background_color.is_none());
        assert!(ac.border_color.is_none());
        assert!(ac.caption.is_none());
        assert!(ac.rollover_caption.is_none());
        assert!(ac.alternate_caption.is_none());
        assert!(ac.rotation.is_none());
    }

    #[test]
    fn test_appearance_characteristics_custom() {
        let ac = AppearanceCharacteristics {
            background_color: Some([1.0, 0.0, 0.0]),
            border_color: Some([0.0, 0.0, 1.0]),
            caption: Some("OK".to_string()),
            rollover_caption: Some("Hover".to_string()),
            alternate_caption: Some("Pressed".to_string()),
            rotation: Some(90),
        };
        assert_eq!(ac.background_color.unwrap(), [1.0, 0.0, 0.0]);
        assert_eq!(ac.border_color.unwrap(), [0.0, 0.0, 1.0]);
        assert_eq!(ac.caption.as_deref(), Some("OK"));
        assert_eq!(ac.rollover_caption.as_deref(), Some("Hover"));
        assert_eq!(ac.alternate_caption.as_deref(), Some("Pressed"));
        assert_eq!(ac.rotation.unwrap(), 90);
    }

    // === parse_border_style tests ===

    #[test]
    fn test_parse_border_style_full() {
        use std::collections::HashMap;
        let mut dict = HashMap::new();
        dict.insert("W".to_string(), Object::Real(2.0));
        dict.insert("S".to_string(), Object::Name("D".to_string()));
        dict.insert("D".to_string(), Object::Array(vec![Object::Integer(3), Object::Integer(1)]));
        let obj = Object::Dictionary(dict);
        let bs = FormExtractor::parse_border_style(&obj).unwrap();
        assert_eq!(bs.width, 2.0);
        assert_eq!(bs.style, BorderStyleType::Dashed);
        assert_eq!(bs.dash_array.unwrap(), vec![3.0, 1.0]);
    }

    #[test]
    fn test_parse_border_style_integer_width() {
        use std::collections::HashMap;
        let mut dict = HashMap::new();
        dict.insert("W".to_string(), Object::Integer(3));
        let obj = Object::Dictionary(dict);
        let bs = FormExtractor::parse_border_style(&obj).unwrap();
        assert_eq!(bs.width, 3.0);
        assert_eq!(bs.style, BorderStyleType::Solid); // default
    }

    /// Table 166: a dashed style without /D takes [3]; dash lengths are
    /// numbers, kept as given.
    #[test]
    fn test_parse_border_style_dash_default_and_numbers() {
        use std::collections::HashMap;
        let mut d = HashMap::new();
        d.insert("S".to_string(), Object::Name("D".into()));
        let bs = FormExtractor::parse_border_style(&Object::Dictionary(d.clone())).unwrap();
        assert_eq!(bs.dash_array, Some(vec![3.0]));
        d.insert("D".to_string(), Object::Array(vec![Object::Real(2.5), Object::Integer(1)]));
        let bs = FormExtractor::parse_border_style(&Object::Dictionary(d)).unwrap();
        assert_eq!(bs.dash_array, Some(vec![2.5, 1.0]));
    }

    #[test]
    fn test_parse_border_style_defaults() {
        use std::collections::HashMap;
        let dict = HashMap::new();
        let obj = Object::Dictionary(dict);
        let bs = FormExtractor::parse_border_style(&obj).unwrap();
        assert_eq!(bs.width, 1.0); // default width
        assert_eq!(bs.style, BorderStyleType::Solid); // default style
        assert!(bs.dash_array.is_none());
    }

    #[test]
    fn test_parse_border_style_not_dict() {
        let obj = Object::Integer(42);
        let result = FormExtractor::parse_border_style(&obj);
        assert!(result.is_none());
    }

    // === field_flags tests ===

    #[test]
    fn test_field_flags_read_only() {
        assert_eq!(field_flags::READ_ONLY, 1);
    }

    #[test]
    fn test_field_flags_required() {
        assert_eq!(field_flags::REQUIRED, 2);
    }

    #[test]
    fn test_field_flags_no_export() {
        assert_eq!(field_flags::NO_EXPORT, 4);
    }

    #[test]
    fn test_a_comb_needs_its_flag_a_max_len_and_no_conflicting_flag() {
        use field_flags::{COMB, MULTILINE, PASSWORD};
        assert_eq!(comb_cells(COMB, Some(6)), Some(6));
        assert_eq!(comb_cells(COMB, None), None);
        assert_eq!(comb_cells(COMB, Some(0)), None);
        assert_eq!(comb_cells(0, Some(6)), None);
        assert_eq!(comb_cells(COMB | MULTILINE, Some(6)), None);
        assert_eq!(comb_cells(COMB | PASSWORD, Some(6)), None);
        assert_eq!(comb_cells(COMB | 1 << 20, Some(6)), None, "FileSelect");
    }

    #[test]
    fn test_field_flags_combined() {
        let flags = field_flags::READ_ONLY | field_flags::REQUIRED;
        assert_eq!(flags, 3);
        assert!(flags & field_flags::READ_ONLY != 0);
        assert!(flags & field_flags::REQUIRED != 0);
        assert!(flags & field_flags::NO_EXPORT == 0);
    }

    #[test]
    fn test_field_flags_button_flags() {
        assert_eq!(field_flags::PUSH_BUTTON, 1 << 16);
        assert_eq!(field_flags::RADIO, 1 << 15);
    }

    #[test]
    fn test_field_flags_text_flags() {
        assert_eq!(field_flags::MULTILINE, 1 << 12);
        assert_eq!(field_flags::PASSWORD, 1 << 13);
        assert_eq!(field_flags::DO_NOT_SCROLL, 1 << 23);
        assert_eq!(field_flags::COMB, 1 << 24);
        assert_eq!(field_flags::RICH_TEXT, 1 << 25);
    }

    #[test]
    fn test_field_flags_choice_flags() {
        assert_eq!(field_flags::COMBO, 1 << 17);
        assert_eq!(field_flags::EDIT, 1 << 18);
        assert_eq!(field_flags::SORT, 1 << 19);
        assert_eq!(field_flags::MULTI_SELECT, 1 << 21);
        assert_eq!(field_flags::DO_NOT_SPELL_CHECK, 1 << 22);
        assert_eq!(field_flags::COMMIT_ON_SEL_CHANGE, 1 << 26);
    }

    // === decode_text_string tests ===

    #[test]
    fn test_decode_text_string_ascii() {
        let bytes = b"Hello World";
        let result = FormExtractor::decode_text_string(bytes);
        assert_eq!(result, Some("Hello World".to_string()));
    }

    #[test]
    fn test_decode_text_string_utf16be() {
        // UTF-16BE BOM + "Hi"
        let bytes = vec![0xFE, 0xFF, 0x00, 0x48, 0x00, 0x69];
        let result = FormExtractor::decode_text_string(&bytes);
        assert_eq!(result, Some("Hi".to_string()));
    }

    #[test]
    fn test_decode_text_string_empty() {
        let bytes = b"";
        let result = FormExtractor::decode_text_string(bytes);
        assert_eq!(result, Some("".to_string()));
    }

    #[test]
    fn test_decode_text_string_utf16be_empty_after_bom() {
        // Just the BOM, no content
        let bytes = vec![0xFE, 0xFF];
        let result = FormExtractor::decode_text_string(&bytes);
        assert_eq!(result, Some("".to_string()));
    }

    // === FormField clone and debug tests ===

    #[test]
    fn test_form_field_clone() {
        let field = FormField {
            name: "test".to_string(),
            field_type: FieldType::Text,
            value: FieldValue::Text("val".to_string()),
            tooltip: Some("tip".to_string()),
            full_name: "test".to_string(),
            bounds: Some([0.0, 0.0, 100.0, 20.0]),
            object_ref: None,
            flags: Some(1),
            default_value: None,
            max_length: Some(50),
            alignment: Some(0),
            default_appearance: None,
            border_style: None,
            options: Vec::new(),
            top_index: None,
            selected_indices: Vec::new(),
            mapping_name: None,
            rich_value: None,
            default_style: None,
            appearance_chars: None,
        };
        let cloned = field.clone();
        assert_eq!(cloned.name, "test");
        assert_eq!(cloned.flags, Some(1));
        assert_eq!(cloned.max_length, Some(50));
    }

    #[test]
    fn test_form_field_debug() {
        let field = FormField {
            name: "f".to_string(),
            field_type: FieldType::Signature,
            value: FieldValue::None,
            tooltip: None,
            full_name: "f".to_string(),
            bounds: None,
            object_ref: None,
            flags: None,
            default_value: None,
            max_length: None,
            alignment: None,
            default_appearance: None,
            border_style: None,
            options: Vec::new(),
            top_index: None,
            selected_indices: Vec::new(),
            mapping_name: None,
            rich_value: None,
            default_style: None,
            appearance_chars: None,
        };
        let debug_str = format!("{:?}", field);
        assert!(debug_str.contains("Signature"));
    }

    // === FieldType and FieldValue parse tests ===

    #[test]
    fn test_parse_field_type_all_known() {
        assert_eq!(FormExtractor::parse_field_type("Btn"), FieldType::Button);
        assert_eq!(FormExtractor::parse_field_type("Tx"), FieldType::Text);
        assert_eq!(FormExtractor::parse_field_type("Ch"), FieldType::Choice);
        assert_eq!(FormExtractor::parse_field_type("Sig"), FieldType::Signature);
    }

    #[test]
    fn test_parse_field_type_preserves_unknown_name() {
        match FormExtractor::parse_field_type("FooBar") {
            FieldType::Unknown(s) => assert_eq!(s, "FooBar"),
            _ => panic!("Expected Unknown variant"),
        }
    }

    #[test]
    fn test_parse_field_value_utf16be_string() {
        // UTF-16BE BOM + "AB"
        let bytes = vec![0xFE, 0xFF, 0x00, 0x41, 0x00, 0x42];
        let obj = Object::String(bytes);
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Text);
        assert!(matches!(value, FieldValue::Text(ref s) if s == "AB"));
    }

    #[test]
    fn test_parse_field_value_real_returns_none() {
        let obj = Object::Real(std::f64::consts::PI);
        let value = FormExtractor::parse_field_value(&obj, &FieldType::Text);
        assert!(matches!(value, FieldValue::None));
    }
}
