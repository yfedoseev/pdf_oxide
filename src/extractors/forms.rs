//! AcroForm field extraction.
//!
//! Extracts form fields from PDF documents that use AcroForms (Interactive Forms).
//! See ISO 32000-1:2008, Section 12.7 - Interactive Forms.

use crate::document::{PdfDocument, Resolved};
use crate::error::{Error, Result};
use crate::extractors::warnings::{Warning, WarningCategory};
use crate::limits::Allowance;
use crate::object::{Object, ObjectRef};
use crate::text_string::decode_within;
use std::sync::Arc;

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
/// The most bytes of names, values and captions one read of a document's fields
/// takes in: a field keeps its ancestors' names and values (§12.7.3.1), and any
/// number of fields may name one long string.
const MAX_FIELD_BYTES: usize = if cfg!(test) {
    1024 * 1024
} else {
    256 * 1024 * 1024
};

/// The text a `/RV` stream holds. What decoding it took is counted, also when
/// it fails or its last filter gives less than those before.
fn rich_text_within(doc: &PdfDocument, stream: &Object, allowance: &Allowance) -> Option<String> {
    if allowance.is_spent() {
        return None;
    }
    let before = crate::decoders::bytes_decoded();
    let text = doc.stream_data_at(stream).ok();
    let cost = usize::try_from(crate::decoders::bytes_decoded() - before).unwrap_or(usize::MAX);
    // The text itself is counted as it is read.
    let length = text.as_ref().map_or(0, Vec::len);
    if !allowance.take(cost.saturating_sub(length)) {
        return None;
    }
    decode_within(&text?, allowance)
}

/// The inheritable entries in force at a field (ISO 32000-1:2008 Table 220,
/// §12.7.3.3, Table 229): the nearest ancestor's, unless the field sets its
/// own.
#[derive(Clone, Default)]
struct Inherited {
    values: Vec<(&'static str, Arc<Object>)>,
}

impl Inherited {
    const KEYS: [&'static str; 7] = ["FT", "Ff", "V", "DV", "DA", "Q", "MaxLen"];

    fn get(&self, key: &str) -> Option<&Object> {
        self.values
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| &**v)
    }

    fn set(&mut self, key: &str, value: Arc<Object>) {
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
    /// `obj` with a reference resolved, read where it is: a field is copied
    /// for none of its entries.
    fn resolve_object<'a>(doc: &PdfDocument, obj: &'a Object) -> Result<Resolved<'a>> {
        doc.resolve_shared(obj)
    }

    /// The text of the text string `obj` is or names, `None` when `allowance`
    /// has no room for it.
    fn text_of(doc: &PdfDocument, obj: &Object, allowance: &Allowance) -> Option<String> {
        let string = Self::resolve_object(doc, obj).ok()?;
        decode_within(string.as_string()?, allowance)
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
                defaults.set(key, Self::resolve_object(doc, value)?.into_shared());
            }
        }

        // Extract fields recursively, each field once. The fields without a
        // /Parent are walked first: a field the array also lists beside its
        // parent is then reached through the parent, which gives its full
        // name and the values it inherits (§12.7.3.2).
        let mut result = Vec::new();
        let mut visited = std::collections::HashSet::new();
        let allowance = Allowance::of(MAX_FIELD_BYTES);
        let has_parent = |f: &Object| {
            Self::resolve_object(doc, f)
                .ok()
                .and_then(|o| o.as_dict().map(|d| d.contains_key("Parent")))
                .unwrap_or(false)
        };
        let (kids, roots): (Vec<&Object>, Vec<&Object>) =
            fields_array.iter().partition(|field| has_parent(field));
        for field_ref in roots.into_iter().chain(kids) {
            Self::extract_field_recursive(
                doc,
                field_ref,
                "",
                &defaults,
                0,
                &mut visited,
                &allowance,
                &mut result,
            )?;
        }
        if allowance.is_spent() {
            doc.push_structured_warning_once(Warning {
                category: WarningCategory::ContentSkipped,
                page: None,
                message: format!(
                    "the form's fields hold more than {MAX_FIELD_BYTES} bytes of names and \
                     values; the field that went past them and those after it are not read"
                ),
                spec_section: Some("12.7.3"),
            });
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
    /// * `allowance` - The bytes the fields may still take in
    /// * `result` - Vector to accumulate extracted fields
    fn extract_field_recursive(
        doc: &PdfDocument,
        field_ref: &Object,
        parent_name: &str,
        parent: &Inherited,
        depth: usize,
        visited: &mut std::collections::HashSet<crate::object::ObjectRef>,
        allowance: &Allowance,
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

        if allowance.is_spent() {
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
                inherited.set(key, Self::resolve_object(doc, value)?.into_shared());
            }
        }

        // Get field name from /T (partial name)
        let partial_name = field_dict
            .get("T")
            .and_then(|obj| Self::text_of(doc, obj, allowance))
            .unwrap_or_default();

        // Build full qualified name
        let full_name = if parent_name.is_empty() {
            partial_name.clone()
        } else if partial_name.is_empty() {
            parent_name.to_string()
        } else {
            format!("{}.{}", parent_name, partial_name)
        };

        if !allowance.take(partial_name.len().saturating_add(full_name.len())) {
            return Ok(());
        }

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
                Resolved::Borrowed(&Object::Null)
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
                        allowance,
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
                .as_deref(),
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
        let inherited_value = |key: &str| {
            inherited
                .get(key)
                .filter(|obj| allowance.take_object(obj))
                .map(|obj| Self::parse_field_value(obj, &field_type))
        };
        let value = inherited_value("V").unwrap_or(FieldValue::None);
        // A button with no /V may still show a state: its widget's /AS is
        // the appearance the page draws (§12.5.5), and a producer that sets
        // only that has checked the box all the same.
        let value = match value {
            FieldValue::None if field_type == FieldType::Button => {
                Self::widget_appearance_state(doc, field_dict, allowance)
                    .map(|state| Self::parse_field_value(&Object::Name(state), &field_type))
                    .unwrap_or(FieldValue::None)
            },
            v => v,
        };

        // Extract tooltip
        let tooltip = field_dict
            .get("TU")
            .and_then(|obj| Self::text_of(doc, obj, allowance));

        // §12.7.3.1: /Rect, /BS and /MK are widget entries. A field that is
        // not its own widget takes them from its first widget kid.
        let kids = match field_dict.get("Kids") {
            Some(kids) if !field_dict.contains_key("Rect") => Self::resolve_object(doc, kids)
                .ok()
                .filter(|kids| allowance.take_object(kids)),
            _ => None,
        };
        let is_widget = |kid: &Resolved<'_>| {
            let subtype = kid.as_dict().and_then(|dict| dict.get("Subtype"));
            subtype.and_then(Object::as_name) == Some("Widget")
        };
        let kid_widget = kids
            .as_deref()
            .and_then(Object::as_array)
            .into_iter()
            .flatten()
            .filter_map(|kid| Self::resolve_object(doc, kid).ok())
            .find(is_widget);
        let widget_dict = kid_widget
            .as_deref()
            .and_then(Object::as_dict)
            .unwrap_or(field_dict);

        // Extract field bounds from /Rect [x1, y1, x2, y2]
        let bounds = widget_dict
            .get("Rect")
            .and_then(|obj| Self::resolve_object(doc, obj).ok())
            .and_then(|obj| {
                let arr = obj.as_array()?;
                if arr.len() == 4 {
                    let mut coords = Vec::with_capacity(4);
                    for item in arr {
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
        let default_value = inherited_value("DV");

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
            .and_then(Object::as_string)
            .and_then(|da| decode_within(da, allowance));

        // Extract border style /BS
        let border_style = widget_dict
            .get("BS")
            .and_then(|obj| Self::resolve_object(doc, obj).ok())
            .filter(|bs| allowance.take_object(bs))
            .and_then(|obj| Self::parse_border_style(&obj));

        // Extract appearance characteristics /MK
        let appearance_chars = widget_dict
            .get("MK")
            .and_then(|obj| Self::resolve_object(doc, obj).ok())
            .and_then(|obj| Self::parse_appearance_characteristics(doc, &obj, allowance));

        // Table 231: /Opt holds text strings or [export display] pairs.
        let text = |o: &Object| Self::text_of(doc, o, allowance);
        let options: Vec<ChoiceOption> = field_dict
            .get("Opt")
            .and_then(|obj| Self::resolve_object(doc, obj).ok())
            .filter(|options| allowance.take_object(options))
            .and_then(|opts| {
                let options = opts.as_array()?.iter();
                let options =
                    options.filter_map(|opt| match &*Self::resolve_object(doc, opt).ok()? {
                        Object::Array(pair) if pair.len() == 2 => Some(ChoiceOption {
                            export: text(&pair[0])?,
                            display: text(&pair[1])?,
                        }),
                        other => text(other).map(|t| ChoiceOption {
                            export: t.clone(),
                            display: t,
                        }),
                    });
                Some(options.collect())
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
            .filter(|indices| allowance.take_object(indices))
            .and_then(|obj| Some(obj.as_array()?.iter().filter_map(index).collect()))
            .unwrap_or_default();
        let mapping_name = field_dict.get("TM").and_then(text);
        // §12.7.3.4: /RV is a text string or a stream of text.
        let rich_value =
            field_dict
                .get("RV")
                .and_then(|obj| match &*Self::resolve_object(doc, obj).ok()? {
                    Object::Stream { .. } => rich_text_within(doc, obj, allowance),
                    other => text(other),
                });
        let default_style = field_dict.get("DS").and_then(text);

        // A field read in part is not a field of the document.
        if allowance.is_spent() {
            return Ok(());
        }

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
        allowance: &Allowance,
    ) -> Option<String> {
        let own = field_dict
            .get("AS")
            .and_then(|a| a.as_name())
            .map(str::to_string);
        let kids = field_dict
            .get("Kids")
            .and_then(|k| Self::resolve_object(doc, k).ok())
            .filter(|kids| allowance.take_object(kids));
        let kids = kids.as_deref().and_then(Object::as_array);
        let states = own
            .into_iter()
            .chain(kids.into_iter().flatten().filter_map(|kid| {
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
        allowance: &Allowance,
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
            .and_then(|o| parse_color(o.as_array()?));

        let border_color = dict
            .get("BC")
            .and_then(|o| Self::resolve_object(doc, o).ok())
            .and_then(|o| parse_color(o.as_array()?));

        let text = |o: &Object| Self::text_of(doc, o, allowance);
        let caption = dict.get("CA").and_then(text);

        let rollover_caption = dict.get("RC").and_then(text);

        let alternate_caption = dict.get("AC").and_then(text);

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
#[path = "_tests/forms__tests.rs"]
mod tests;
