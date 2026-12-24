//! XFA (XML Forms Architecture) parser.
//!
//! This module parses XFA form data from PDF documents. XFA is an XML-based
//! form specification used in some PDFs, particularly government and financial forms.
//!
//! # XFA Packet Structure
//!
//! XFA forms contain several XML packets:
//! - **template**: Form structure and field definitions
//! - **datasets**: Form data values
//! - **config**: Configuration settings
//! - **form**: Runtime form state
//!
//! # Limitations
//!
//! This parser supports static XFA conversion only:
//! - Extracts field definitions and values
//! - Does NOT support dynamic XFA features (scripts, calculations)
//! - Does NOT support complex layouts (tables, grids)

use crate::error::{Error, Result};
use crate::fdf::reader::NameBudget;
use quick_xml::events::Event;
use quick_xml::Reader;
use std::collections::HashMap;

/// US Letter page width in points (8.5 inches × 72 points/inch).
const LETTER_WIDTH: f32 = 612.0;
/// US Letter page height in points (11 inches × 72 points/inch).
const LETTER_HEIGHT: f32 = 792.0;

/// How deep the elements of a packet may nest before it is refused.
const MAX_ELEMENT_DEPTH: usize = 256;

/// The bytes of binding paths any form may have, whatever its size. A cell of
/// a table is a few bytes of XML, `<a>1</a>`, under a path of a hundred, so an
/// ordinary form of a few thousand rows is past a multiple of its size.
const BINDING_BYTES_FLOOR: usize = 64 * 1024 * 1024;

fn check_depth(open_elements: usize) -> Result<()> {
    if open_elements > MAX_ELEMENT_DEPTH {
        return Err(Error::InvalidPdf("XFA elements nest too deeply".into()));
    }
    Ok(())
}

/// XFA field type extracted from template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XfaFieldType {
    /// Text field (textEdit)
    Text,
    /// Numeric field (numericEdit)
    Numeric,
    /// Date field (dateTimeEdit)
    DateTime,
    /// Checkbox (checkButton)
    Checkbox,
    /// Radio button group (choiceList with appearance=minimal)
    RadioGroup,
    /// Drop-down list (choiceList)
    DropDown,
    /// List box (choiceList with appearance=full)
    ListBox,
    /// Button (button)
    Button,
    /// Signature field (signature)
    Signature,
    /// Image field (imageEdit)
    Image,
    /// Barcode field (barcode)
    Barcode,
    /// Unknown field type
    Unknown(String),
}

impl XfaFieldType {
    /// Parse from XFA UI element name.
    pub fn from_xfa_name(name: &str) -> Self {
        match name {
            "textEdit" => Self::Text,
            "numericEdit" => Self::Numeric,
            "dateTimeEdit" => Self::DateTime,
            "checkButton" => Self::Checkbox,
            "choiceList" => Self::DropDown, // Default, may be ListBox based on appearance
            "button" => Self::Button,
            "signature" => Self::Signature,
            "imageEdit" => Self::Image,
            "barcode" => Self::Barcode,
            _ => Self::Unknown(name.to_string()),
        }
    }
}

/// An option in a choice field (dropdown, list box, radio group).
#[derive(Debug, Clone)]
pub struct XfaOption {
    /// Display text
    pub text: String,
    /// Value when selected
    pub value: String,
}

/// A field extracted from XFA template.
#[derive(Debug, Clone)]
pub struct XfaField {
    /// Field name
    pub name: String,
    /// Full path/binding (e.g., `topmostSubform[0].Page1[0].field1[0]`)
    pub binding: String,
    /// Field type
    pub field_type: XfaFieldType,
    /// Tooltip/caption
    pub tooltip: Option<String>,
    /// Caption text
    pub caption: Option<String>,
    /// Default value
    pub default_value: Option<String>,
    /// Current value from datasets
    pub value: Option<String>,
    /// Options for choice fields
    pub options: Vec<XfaOption>,
    /// Is field required
    pub required: bool,
    /// Is field read-only
    pub readonly: bool,
    /// Maximum length (for text fields)
    pub max_length: Option<u32>,
    /// Width hint
    pub width: Option<f32>,
    /// Height hint
    pub height: Option<f32>,
    /// X position hint
    pub x: Option<f32>,
    /// Y position hint
    pub y: Option<f32>,
}

impl XfaField {
    /// Create a new XFA field.
    pub fn new(name: impl Into<String>, binding: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            binding: binding.into(),
            field_type: XfaFieldType::Text,
            tooltip: None,
            caption: None,
            default_value: None,
            value: None,
            options: Vec::new(),
            required: false,
            readonly: false,
            max_length: None,
            width: None,
            height: None,
            x: None,
            y: None,
        }
    }
}

/// A page extracted from XFA template.
#[derive(Debug, Clone)]
pub struct XfaPage {
    /// Page name
    pub name: String,
    /// Fields on this page
    pub fields: Vec<XfaField>,
    /// Width in points
    pub width: f32,
    /// Height in points
    pub height: f32,
}

impl Default for XfaPage {
    fn default() -> Self {
        Self {
            name: String::new(),
            fields: Vec::new(),
            width: LETTER_WIDTH,
            height: LETTER_HEIGHT,
        }
    }
}

/// Parsed XFA form.
#[derive(Debug, Clone, Default)]
pub struct XfaForm {
    /// Form name/title
    pub name: Option<String>,
    /// Pages in the form
    pub pages: Vec<XfaPage>,
    /// All fields (flattened)
    pub fields: Vec<XfaField>,
    /// Field values from datasets (binding -> value)
    pub dataset_values: HashMap<String, String>,
    /// Raw template XML (for debugging)
    pub template_xml: Option<String>,
    /// Raw datasets XML (for debugging)
    pub datasets_xml: Option<String>,
}

impl XfaForm {
    /// Get a field by name.
    pub fn get_field(&self, name: &str) -> Option<&XfaField> {
        self.fields.iter().find(|f| f.name == name)
    }

    /// Get a field by binding path.
    pub fn get_field_by_binding(&self, binding: &str) -> Option<&XfaField> {
        self.fields.iter().find(|f| f.binding == binding)
    }

    /// Get total number of fields.
    pub fn field_count(&self) -> usize {
        self.fields.len()
    }
}

/// XFA parser.
pub struct XfaParser {
    /// Parsed form
    form: XfaForm,
    /// Current parsing context stack (element names)
    context_stack: Vec<String>,
    /// Current binding path parts
    binding_parts: Vec<String>,
}

impl Default for XfaParser {
    fn default() -> Self {
        Self::new()
    }
}

impl XfaParser {
    /// Create a new parser.
    pub fn new() -> Self {
        Self {
            form: XfaForm::default(),
            context_stack: Vec::new(),
            binding_parts: Vec::new(),
        }
    }

    /// Parse XFA data from raw bytes.
    ///
    /// The XFA data may be a single XML stream or an array of packets.
    pub fn parse(&mut self, xfa_data: &[u8]) -> Result<XfaForm> {
        // Try to parse as XML
        let xml_str = String::from_utf8_lossy(xfa_data);
        self.form.template_xml = Some(xml_str.to_string());

        // Check if this is a complete XDP (XFA Data Package). A namespace
        // prefix is the writer's choice, so the packets are found by their
        // local names: `<xdp:xdp>` and `<pkg:xdp>` are the same element.
        if element_span(&xml_str, "xdp").is_some() || element_span(&xml_str, "datasets").is_some() {
            self.parse_xdp(&xml_str)?;
        } else if xml_str.contains("<template") {
            // Just a template packet
            self.parse_template(&xml_str)?;
        } else if element_span(&xml_str, "data").is_some() {
            // Just a datasets packet
            self.parse_datasets(&xml_str)?;
        }

        // Apply dataset values to fields
        self.apply_dataset_values();

        Ok(std::mem::take(&mut self.form))
    }

    /// Parse XFA packets from a PDF XFA array.
    ///
    /// XFA in PDFs can be an array: [name1, stream1, name2, stream2, ...]
    pub fn parse_packets(&mut self, packets: &[(String, Vec<u8>)]) -> Result<XfaForm> {
        for (name, data) in packets {
            let xml_str = String::from_utf8_lossy(data);

            match name.as_str() {
                "template" => {
                    self.form.template_xml = Some(xml_str.to_string());
                    self.parse_template(&xml_str)?;
                },
                "datasets" => {
                    self.form.datasets_xml = Some(xml_str.to_string());
                    self.parse_datasets(&xml_str)?;
                },
                // Other packets (config, form, etc.) are not needed for static conversion
                _ => {},
            }
        }

        // Apply dataset values to fields
        self.apply_dataset_values();

        Ok(std::mem::take(&mut self.form))
    }

    /// Parse a complete XDP document.
    fn parse_xdp(&mut self, xml: &str) -> Result<()> {
        // Extract template section
        if let Some(template_start) = xml.find("<template") {
            // Its end is the closing tag after it: one before closes nothing.
            let from_start = &xml[template_start..];
            if let Some(template_end) = from_start.find("</template>") {
                self.parse_template(&from_start[..template_end + "</template>".len()])?;
            }
        }

        // Extract datasets section, under whatever prefix it was written.
        if let Some(span) = element_span(xml, "datasets") {
            let datasets_xml = &xml[span];
            self.form.datasets_xml = Some(datasets_xml.to_string());
            self.parse_datasets(datasets_xml)?;
        }

        Ok(())
    }

    /// Parse the template packet.
    fn parse_template(&mut self, xml: &str) -> Result<()> {
        let mut reader = Reader::from_str(xml);
        reader.config_mut().trim_text(true);

        let mut current_field: Option<XfaField> = None;
        let mut current_page: Option<XfaPage> = None;
        // A field's x/y are relative to the subform that holds it (XFA
        // §2.6); each open subform's offset from the page, innermost last.
        let mut offsets: Vec<(f32, f32)> = Vec::new();
        // The page size a pageArea's `medium` gives.
        let mut medium: Option<(f32, f32)> = None;
        let mut in_items = false;
        // An open exclGroup: one radio-group field whose options are the
        // check buttons inside it (XFA §2.9).
        let mut current_group: Option<XfaField> = None;
        let mut current_option_text = String::new();
        let mut current_option_value = String::new();
        let mut budget = NameBudget::with_floor(xml.len(), BINDING_BYTES_FLOOR);

        loop {
            let event = reader.read_event();
            let is_empty = matches!(event, Ok(Event::Empty(_)));
            match event {
                Ok(Event::Start(ref e)) | Ok(Event::Empty(ref e)) => {
                    let local_name = e.local_name().as_ref().to_string();

                    match local_name.as_str() {
                        "medium" => {
                            // §8 pageArea: `short` and `long` are the sheet's
                            // edges; `landscape` turns the long one across.
                            let short = self
                                .get_attribute(e, "short")
                                .and_then(|v| self.parse_dimension(&v));
                            let long = self
                                .get_attribute(e, "long")
                                .and_then(|v| self.parse_dimension(&v));
                            if let (Some(short), Some(long)) = (short, long) {
                                let landscape = self.get_attribute(e, "orientation").as_deref()
                                    == Some("landscape");
                                medium.get_or_insert(if landscape {
                                    (long, short)
                                } else {
                                    (short, long)
                                });
                            }
                        },
                        "subform" => {
                            if !is_empty {
                                let (px, py) = offsets.last().copied().unwrap_or((0.0, 0.0));
                                let x = self
                                    .get_attribute(e, "x")
                                    .and_then(|v| self.parse_dimension(&v))
                                    .unwrap_or(0.0);
                                let y = self
                                    .get_attribute(e, "y")
                                    .and_then(|v| self.parse_dimension(&v))
                                    .unwrap_or(0.0);
                                offsets.push((px + x, py + y));
                            }
                            // Check if this is a page-level subform
                            let name = self.get_attribute(e, "name");
                            if let Some(name) = name {
                                self.binding_parts.push(format!("{}[0]", name));

                                // Check for page-like subforms
                                if name.contains("Page") || current_page.is_none() {
                                    current_page = Some(XfaPage {
                                        name,
                                        ..Default::default()
                                    });
                                }
                            }
                        },
                        "field" => {
                            let name = self.get_attribute(e, "name").unwrap_or_default();
                            let mut binding = self.binding_parts.join(".");
                            if !binding.is_empty() {
                                binding.push('.');
                            }
                            binding.push_str(&format!("{}[0]", name));

                            budget.take(&binding, 0)?;

                            let mut field = XfaField::new(&name, binding);

                            // Get dimensions from attributes
                            if let Some(w) = self.get_attribute(e, "w") {
                                field.width = self.parse_dimension(&w);
                            }
                            if let Some(h) = self.get_attribute(e, "h") {
                                field.height = self.parse_dimension(&h);
                            }
                            // Relative to the enclosing subform, measured
                            // down from its top.
                            let (ox, oy) = offsets.last().copied().unwrap_or((0.0, 0.0));
                            if let Some(x) = self.get_attribute(e, "x") {
                                field.x = self.parse_dimension(&x).map(|x| ox + x);
                            }
                            if let Some(y) = self.get_attribute(e, "y") {
                                field.y = self.parse_dimension(&y).map(|y| oy + y);
                            }

                            current_field = Some(field);
                        },
                        "exclGroup" if !is_empty => {
                            let name = self.get_attribute(e, "name").unwrap_or_default();
                            let mut binding = self.binding_parts.join(".");
                            if !binding.is_empty() {
                                binding.push('.');
                            }
                            binding.push_str(&format!("{name}[0]"));
                            budget.take(&binding, 0)?;
                            let mut group = XfaField::new(&name, binding);
                            group.field_type = XfaFieldType::RadioGroup;
                            let (ox, oy) = offsets.last().copied().unwrap_or((0.0, 0.0));
                            group.x = self
                                .get_attribute(e, "x")
                                .and_then(|v| self.parse_dimension(&v))
                                .map(|x| ox + x);
                            group.y = self
                                .get_attribute(e, "y")
                                .and_then(|v| self.parse_dimension(&v))
                                .map(|y| oy + y);
                            current_group = Some(group);
                        },
                        "textEdit" | "numericEdit" | "dateTimeEdit" | "checkButton"
                        | "choiceList" | "button" | "signature" | "imageEdit" | "barcode" => {
                            if let Some(ref mut field) = current_field {
                                field.field_type = XfaFieldType::from_xfa_name(&local_name);
                                // A list open all the time, or open to several
                                // choices, is a list box, not a drop-down.
                                if local_name == "choiceList"
                                    && matches!(
                                        self.get_attribute(e, "open").as_deref(),
                                        Some("always" | "multiSelect")
                                    )
                                {
                                    field.field_type = XfaFieldType::ListBox;
                                }
                            }
                        },
                        "items" => {
                            in_items = true;
                        },
                        "text" => {
                            // Will capture text content
                        },
                        "caption" => {
                            // Caption element
                        },
                        "toolTip" => {
                            // Tooltip element
                        },
                        _ => {},
                    }

                    // An empty element has no end tag to pop it.
                    if !is_empty {
                        self.context_stack.push(local_name);
                        check_depth(self.context_stack.len())?;
                    }
                },
                Ok(Event::Text(e)) => {
                    let text = e.xml11_content().to_string();

                    if let Some(parent) = self.context_stack.last() {
                        if in_items && (parent == "text" || parent == "integer") {
                            current_option_text = text.clone();
                            current_option_value = text;
                        } else if let Some(ref mut field) = current_field {
                            match parent.as_str() {
                                "caption" | "text" => {
                                    if field.caption.is_none()
                                        && !in_items
                                        && self.context_stack.iter().any(|s| s == "caption")
                                    {
                                        field.caption = Some(text);
                                    }
                                },
                                "toolTip" => {
                                    field.tooltip = Some(text);
                                },
                                "value" => {
                                    if field.default_value.is_none() {
                                        field.default_value = Some(text);
                                    }
                                },
                                _ => {},
                            }
                        }
                    }
                },
                Ok(Event::End(ref e)) => {
                    let local_name = e.local_name().as_ref().to_string();

                    match local_name.as_str() {
                        "subform" => {
                            self.binding_parts.pop();
                            offsets.pop();
                        },
                        "field" => {
                            if let Some(field) = current_field.take() {
                                if let Some(ref mut group) = current_group {
                                    // A button of the group is one of its
                                    // options: its caption, and the on value
                                    // its items give.
                                    let value = field
                                        .options
                                        .first()
                                        .map(|o| o.value.clone())
                                        .unwrap_or_else(|| field.name.clone());
                                    let text =
                                        field.caption.clone().unwrap_or_else(|| value.clone());
                                    if group.width.is_none() {
                                        group.width = field.width;
                                        group.height = field.height;
                                    }
                                    group.options.push(XfaOption { text, value });
                                } else {
                                    self.form.fields.push(field.clone());
                                    if let Some(ref mut page) = current_page {
                                        page.fields.push(field);
                                    }
                                }
                            }
                        },
                        "exclGroup" => {
                            if let Some(group) = current_group.take() {
                                self.form.fields.push(group.clone());
                                if let Some(ref mut page) = current_page {
                                    page.fields.push(group);
                                }
                            }
                        },
                        "items" => {
                            in_items = false;
                        },
                        "text" | "integer" => {
                            if in_items {
                                if let Some(ref mut field) = current_field {
                                    field.options.push(XfaOption {
                                        text: current_option_text.clone(),
                                        value: current_option_value.clone(),
                                    });
                                }
                                current_option_text.clear();
                                current_option_value.clear();
                            }
                        },
                        _ => {},
                    }

                    self.context_stack.pop();
                },
                Ok(Event::Eof) => break,
                Err(e) => {
                    return Err(Error::InvalidPdf(format!("XFA template parse error: {}", e)));
                },
                _ => {},
            }
        }

        // Add the last page if any
        if let Some(page) = current_page {
            if !page.fields.is_empty() {
                self.form.pages.push(page);
            }
        }

        // Every page takes the size its pageArea's medium gives; the Letter
        // default stands only where the template gives none.
        if let Some((w, h)) = medium {
            for page in &mut self.form.pages {
                page.width = w;
                page.height = h;
            }
        }

        Ok(())
    }

    /// Parse the datasets packet.
    fn parse_datasets(&mut self, xml: &str) -> Result<()> {
        let mut reader = Reader::from_str(xml);
        reader.config_mut().trim_text(true);

        let mut path_stack: Vec<String> = Vec::new();
        let mut current_text = String::new();
        // XFA SOM numbers same-named siblings — `row[0]`, `row[1]` — so a
        // repeating section keeps each row; one count map per open element.
        let mut sibling_counts: Vec<HashMap<String, usize>> = vec![HashMap::new()];
        let is_wrapper = |n: &str| n == "xfa" || n == "datasets" || n == "data";
        let mut budget = NameBudget::with_floor(xml.len(), BINDING_BYTES_FLOOR);

        loop {
            match reader.read_event() {
                Ok(Event::Start(ref e)) => {
                    let local_name = e.local_name().as_ref().to_string();

                    // Skip XFA namespace elements
                    if !is_wrapper(&local_name) {
                        let counts = sibling_counts.last_mut().expect("the root count map");
                        let index = counts.entry(local_name.clone()).or_insert(0);
                        path_stack.push(format!("{local_name}[{index}]"));
                        *index += 1;
                        sibling_counts.push(HashMap::new());
                        check_depth(path_stack.len())?;
                    }
                },
                Ok(Event::Empty(ref e)) => {
                    // An empty row holds no value but takes its place in the
                    // numbering of its siblings.
                    let local_name = e.local_name().as_ref().to_string();
                    if !is_wrapper(&local_name) {
                        if let Some(counts) = sibling_counts.last_mut() {
                            *counts.entry(local_name).or_insert(0) += 1;
                        }
                    }
                },
                Ok(Event::Text(e)) => {
                    current_text = e.xml11_content().to_string();
                },
                Ok(Event::End(ref e)) => {
                    let local_name = e.local_name().as_ref().to_string();

                    if !is_wrapper(&local_name) {
                        // Store value if we have text
                        if !current_text.is_empty() && !path_stack.is_empty() {
                            let binding = path_stack.join(".");
                            budget.take(&binding, current_text.len())?;
                            self.form
                                .dataset_values
                                .insert(binding, current_text.clone());
                        }
                        current_text.clear();
                        path_stack.pop();
                        sibling_counts.pop();
                    }
                },
                Ok(Event::Eof) => break,
                Err(e) => {
                    return Err(Error::InvalidPdf(format!("XFA datasets parse error: {}", e)));
                },
                _ => {},
            }
        }

        Ok(())
    }

    /// Apply dataset values to fields.
    fn apply_dataset_values(&mut self) {
        let values = &self.form.dataset_values;
        let by_name = values_by_name(values);
        let pages = self.form.pages.iter_mut().flat_map(|page| &mut page.fields);
        for field in self.form.fields.iter_mut().chain(pages) {
            let value = values.get(&field.binding).or_else(|| {
                let (_, value) = by_name.get(format!("{}[0]", field.name).as_str())?;
                Some(*value)
            });
            if let Some(value) = value {
                field.value = Some(value.clone());
            }
        }
    }

    /// Get an attribute value from an element.
    fn get_attribute<'a>(
        &self,
        e: &'a quick_xml::events::BytesStart<'a>,
        name: &str,
    ) -> Option<String> {
        for attr in e.attributes().flatten() {
            if attr.key.as_ref() == name {
                return Some(attr.value.to_string());
            }
        }
        None
    }

    /// Parse a dimension value (e.g., "72pt", "1in", "2.5cm").
    fn parse_dimension(&self, value: &str) -> Option<f32> {
        let value = value.trim();

        if let Some(stripped) = value.strip_suffix("pt") {
            stripped.parse().ok()
        } else if let Some(stripped) = value.strip_suffix("in") {
            stripped.parse::<f32>().ok().map(|v| v * 72.0)
        } else if let Some(stripped) = value.strip_suffix("cm") {
            stripped.parse::<f32>().ok().map(|v| v * 72.0 / 2.54)
        } else if let Some(stripped) = value.strip_suffix("mm") {
            stripped.parse::<f32>().ok().map(|v| v * 72.0 / 25.4)
        } else {
            // Assume points
            value.parse().ok()
        }
    }
}

/// The byte span of the first element whose local name is `local`, from its
/// start tag to the end of its matching end tag, under any namespace prefix.
fn element_span(xml: &str, local: &str) -> Option<std::ops::Range<usize>> {
    let bytes = xml.as_bytes();
    let mut from = 0;
    while let Some(rel) = xml[from..].find('<') {
        let start = from + rel;
        let name_end = xml[start + 1..]
            .find(|c: char| c.is_whitespace() || matches!(c, '<' | '>' | '/'))
            .map(|n| start + 1 + n)?;
        let qname = &xml[start + 1..name_end];
        let local_of = qname.rsplit(':').next().unwrap_or(qname);
        if local_of == local && !qname.is_empty() && bytes.get(start + 1) != Some(&b'/') {
            let close = format!("</{qname}>");
            let end = xml[name_end..].find(&close)? + name_end + close.len();
            return Some(start..end);
        }
        from = start + 1;
    }
    None
}

/// Check if data appears to be XFA content.
pub fn is_xfa_data(data: &[u8]) -> bool {
    let s = String::from_utf8_lossy(data);
    s.contains("<template") || s.contains("<xfa:") || s.contains("<xdp:xdp")
}

/// The dataset values by the last part of their binding, `name[index]`, for a
/// field whose binding has no exact entry. Each stands with its binding: when
/// several end alike, the smallest binding path wins, a fixed choice. The
/// first one met in the map's hash order was a different one on each run, so
/// two parses of one form could fill the field differently.
fn values_by_name(values: &HashMap<String, String>) -> HashMap<&str, (&str, &String)> {
    let mut by_name: HashMap<&str, (&str, &String)> = HashMap::new();
    #[expect(
        clippy::iter_over_hash_type,
        reason = "the smallest binding is kept, in whatever order they come"
    )]
    for (binding, value) in values {
        // A name may hold dots of its own: `a.b[0]` ends in the parts `b[0]`
        // and, after the element before it, `a.b[0]`.
        let whole = binding.rsplit_once("].");
        for (_, name) in whole.into_iter().chain(binding.rsplit_once('.')) {
            let entry = by_name.entry(name).or_insert((binding, value));
            if binding.as_str() < entry.0 {
                *entry = (binding, value);
            }
        }
    }
    by_name
}

#[cfg(test)]
#[path = "_tests/parser__tests.rs"]
mod tests;
