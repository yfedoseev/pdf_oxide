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
use quick_xml::events::{BytesRef, Event};
use quick_xml::{Reader, XmlVersion};
use std::collections::{HashMap, HashSet};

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

/// The most bytes the packets of a form may have together, decoded. A form with its
/// pictures is a few megabytes; the packets are held several times over while they are
/// read, and a few hundred bytes of a file may decode to gigabytes of them.
pub(super) const MAX_PACKET_BYTES: usize = 64 * 1024 * 1024;

/// What the fields and choices of a form may take, as they are read and as they are
/// converted: about 65,000 fields, or 260,000 choices. Each may be written in eight bytes.
const MAX_FORM_BYTES: usize = 256 * 1024 * 1024;
const BYTES_OF_A_FIELD: usize = 4096;
const BYTES_OF_A_CHOICE: usize = 1024;

/// Refuses a form whose packets have `bytes` in all, if these are too many.
pub(super) fn check_packet_bytes(bytes: usize) -> Result<()> {
    if bytes > MAX_PACKET_BYTES {
        return Err(Error::InvalidPdf(format!(
            "the packets of the XFA form have more than {} MB",
            MAX_PACKET_BYTES / (1024 * 1024)
        )));
    }
    Ok(())
}

fn take_of_form(room: &mut usize, bytes: usize) -> Result<()> {
    *room = room
        .checked_sub(bytes)
        .ok_or_else(|| Error::InvalidPdf("the XFA form has too many fields and choices".into()))?;
    Ok(())
}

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
    /// Current value from datasets. It is empty where the data has the field
    /// without a value, and `None` where the data does not have it.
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
    /// The bindings of the data that are there without a value. The default of
    /// a field does not stand for one of them.
    emptied: HashSet<String>,
    /// How many bytes the fields and choices of the form may still take, those of all its
    /// packets together.
    room: usize,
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
            emptied: HashSet::new(),
            room: MAX_FORM_BYTES,
        }
    }

    /// Takes back all that a form parsed before has left, one that failed above all.
    fn forget_last_form(&mut self) {
        *self = Self::new();
    }

    /// Parse XFA data from raw bytes.
    ///
    /// The XFA data may be a single XML stream or an array of packets.
    pub fn parse(&mut self, xfa_data: &[u8]) -> Result<XfaForm> {
        self.forget_last_form();
        // Try to parse as XML
        let xml_str = String::from_utf8_lossy(xfa_data);
        // A byte that is no UTF-8 stands as three.
        check_packet_bytes(xml_str.len())?;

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
        self.form.template_xml = Some(xml_str.into_owned());

        // Apply dataset values to fields
        self.apply_dataset_values()?;

        Ok(std::mem::take(&mut self.form))
    }

    /// Parse XFA packets from a PDF XFA array.
    ///
    /// XFA in PDFs can be an array: [name1, stream1, name2, stream2, ...]
    pub fn parse_packets(&mut self, packets: &[(String, Vec<u8>)]) -> Result<XfaForm> {
        self.forget_last_form();
        let mut read = 0;
        for (name, data) in packets {
            let xml_str = String::from_utf8_lossy(data);
            read += xml_str.len();
            check_packet_bytes(read)?;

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
        self.apply_dataset_values()?;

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
        // `<field/>` is `<field></field>`: it opens and closes what it names.
        reader.config_mut().expand_empty_elements = true;

        let mut current_field: Option<XfaField> = None;
        let mut current_page: Option<XfaPage> = None;
        // The open subforms, innermost last.
        let mut subforms: Vec<OpenSubform> = Vec::new();
        // The page size a pageArea's `medium` gives.
        let mut medium: Option<(f32, f32)> = None;
        let mut items: Option<OpenItems> = None;
        // An open exclGroup: one radio-group field whose options are the
        // check buttons inside it (XFA §2.9).
        let mut current_group: Option<XfaField> = None;
        // The text since the last tag: a reference or a CDATA section in it is
        // an event of its own.
        let mut text = String::new();
        let mut budget = NameBudget::with_floor(xml.len(), BINDING_BYTES_FLOOR);

        loop {
            match reader.read_event() {
                Ok(Event::Start(ref e)) => {
                    self.take_template_text(&mut text, &mut items, &mut current_field);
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
                            let (px, py) = offset_of(&subforms);
                            let x = self
                                .get_attribute(e, "x")
                                .and_then(|v| self.parse_dimension(&v))
                                .unwrap_or(0.0);
                            let y = self
                                .get_attribute(e, "y")
                                .and_then(|v| self.parse_dimension(&v))
                                .unwrap_or(0.0);
                            let name = self.get_attribute(e, "name");
                            // Each page is a subform with the word in its name.
                            // One inside a page, such as `PageHeader`, is a part
                            // of it.
                            let is_page = name.as_ref().is_some_and(|name| name.contains("Page"))
                                && !subforms.iter().any(|open| open.is_page);
                            // The outermost one holds the whole form. Unless it
                            // is numbered as a page is, the pages are in it.
                            let is_form = subforms.is_empty()
                                && !name.as_deref().is_some_and(is_numbered_page);
                            subforms.push(OpenSubform {
                                offset: (px + x, py + y),
                                is_named: name.is_some(),
                                is_page: is_page && !is_form,
                            });
                            if let Some(name) = name {
                                self.binding_parts.push(format!("{}[0]", name));
                                if is_page || current_page.is_none() {
                                    self.add_page(current_page.replace(XfaPage {
                                        name,
                                        ..Default::default()
                                    }));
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
                            take_of_form(&mut self.room, BYTES_OF_A_FIELD)?;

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
                            let (ox, oy) = offset_of(&subforms);
                            if let Some(x) = self.get_attribute(e, "x") {
                                field.x = self.parse_dimension(&x).map(|x| ox + x);
                            }
                            if let Some(y) = self.get_attribute(e, "y") {
                                field.y = self.parse_dimension(&y).map(|y| oy + y);
                            }

                            current_field = Some(field);
                        },
                        "exclGroup" => {
                            let name = self.get_attribute(e, "name").unwrap_or_default();
                            let mut binding = self.binding_parts.join(".");
                            if !binding.is_empty() {
                                binding.push('.');
                            }
                            binding.push_str(&format!("{name}[0]"));
                            budget.take(&binding, 0)?;
                            take_of_form(&mut self.room, BYTES_OF_A_FIELD)?;
                            let mut group = XfaField::new(&name, binding);
                            group.field_type = XfaFieldType::RadioGroup;
                            let (ox, oy) = offset_of(&subforms);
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
                            items = Some(OpenItems {
                                are_values: self.get_attribute(e, "save").as_deref() == Some("1"),
                                count: 0,
                                item: String::new(),
                            });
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

                    self.context_stack.push(local_name);
                    check_depth(self.context_stack.len())?;
                },
                Ok(Event::Text(e)) => text.push_str(&e.xml11_content()),
                Ok(Event::CData(e)) => text.push_str(&e.xml11_content()),
                Ok(Event::GeneralRef(e)) => push_reference(&e, &mut text),
                Ok(Event::End(ref e)) => {
                    self.take_template_text(&mut text, &mut items, &mut current_field);
                    let local_name = e.local_name().as_ref().to_string();

                    match local_name.as_str() {
                        "subform" => {
                            if subforms.pop().is_some_and(|closed| closed.is_named) {
                                self.binding_parts.pop();
                            }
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
                            items = None;
                        },
                        value if is_typed_value(value) => {
                            if let (Some(items), Some(field)) = (&mut items, &mut current_field) {
                                take_of_form(&mut self.room, BYTES_OF_A_CHOICE)?;
                                items.add_to(&mut field.options);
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
        self.add_page(current_page);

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

    /// Add `page` to the form, if there is a field on it.
    fn add_page(&mut self, page: Option<XfaPage>) {
        self.form
            .pages
            .extend(page.filter(|page| !page.fields.is_empty()));
    }

    /// Take the text that ends at a tag of the template, as the innermost open
    /// element means it.
    fn take_template_text(
        &self,
        text: &mut String,
        items: &mut Option<OpenItems>,
        field: &mut Option<XfaField>,
    ) {
        let text = std::mem::take(text);
        let text = text.trim();
        let Some(parent) = self.context_stack.last().filter(|_| !text.is_empty()) else {
            return;
        };
        let is_in = |name: &str| self.context_stack.iter().any(|open| open == name);
        match (parent.as_str(), items, field) {
            (value, Some(items), _) if is_typed_value(value) => items.item = text.to_string(),
            ("caption" | "text", None, Some(field)) if is_in("caption") => {
                field.caption.get_or_insert_with(|| text.to_string());
            },
            ("toolTip", _, Some(field)) => field.tooltip = Some(text.to_string()),
            // The default stands in an element that tells its type, such as
            // `<value><text>`. A caption has a `value` of its own.
            (value, None, Some(field))
                if (value == "value" || is_typed_value(value))
                    && is_in("value")
                    && !is_in("caption") =>
            {
                field.default_value.get_or_insert_with(|| text.to_string());
            },
            _ => {},
        }
    }

    /// Parse the datasets packet.
    fn parse_datasets(&mut self, xml: &str) -> Result<()> {
        let mut reader = Reader::from_str(xml);

        let mut path_stack: Vec<String> = Vec::new();
        // The text of each open element so far.
        let mut texts: Vec<String> = Vec::new();
        // XFA SOM numbers same-named siblings — `row[0]`, `row[1]` — so a
        // repeating section keeps each row; one count map per open element.
        let mut sibling_counts: Vec<HashMap<String, usize>> = vec![HashMap::new()];
        // `datasets` and its `data` are around the data. Within that `data` an
        // element of any name holds a value.
        let is_wrapper = |name: &str, depth: usize, in_data: bool| {
            depth == 0 && !in_data && matches!(name, "xfa" | "datasets" | "data")
        };
        let mut in_data = false;
        let mut budget = NameBudget::with_floor(xml.len(), BINDING_BYTES_FLOOR);

        loop {
            match reader.read_event() {
                Ok(Event::Start(ref e)) => {
                    let local_name = e.local_name().as_ref().to_string();

                    if is_wrapper(&local_name, path_stack.len(), in_data) {
                        in_data = local_name == "data";
                    } else {
                        let counts = sibling_counts.last_mut().expect("the root count map");
                        let index = counts.entry(local_name.clone()).or_insert(0);
                        path_stack.push(format!("{local_name}[{index}]"));
                        *index += 1;
                        sibling_counts.push(HashMap::new());
                        texts.push(String::new());
                        check_depth(path_stack.len())?;
                    }
                },
                Ok(Event::Empty(ref e)) => {
                    // An empty row holds no value but takes its place in the
                    // numbering of its siblings.
                    let local_name = e.local_name().as_ref().to_string();
                    if !is_wrapper(&local_name, path_stack.len(), in_data) {
                        if let Some(counts) = sibling_counts.last_mut() {
                            let index = counts.entry(local_name.clone()).or_insert(0);
                            path_stack.push(format!("{local_name}[{index}]"));
                            *index += 1;
                            let binding = path_stack.join(".");
                            path_stack.pop();
                            budget.take(&binding, 0)?;
                            self.emptied.insert(binding);
                        }
                    }
                },
                Ok(Event::Text(e)) => {
                    if let Some(text) = texts.last_mut() {
                        text.push_str(&e.xml11_content());
                    }
                },
                Ok(Event::CData(e)) => {
                    if let Some(text) = texts.last_mut() {
                        text.push_str(&e.xml11_content());
                    }
                },
                Ok(Event::GeneralRef(e)) => {
                    if let Some(text) = texts.last_mut() {
                        push_reference(&e, text);
                    }
                },
                Ok(Event::End(_)) => {
                    if path_stack.is_empty() {
                        in_data = false;
                        continue;
                    }
                    let text = texts.pop().unwrap_or_default();
                    let text = text.trim();
                    let holds_elements = sibling_counts
                        .pop()
                        .is_some_and(|counts| !counts.is_empty());
                    if !text.is_empty() || !holds_elements {
                        let binding = path_stack.join(".");
                        budget.take(&binding, text.len())?;
                        if text.is_empty() {
                            self.emptied.insert(binding);
                        } else {
                            self.emptied.remove(&binding);
                            self.form.dataset_values.insert(binding, text.to_string());
                        }
                    }
                    path_stack.pop();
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
    ///
    /// Every field gets a copy of its value, and many fields may take one, so the
    /// copies are bounded as the names are.
    fn apply_dataset_values(&mut self) -> Result<()> {
        let values = &self.form.dataset_values;
        let read = values.values().map(String::len).sum();
        let mut budget = NameBudget::with_floor(read, BINDING_BYTES_FLOOR);
        let by_name = values_by_name(values);
        let pages = self.form.pages.iter_mut().flat_map(|page| &mut page.fields);
        for field in self.form.fields.iter_mut().chain(pages) {
            if self.emptied.contains(&field.binding) {
                field.value = Some(String::new());
                continue;
            }
            let value = values.get(&field.binding).or_else(|| {
                let (_, value) = by_name.get(format!("{}[0]", field.name).as_str())?;
                Some(*value)
            });
            if let Some(value) = value {
                budget.take("", value.len())?;
                field.value = Some(value.clone());
            }
        }
        Ok(())
    }

    /// Get an attribute value from an element.
    fn get_attribute<'a>(
        &self,
        e: &'a quick_xml::events::BytesStart<'a>,
        name: &str,
    ) -> Option<String> {
        // Without the check that no name is repeated, which compares each name
        // with all before it.
        for attr in e.attributes().with_checks(false).flatten() {
            if attr.key.as_ref() == name {
                // One with a reference that stands for nothing is read as it
                // is written.
                let value = attr.normalized_value(XmlVersion::Implicit1_0);
                return Some(value.unwrap_or_else(|_| attr.value.clone()).into_owned());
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

/// An open `subform` of the template.
struct OpenSubform {
    /// Its offset from the page. A field's x/y are relative to the subform that
    /// holds it (XFA §2.6).
    offset: (f32, f32),
    /// Only a subform with a name is a part of a binding.
    is_named: bool,
    /// Whether it is a page, so that no other one begins in it.
    is_page: bool,
}

/// Whether `name` is that of a page with a number, such as `Page1`.
fn is_numbered_page(name: &str) -> bool {
    let number = name.rsplit_once("Page").map_or("", |(_, number)| number);
    !number.is_empty() && number.bytes().all(|digit| digit.is_ascii_digit())
}

/// Whether `element` holds one value, of the type it is named after (XFA
/// `value` and `items`).
fn is_typed_value(element: &str) -> bool {
    matches!(
        element,
        "text" | "integer" | "decimal" | "float" | "boolean" | "date" | "time" | "dateTime"
    )
}

/// The offset from the page of the innermost of `subforms`.
fn offset_of(subforms: &[OpenSubform]) -> (f32, f32) {
    subforms.last().map_or((0.0, 0.0), |open| open.offset)
}

/// An open `items` list of a choice. A field has one for what is shown, and it
/// can have another, with `save="1"`, for the values these stand for.
struct OpenItems {
    are_values: bool,
    /// How many of its items are read.
    count: usize,
    /// The item that is read.
    item: String,
}

impl OpenItems {
    /// Add the item that is read to `options`, where the other list may have
    /// the option already.
    fn add_to(&mut self, options: &mut Vec<XfaOption>) {
        let item = std::mem::take(&mut self.item);
        match options.get_mut(self.count) {
            Some(option) if self.are_values => option.value = item,
            Some(option) => option.text = item,
            None => options.push(XfaOption {
                text: item.clone(),
                value: item,
            }),
        }
        self.count += 1;
    }
}

/// Add what `reference`, such as `&amp;` or `&#65;`, stands for to `text`. The
/// reader hands the references in a text over apart from it. An entity that XML
/// does not define is added as it is written.
fn push_reference(reference: &BytesRef, text: &mut String) {
    if let Ok(Some(character)) = reference.resolve_char_ref() {
        text.push(character);
    } else if let Some(entity) = quick_xml::escape::resolve_predefined_entity(reference.as_ref()) {
        text.push_str(entity);
    } else {
        text.push('&');
        text.push_str(reference.as_ref());
        text.push(';');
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
