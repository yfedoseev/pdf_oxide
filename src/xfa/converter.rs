//! XFA to AcroForm converter.
//!
//! Converts parsed XFA form data to AcroForm structure that can be used
//! with standard PDF form processing.

use super::parser::{XfaField, XfaFieldType, XfaForm};
use crate::error::Result;
use crate::geometry::Rect;
use crate::writer::form_fields::{
    CheckboxWidget, ChoiceOption, ComboBoxWidget, FormFieldWidget, ListBoxWidget, PushButtonWidget,
    RadioButtonGroup, TextFieldWidget,
};

/// The space between two buttons of a group.
const BUTTON_SPACING: f32 = 4.0;

/// Options for XFA to AcroForm conversion.
#[derive(Debug, Clone)]
pub struct XfaConversionOptions {
    /// Page width for layout (default: 612 = Letter)
    pub page_width: f32,
    /// Page height for layout (default: 792 = Letter)
    pub page_height: f32,
    /// Left margin
    pub margin_left: f32,
    /// Right margin
    pub margin_right: f32,
    /// Top margin
    pub margin_top: f32,
    /// Bottom margin
    pub margin_bottom: f32,
    /// Vertical spacing between fields
    pub field_spacing: f32,
    /// Default field width
    pub default_field_width: f32,
    /// Default field height
    pub default_field_height: f32,
    /// Font size for text fields
    pub font_size: f32,
    /// Include field captions as separate text
    pub include_captions: bool,
}

impl Default for XfaConversionOptions {
    fn default() -> Self {
        Self {
            page_width: 612.0,
            page_height: 792.0,
            margin_left: 72.0,
            margin_right: 72.0,
            margin_top: 72.0,
            margin_bottom: 72.0,
            field_spacing: 24.0,
            default_field_width: 200.0,
            default_field_height: 20.0,
            font_size: 12.0,
            include_captions: true,
        }
    }
}

/// Converted AcroForm field.
#[derive(Debug, Clone)]
pub enum ConvertedField {
    /// Text field
    Text(TextFieldWidget),
    /// Checkbox
    Checkbox(CheckboxWidget),
    /// Radio button group
    RadioGroup(RadioButtonGroup),
    /// Combo box (dropdown)
    ComboBox(ComboBoxWidget),
    /// List box
    ListBox(ListBoxWidget),
    /// Push button
    Button(PushButtonWidget),
}

impl ConvertedField {
    /// Get the field name.
    pub fn name(&self) -> &str {
        match self {
            ConvertedField::Text(f) => f.field_name(),
            ConvertedField::Checkbox(f) => f.field_name(),
            ConvertedField::RadioGroup(f) => f.name(),
            ConvertedField::ComboBox(f) => f.field_name(),
            ConvertedField::ListBox(f) => f.field_name(),
            ConvertedField::Button(f) => f.field_name(),
        }
    }

    /// Get the field rectangle.
    pub fn rect(&self) -> Rect {
        match self {
            ConvertedField::Text(f) => f.rect(),
            ConvertedField::Checkbox(f) => f.rect(),
            ConvertedField::RadioGroup(f) => {
                // Return first button's rect
                if let Some(btn) = f.buttons().first() {
                    btn.rect()
                } else {
                    Rect::new(0.0, 0.0, 0.0, 0.0)
                }
            },
            ConvertedField::ComboBox(f) => f.rect(),
            ConvertedField::ListBox(f) => f.rect(),
            ConvertedField::Button(f) => f.rect(),
        }
    }
}

/// A page with converted fields and optional captions.
#[derive(Debug, Clone)]
pub struct ConvertedPage {
    /// Page index
    pub index: usize,
    /// Page width
    pub width: f32,
    /// Page height
    pub height: f32,
    /// Converted fields
    pub fields: Vec<ConvertedField>,
    /// Caption text (position, text)
    pub captions: Vec<(Rect, String)>,
}

/// Result of XFA conversion.
#[derive(Debug, Clone)]
pub struct XfaConversionResult {
    /// Converted pages
    pub pages: Vec<ConvertedPage>,
    /// Total number of fields converted
    pub field_count: usize,
    /// Fields that couldn't be converted (name, reason)
    pub skipped_fields: Vec<(String, String)>,
}

/// XFA to AcroForm converter.
pub struct XfaConverter {
    options: XfaConversionOptions,
}

impl Default for XfaConverter {
    fn default() -> Self {
        Self::new()
    }
}

impl XfaConverter {
    /// Create a new converter with default options.
    pub fn new() -> Self {
        Self {
            options: XfaConversionOptions::default(),
        }
    }

    /// Create a converter with custom options.
    pub fn with_options(options: XfaConversionOptions) -> Self {
        Self { options }
    }

    /// Convert an XFA form to AcroForm structure.
    pub fn convert(&self, form: &XfaForm) -> Result<XfaConversionResult> {
        let mut result = XfaConversionResult {
            pages: Vec::new(),
            field_count: 0,
            skipped_fields: Vec::new(),
        };

        if form.pages.is_empty() {
            // No pages defined: all fields are laid out from one page on.
            let size = (self.options.page_width, self.options.page_height);
            self.convert_page(&form.fields, size, &mut result);
        }
        for page in &form.pages {
            let width = if page.width > 0.0 {
                page.width
            } else {
                self.options.page_width
            };
            let height = if page.height > 0.0 {
                page.height
            } else {
                self.options.page_height
            };
            self.convert_page(&page.fields, (width, height), &mut result);
        }
        result.field_count = result.pages.iter().map(|page| page.fields.len()).sum();

        Ok(result)
    }

    /// Add `fields` to `result` on a page of its own. A field without a `y`
    /// stands below the one before it, on a further page where no room is left.
    fn convert_page(
        &self,
        fields: &[XfaField],
        (width, height): (f32, f32),
        result: &mut XfaConversionResult,
    ) {
        let blank = |index| ConvertedPage {
            index,
            width,
            height,
            fields: Vec::new(),
            captions: Vec::new(),
        };
        let first = result.pages.len();
        result.pages.push(blank(first));
        let top = height - self.options.margin_top;
        // Where the next field without a `y` has its top edge.
        let mut free = top;

        for field in fields {
            let x = field.x.unwrap_or(self.options.margin_left);
            let w = field.width.unwrap_or(self.options.default_field_width);
            let h = field.height.unwrap_or(self.options.default_field_height);
            let caption = field.caption.as_ref();
            let caption = caption.filter(|_| self.options.include_captions);
            let (page, y) = if let Some(from_top) = field.y {
                // XFA measures `y` down from the top of the page to the field's
                // top edge; PDF measures up from the bottom to its bottom edge.
                (first, height - from_top - h)
            } else {
                // The buttons of a group stand below its first one.
                let more_buttons = match field.field_type {
                    XfaFieldType::RadioGroup => field.options.len().saturating_sub(1),
                    _ => 0,
                };
                let below = more_buttons as f32 * (h + BUTTON_SPACING);
                if free - h - below < self.options.margin_bottom && free < top {
                    result.pages.push(blank(result.pages.len()));
                    free = top;
                }
                let y = free - h;
                free = y - below - self.options.field_spacing;
                if caption.is_some() {
                    free -= self.options.font_size + 4.0;
                }
                (result.pages.len() - 1, y)
            };

            let page = &mut result.pages[page];
            if let Some(caption) = caption {
                // Above the field.
                let above = Rect::new(x, y + h + 2.0, w, self.options.font_size + 2.0);
                page.captions.push((above, caption.clone()));
            }
            match self.convert_field(field, Rect::new(x, y, w, h)) {
                Ok(converted) => page.fields.push(converted),
                Err(reason) => result.skipped_fields.push((field.name.clone(), reason)),
            }
        }
    }

    /// Convert a single XFA field to an AcroForm field.
    fn convert_field(
        &self,
        field: &XfaField,
        rect: Rect,
    ) -> std::result::Result<ConvertedField, String> {
        let name = &field.name;
        // A field that the data leaves empty does not take its default.
        let value = field.value.as_deref().or(field.default_value.as_deref());
        let value = value.filter(|value| !value.is_empty());

        match field.field_type {
            XfaFieldType::Text | XfaFieldType::Numeric | XfaFieldType::DateTime => {
                let mut widget = TextFieldWidget::new(name.clone(), rect);

                if let Some(v) = value {
                    widget = widget.with_value(v);
                }

                if let Some(ref tooltip) = field.tooltip {
                    widget = widget.with_tooltip(tooltip);
                }

                if let Some(max_len) = field.max_length {
                    widget = widget.with_max_length(max_len);
                }

                if field.readonly {
                    widget = widget.read_only();
                }

                if field.required {
                    widget = widget.required();
                }

                Ok(ConvertedField::Text(widget))
            },

            XfaFieldType::Checkbox => {
                let mut widget = CheckboxWidget::new(name.clone(), rect);

                // Check if it's checked
                let is_checked = value
                    .map(|v| {
                        v == "1" || v.eq_ignore_ascii_case("yes") || v.eq_ignore_ascii_case("true")
                    })
                    .unwrap_or(false);

                if is_checked {
                    widget = widget.checked();
                }

                if let Some(ref tooltip) = field.tooltip {
                    widget = widget.with_tooltip(tooltip);
                }

                Ok(ConvertedField::Checkbox(widget))
            },

            XfaFieldType::RadioGroup => {
                let mut group = RadioButtonGroup::new(name.clone());

                // Create radio buttons from options
                for (idx, option) in field.options.iter().enumerate() {
                    let btn_rect = Rect::new(
                        rect.x,
                        rect.y - (idx as f32 * (rect.height + BUTTON_SPACING)),
                        rect.width,
                        rect.height,
                    );

                    group = group.add_button(&option.value, btn_rect, &option.text);
                }

                // Set selection if a value matches
                if let Some(v) = value {
                    group = group.selected(v);
                }

                Ok(ConvertedField::RadioGroup(group))
            },

            XfaFieldType::DropDown => {
                let options: Vec<ChoiceOption> = field
                    .options
                    .iter()
                    .map(|o| ChoiceOption::new_with_export(&o.text, &o.value))
                    .collect();

                let mut widget =
                    ComboBoxWidget::new(name.clone(), rect).with_choice_options(options);

                if let Some(v) = value {
                    widget = widget.with_value(v);
                }

                if let Some(ref tooltip) = field.tooltip {
                    widget = widget.with_tooltip(tooltip);
                }

                Ok(ConvertedField::ComboBox(widget))
            },

            XfaFieldType::ListBox => {
                let options: Vec<ChoiceOption> = field
                    .options
                    .iter()
                    .map(|o| ChoiceOption::new_with_export(&o.text, &o.value))
                    .collect();

                let mut widget =
                    ListBoxWidget::new(name.clone(), rect).with_choice_options(options);

                if let Some(v) = value {
                    widget = widget.with_value(v);
                }

                if let Some(ref tooltip) = field.tooltip {
                    widget = widget.with_tooltip(tooltip);
                }

                Ok(ConvertedField::ListBox(widget))
            },

            XfaFieldType::Button => {
                let label = field.caption.as_deref().unwrap_or(name);
                let widget = PushButtonWidget::new(name.clone(), rect).with_caption(label);

                Ok(ConvertedField::Button(widget))
            },

            XfaFieldType::Signature => {
                // Convert signature to a text field with special handling
                // (Full signature support would require digital signature infrastructure)
                let widget = TextFieldWidget::new(name.clone(), rect).read_only();

                Ok(ConvertedField::Text(widget))
            },

            XfaFieldType::Image | XfaFieldType::Barcode => {
                // These can't be directly converted to AcroForm
                Err(format!("Field type {:?} cannot be converted to AcroForm", field.field_type))
            },

            XfaFieldType::Unknown(ref typ) => {
                // Try to create a text field as fallback
                let widget = TextFieldWidget::new(name.clone(), rect);
                if let Some(val) = value {
                    Ok(ConvertedField::Text(widget.with_value(val)))
                } else {
                    Err(format!("Unknown field type: {}", typ))
                }
            },
        }
    }
}

#[cfg(test)]
#[path = "_tests/converter__tests.rs"]
mod tests;
