//! Form field appearance stream generation.
//!
//! Generates visual appearance streams for interactive form fields.
//! These streams define how fields appear when printed or displayed.
//!
//! Note: When `NeedAppearances` is set in the AcroForm dictionary,
//! PDF viewers will regenerate appearances. This module provides
//! fallback appearances for compatibility.

use crate::geometry::Rect;

/// Generator for form field appearance streams.
///
/// Creates PDF content streams that define the visual appearance of form fields.
#[derive(Debug, Clone, Default)]
pub struct FormAppearanceGenerator {
    /// Border width
    border_width: f32,
    /// Border color (RGB)
    border_color: Option<(f32, f32, f32)>,
    /// Background color (RGB)
    background_color: Option<(f32, f32, f32)>,
}

impl FormAppearanceGenerator {
    /// Create a new appearance generator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set border style.
    pub fn with_border(mut self, width: f32, r: f32, g: f32, b: f32) -> Self {
        self.border_width = width;
        self.border_color = Some((r, g, b));
        self
    }

    /// Set background color.
    pub fn with_background(mut self, r: f32, g: f32, b: f32) -> Self {
        self.background_color = Some((r, g, b));
        self
    }

    /// Generate appearance stream for a text field.
    ///
    /// # Arguments
    ///
    /// * `rect` - Field bounding rectangle
    /// * `text` - Current text value
    /// * `font_name` - Font resource name (e.g., "/Helv")
    /// * `font_size` - Font size in points
    /// * `text_color` - RGB color (0.0-1.0)
    pub fn text_field_appearance(
        &self,
        rect: Rect,
        text: &str,
        font_name: &str,
        font_size: f32,
        text_color: (f32, f32, f32),
    ) -> String {
        let mut stream = String::new();

        let width = rect.width;
        let height = rect.height;

        // Background
        if let Some((r, g, b)) = self.background_color {
            stream.push_str(&format!("{} {} {} rg\n", r, g, b));
            stream.push_str(&format!("0 0 {} {} re f\n", width, height));
        }

        // Border
        if let Some((r, g, b)) = self.border_color {
            if self.border_width > 0.0 {
                stream.push_str(&format!("{} {} {} RG\n", r, g, b));
                stream.push_str(&format!("{} w\n", self.border_width));
                let half = self.border_width / 2.0;
                stream.push_str(&format!(
                    "{} {} {} {} re S\n",
                    half,
                    half,
                    width - self.border_width,
                    height - self.border_width
                ));
            }
        }

        // Text
        if !text.is_empty() {
            let (r, g, b) = text_color;
            let padding = 2.0;
            let y_pos = (height - font_size) / 2.0; // Center vertically

            stream.push_str("BT\n");
            stream.push_str(&format!("{} {} {} rg\n", r, g, b));
            stream.push_str(&format!("{} {} Tf\n", font_name, font_size));
            stream.push_str(&format!("{} {} Td\n", padding, y_pos));
            stream.push_str(&format!("({}) Tj\n", escape_pdf_string(text)));
            stream.push_str("ET\n");
        }

        stream
    }

    /// Generate the appearance stream of a variable-text field (ISO
    /// 32000-1:2008 §12.7.3.3, §12.7.4.3).
    ///
    /// The text is enclosed in `/Tx BMC … EMC` and clipped to the field
    /// interior, set in `font_name` at `font_size` with the /DA colour
    /// operator, and laid out as `layout` says: aligned by `/Q`, one
    /// character per cell for a comb field, broken into lines and wrapped
    /// for a multiline one, and masked for a password field. `advance`
    /// gives a character's width in glyph space (thousandths of an em).
    pub fn variable_text_appearance(
        &self,
        rect: Rect,
        text: &str,
        font_name: &str,
        font_size: f32,
        layout: &VariableText<'_>,
        advance: &dyn Fn(char) -> f32,
    ) -> String {
        // Written as WinAnsi literal strings, the encoding of the standard
        // fonts these callers name; every character has a byte there.
        let winansi = |s: &str| Some(format!("({})", escape_pdf_string(s)));
        self.variable_text_appearance_with(
            rect, text, font_name, font_size, layout, advance, &winansi,
        )
        .unwrap_or_default()
    }

    /// [`Self::variable_text_appearance`] with the text written by `show`:
    /// the string operand of `Tj` (`(…)` or `<…>`) holding a run of
    /// characters in the codes of the font `font_name` names (§9.4.3: a
    /// string's bytes are character codes of the current font). `None` when
    /// `show` cannot write a run the field shows: the font has no code for
    /// one of its characters.
    pub fn variable_text_appearance_with(
        &self,
        rect: Rect,
        text: &str,
        font_name: &str,
        font_size: f32,
        layout: &VariableText<'_>,
        advance: &dyn Fn(char) -> f32,
        show: &dyn Fn(&str) -> Option<String>,
    ) -> Option<String> {
        const PADDING: f32 = 2.0;
        let (width, height) = (rect.width, rect.height);
        let mut stream =
            self.text_field_appearance(rect, "", font_name, font_size, (0.0, 0.0, 0.0));
        // §12.7.4.3: a password field's value "shall not be displayed in
        // readable form".
        let shown: String = if layout.password {
            "*".repeat(text.chars().count())
        } else {
            text.to_string()
        };
        let measure = |s: &str| s.chars().map(advance).sum::<f32>() * font_size / 1000.0;
        let x_for = |line_width: f32| match layout.quadding {
            1 => (width - line_width) / 2.0,
            2 => width - PADDING - line_width,
            _ => PADDING,
        };

        stream.push_str("/Tx BMC\nq\n");
        stream.push_str(&format!(
            "{} {} {} {} re W n\n",
            PADDING / 2.0,
            PADDING / 2.0,
            (width - PADDING).max(0.0),
            (height - PADDING).max(0.0)
        ));
        stream.push_str("BT\n");
        stream.push_str(&format!("{font_name} {font_size} Tf\n"));
        stream.push_str(if layout.color_op.is_empty() {
            "0 g"
        } else {
            layout.color_op
        });
        stream.push('\n');
        if layout.multiline {
            let leading = font_size * 1.15;
            let mut y = height - PADDING - font_size * 0.8;
            for line in wrap_lines(&shown, width - 2.0 * PADDING, &measure) {
                let x = x_for(measure(&line));
                stream.push_str(&format!("1 0 0 1 {x} {y} Tm {} Tj\n", show(&line)?));
                y -= leading;
            }
        } else if let Some(cells) = layout.comb.filter(|&c| c > 0) {
            let cell = width / cells as f32;
            let y = (height - font_size) / 2.0;
            for (i, c) in shown.chars().take(cells as usize).enumerate() {
                let s = c.to_string();
                let x = i as f32 * cell + (cell - measure(&s)) / 2.0;
                stream.push_str(&format!("1 0 0 1 {x} {y} Tm {} Tj\n", show(&s)?));
            }
        } else if !shown.is_empty() {
            let y = (height - font_size) / 2.0;
            stream.push_str(&format!("{} {y} Td\n", x_for(measure(&shown))));
            stream.push_str(&format!("{} Tj\n", show(&shown)?));
        }
        stream.push_str("ET\nQ\nEMC\n");
        Some(stream)
    }

    /// Generate appearance stream for a checkbox (checked state).
    ///
    /// # Arguments
    ///
    /// * `rect` - Field bounding rectangle
    /// * `check_color` - RGB color for the checkmark
    pub fn checkbox_on_appearance(&self, rect: Rect, check_color: (f32, f32, f32)) -> String {
        let mut stream = String::new();

        let width = rect.width;
        let height = rect.height;

        // Background
        if let Some((r, g, b)) = self.background_color {
            stream.push_str(&format!("{} {} {} rg\n", r, g, b));
            stream.push_str(&format!("0 0 {} {} re f\n", width, height));
        }

        // Border
        if let Some((r, g, b)) = self.border_color {
            if self.border_width > 0.0 {
                stream.push_str(&format!("{} {} {} RG\n", r, g, b));
                stream.push_str(&format!("{} w\n", self.border_width));
                let half = self.border_width / 2.0;
                stream.push_str(&format!(
                    "{} {} {} {} re S\n",
                    half,
                    half,
                    width - self.border_width,
                    height - self.border_width
                ));
            }
        }

        // Checkmark
        let (r, g, b) = check_color;
        let margin = width * 0.2;
        stream.push_str(&format!("{} {} {} RG\n", r, g, b));
        stream.push_str(&format!("{} w\n", width * 0.1));
        stream.push_str(&format!(
            "{} {} m {} {} l {} {} l S\n",
            margin,
            height * 0.5, // Start left middle
            width * 0.4,
            margin, // Bottom center
            width - margin,
            height - margin // Top right
        ));

        stream
    }

    /// Generate appearance stream for a checkbox (unchecked state).
    pub fn checkbox_off_appearance(&self, rect: Rect) -> String {
        let mut stream = String::new();

        let width = rect.width;
        let height = rect.height;

        // Background
        if let Some((r, g, b)) = self.background_color {
            stream.push_str(&format!("{} {} {} rg\n", r, g, b));
            stream.push_str(&format!("0 0 {} {} re f\n", width, height));
        }

        // Border
        if let Some((r, g, b)) = self.border_color {
            if self.border_width > 0.0 {
                stream.push_str(&format!("{} {} {} RG\n", r, g, b));
                stream.push_str(&format!("{} w\n", self.border_width));
                let half = self.border_width / 2.0;
                stream.push_str(&format!(
                    "{} {} {} {} re S\n",
                    half,
                    half,
                    width - self.border_width,
                    height - self.border_width
                ));
            }
        }

        stream
    }

    /// Generate appearance stream for a radio button (selected state).
    ///
    /// # Arguments
    ///
    /// * `rect` - Field bounding rectangle
    /// * `indicator_color` - RGB color for the filled circle
    pub fn radio_on_appearance(&self, rect: Rect, indicator_color: (f32, f32, f32)) -> String {
        let mut stream = String::new();

        let width = rect.width;
        let height = rect.height;
        let cx = width / 2.0;
        let cy = height / 2.0;
        let radius = (width.min(height) / 2.0) - 1.0;

        // Background circle
        if let Some((r, g, b)) = self.background_color {
            stream.push_str(&format!("{} {} {} rg\n", r, g, b));
            stream.push_str(&circle_path(cx, cy, radius));
            stream.push_str("f\n");
        }

        // Border circle
        if let Some((r, g, b)) = self.border_color {
            if self.border_width > 0.0 {
                stream.push_str(&format!("{} {} {} RG\n", r, g, b));
                stream.push_str(&format!("{} w\n", self.border_width));
                stream.push_str(&circle_path(cx, cy, radius));
                stream.push_str("S\n");
            }
        }

        // Inner filled circle (indicator)
        let (r, g, b) = indicator_color;
        let inner_radius = radius * 0.5;
        stream.push_str(&format!("{} {} {} rg\n", r, g, b));
        stream.push_str(&circle_path(cx, cy, inner_radius));
        stream.push_str("f\n");

        stream
    }

    /// Generate appearance stream for a radio button (unselected state).
    pub fn radio_off_appearance(&self, rect: Rect) -> String {
        let mut stream = String::new();

        let width = rect.width;
        let height = rect.height;
        let cx = width / 2.0;
        let cy = height / 2.0;
        let radius = (width.min(height) / 2.0) - 1.0;

        // Background circle
        if let Some((r, g, b)) = self.background_color {
            stream.push_str(&format!("{} {} {} rg\n", r, g, b));
            stream.push_str(&circle_path(cx, cy, radius));
            stream.push_str("f\n");
        }

        // Border circle
        if let Some((r, g, b)) = self.border_color {
            if self.border_width > 0.0 {
                stream.push_str(&format!("{} {} {} RG\n", r, g, b));
                stream.push_str(&format!("{} w\n", self.border_width));
                stream.push_str(&circle_path(cx, cy, radius));
                stream.push_str("S\n");
            }
        }

        stream
    }

    /// Generate appearance stream for a push button.
    ///
    /// # Arguments
    ///
    /// * `rect` - Field bounding rectangle
    /// * `caption` - Button caption text
    /// * `font_name` - Font resource name
    /// * `font_size` - Font size in points
    /// * `text_color` - RGB color for caption
    pub fn button_appearance(
        &self,
        rect: Rect,
        caption: &str,
        font_name: &str,
        font_size: f32,
        text_color: (f32, f32, f32),
    ) -> String {
        let approx = |_: char| 600.0;
        self.button_appearance_with(rect, caption, font_name, font_size, text_color, &approx)
    }

    /// [`Self::button_appearance`] with the caption centred by the font's
    /// own advances (`advance`, in thousandths of an em).
    pub fn button_appearance_with(
        &self,
        rect: Rect,
        caption: &str,
        font_name: &str,
        font_size: f32,
        text_color: (f32, f32, f32),
        advance: &dyn Fn(char) -> f32,
    ) -> String {
        let mut stream = String::new();

        let width = rect.width;
        let height = rect.height;

        // Background (gradient effect with lighter top)
        if let Some((r, g, b)) = self.background_color {
            stream.push_str(&format!("{} {} {} rg\n", r, g, b));
            stream.push_str(&format!("0 0 {} {} re f\n", width, height));
        }

        // Border with 3D effect
        if let Some((r, g, b)) = self.border_color {
            if self.border_width > 0.0 {
                // Dark bottom/right edge
                stream.push_str(&format!("{} {} {} RG\n", r * 0.5, g * 0.5, b * 0.5));
                stream.push_str(&format!("{} w\n", self.border_width));
                stream.push_str(&format!("0 0 m {} 0 l S\n", width)); // Bottom
                stream.push_str(&format!("{} 0 m {} {} l S\n", width, width, height)); // Right

                // Light top/left edge
                stream.push_str(&format!(
                    "{} {} {} RG\n",
                    (r + 1.0).min(1.0) * 0.9,
                    (g + 1.0).min(1.0) * 0.9,
                    (b + 1.0).min(1.0) * 0.9
                ));
                stream.push_str(&format!("0 {} m {} {} l S\n", height, width, height)); // Top
                stream.push_str(&format!("0 0 m 0 {} l S\n", height)); // Left
            }
        }

        // Caption (centered)
        if !caption.is_empty() {
            let (r, g, b) = text_color;
            let text_width = caption.chars().map(advance).sum::<f32>() * font_size / 1000.0;
            let x_pos = (width - text_width) / 2.0;
            let y_pos = (height - font_size) / 2.0;

            stream.push_str("BT\n");
            stream.push_str(&format!("{} {} {} rg\n", r, g, b));
            stream.push_str(&format!("{} {} Tf\n", font_name, font_size));
            stream.push_str(&format!("{} {} Td\n", x_pos.max(2.0), y_pos));
            stream.push_str(&format!("({}) Tj\n", escape_pdf_string(caption)));
            stream.push_str("ET\n");
        }

        stream
    }
}

impl FormAppearanceGenerator {
    /// Generate the appearance of a list box (ISO 32000-1:2008 §12.7.4.4):
    /// the options from `first` down, one per line, the selected ones on a
    /// highlighted band. The lines are clipped to the field interior.
    #[allow(clippy::too_many_arguments)]
    pub fn list_box_appearance(
        &self,
        rect: Rect,
        options: &[&str],
        selected: &[bool],
        first: usize,
        font_name: &str,
        font_size: f32,
        text_color: (f32, f32, f32),
    ) -> String {
        const PADDING: f32 = 2.0;
        let (width, height) = (rect.width, rect.height);
        let mut stream = self.text_field_appearance(rect, "", font_name, font_size, text_color);
        let leading = font_size * 1.15;
        stream.push_str("/Tx BMC\nq\n");
        stream.push_str(&format!(
            "{} {} {} {} re W n\n",
            PADDING / 2.0,
            PADDING / 2.0,
            (width - PADDING).max(0.0),
            (height - PADDING).max(0.0)
        ));
        // Only as many lines as the box holds are written.
        let rows = if leading > 0.0 {
            ((height / leading).ceil() as usize).saturating_add(1)
        } else {
            0
        };
        let mut top = height - PADDING;
        for (i, text) in options.iter().enumerate().skip(first).take(rows) {
            if selected.get(i).copied().unwrap_or(false) {
                stream.push_str(&format!(
                    "0.6 0.75 0.85 rg\n{} {} {} {} re f\n",
                    PADDING / 2.0,
                    top - leading,
                    (width - PADDING).max(0.0),
                    leading
                ));
            }
            let (r, g, b) = text_color;
            stream.push_str(&format!(
                "BT\n{r} {g} {b} rg\n{font_name} {font_size} Tf\n{} {} Td\n({}) Tj\nET\n",
                PADDING,
                top - font_size * 0.9,
                escape_pdf_string(text)
            ));
            top -= leading;
        }
        stream.push_str("Q\nEMC\n");
        stream
    }
}

/// The font size a widget is drawn at: its own, or, for the auto size
/// (a size of zero, §12.7.3.3), the one that fits the box height.
pub(crate) fn effective_font_size(size: f32, box_height: f32) -> f32 {
    if size > 0.0 {
        size
    } else {
        (box_height * 0.66).clamp(4.0, 12.0)
    }
}

/// Why a widget's appearance could not be generated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AppearanceFault {
    /// The text has a character the font's encoding has no code for. The
    /// field keeps its value; a reader rebuilds the appearance
    /// (`/NeedAppearances`, §12.7.2).
    Unencodable(String),
    /// The widget's geometry, size or font cannot be drawn at all.
    Invalid(String),
}

/// The base-14 font a form font resource name stands for (the names
/// Table 218's default resources use, and the full names).
pub(crate) fn standard_text_font(name: &str) -> Option<&'static str> {
    Some(match name {
        "Helv" | "Helvetica" => "Helvetica",
        "HeBo" | "Helvetica-Bold" => "Helvetica-Bold",
        "HeOb" | "Helvetica-Oblique" => "Helvetica-Oblique",
        "HeBO" | "Helvetica-BoldOblique" => "Helvetica-BoldOblique",
        "Cour" | "Courier" => "Courier",
        "CoBo" | "Courier-Bold" => "Courier-Bold",
        "CoOb" | "Courier-Oblique" => "Courier-Oblique",
        "CoBO" | "Courier-BoldOblique" => "Courier-BoldOblique",
        "TiRo" | "Times-Roman" => "Times-Roman",
        "TiBo" | "Times-Bold" => "Times-Bold",
        "TiIt" | "Times-Italic" => "Times-Italic",
        "TiBI" | "Times-BoldItalic" => "Times-BoldItalic",
        _ => return None,
    })
}

/// What a widget draws with, checked: finite geometry, a size and colours
/// that are numbers, and a font the generator can set.
pub(crate) struct WidgetStyle<'a> {
    pub rect: Rect,
    pub font_name: &'a str,
    pub font_size: f32,
    pub text_color: (f32, f32, f32),
    pub border: Option<(f32, f32, f32)>,
    pub border_width: f32,
    pub background: Option<(f32, f32, f32)>,
}

impl WidgetStyle<'_> {
    /// The base font, the size to draw at and the generator, or why the
    /// widget cannot be drawn.
    pub(crate) fn check(
        &self,
    ) -> Result<(&'static str, f32, FormAppearanceGenerator), AppearanceFault> {
        let invalid = |what: String| Err(AppearanceFault::Invalid(what));
        let r = self.rect;
        if ![r.x, r.y, r.width, r.height].iter().all(|v| v.is_finite())
            || r.width < 0.0
            || r.height < 0.0
        {
            return invalid("its rectangle is not a finite, non-negative box".into());
        }
        if !self.font_size.is_finite() || self.font_size < 0.0 {
            return invalid(format!(
                "its font size {} is not a number of zero or more",
                self.font_size
            ));
        }
        if !self.border_width.is_finite() || self.border_width < 0.0 {
            return invalid("its border width is not a number of zero or more".into());
        }
        let colours = [Some(self.text_color), self.border, self.background];
        if colours
            .iter()
            .flatten()
            .any(|(a, b, c)| ![a, b, c].iter().all(|v| v.is_finite()))
        {
            return invalid("a colour component is not a number".into());
        }
        let Some(base) = standard_text_font(self.font_name) else {
            return invalid(format!(
                "its font {:?} is not a standard text font (Helv, Cour, TiRo and their bold and \
                 oblique forms)",
                self.font_name
            ));
        };
        let gen = FormAppearanceGenerator::styled(self.border, self.border_width, self.background);
        Ok((base, effective_font_size(self.font_size, r.height), gen))
    }
}

/// `text` as a literal string operand in WinAnsi, or `None` when a
/// character has no code there (§9.6.6.4).
pub(crate) fn winansi_operand(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('(');
    for c in text.chars() {
        let byte = crate::fonts::encoding::unicode_to_winansi(c as u32)?;
        match byte {
            b'(' => out.push_str("\\("),
            b')' => out.push_str("\\)"),
            b'\\' => out.push_str("\\\\"),
            0x20..=0x7E => out.push(byte as char),
            _ => out.push_str(&format!("\\{byte:03o}")),
        }
    }
    out.push(')');
    Some(out)
}

/// The advance of `c` in the base-14 font `base`, in thousandths of an em.
pub(crate) fn font_advance(base: &'static str) -> impl Fn(char) -> f32 {
    use std::sync::OnceLock;
    static MANAGER: OnceLock<crate::writer::font_manager::FontManager> = OnceLock::new();
    move |c| {
        MANAGER
            .get_or_init(crate::writer::font_manager::FontManager::new)
            .char_width(c, base, 1000.0)
    }
}

impl FormAppearanceGenerator {
    /// A generator drawing a widget's border and background as the
    /// widget's `/MK` and `/BS` describe them.
    pub(crate) fn styled(
        border: Option<(f32, f32, f32)>,
        border_width: f32,
        background: Option<(f32, f32, f32)>,
    ) -> Self {
        let mut gen = Self::new();
        if let Some((r, g, b)) = border {
            gen = gen.with_border(border_width, r, g, b);
        }
        if let Some((r, g, b)) = background {
            gen = gen.with_background(r, g, b);
        }
        gen
    }
}

/// A widget's generated normal appearance: the content stream and the font
/// it sets, declared by the form XObject.
pub(crate) struct WidgetAppearance {
    pub content: String,
    /// The resource name the stream sets the font by.
    pub font_resource: String,
    /// The base-14 font that resource stands for.
    pub base_font: &'static str,
}

/// Generate a Bezier approximation of a circle path.
fn circle_path(cx: f32, cy: f32, r: f32) -> String {
    // Magic number for Bezier circle approximation
    let k: f32 = 0.552_284_7;
    let kp = r * k;

    format!(
        "{} {} m {} {} {} {} {} {} c {} {} {} {} {} {} c {} {} {} {} {} {} c {} {} {} {} {} {} c\n",
        cx + r,
        cy, // Start at right
        cx + r,
        cy + kp, // Control point 1
        cx + kp,
        cy + r, // Control point 2
        cx,
        cy + r, // Top
        cx - kp,
        cy + r, // Control point 1
        cx - r,
        cy + kp, // Control point 2
        cx - r,
        cy, // Left
        cx - r,
        cy - kp, // Control point 1
        cx - kp,
        cy - r, // Control point 2
        cx,
        cy - r, // Bottom
        cx + kp,
        cy - r, // Control point 1
        cx + r,
        cy - kp, // Control point 2
        cx + r,
        cy // Back to start
    )
}

/// A literal string body for the text, in the WinAnsi encoding `/DR`'s fonts declare.
/// How a variable-text field lays out its value (ISO 32000-1:2008
/// §12.7.3.3, §12.7.4.3).
#[derive(Debug, Clone, Copy, Default)]
pub struct VariableText<'a> {
    /// `/Q`: 0 left-justified, 1 centred, 2 right-justified.
    pub quadding: u8,
    /// A Comb field's `/MaxLen`: the field is that many equal cells, one
    /// character in each.
    pub comb: Option<u32>,
    /// Multiline (`/Ff` bit 13): lines break at line ends and wrap.
    pub multiline: bool,
    /// Password (`/Ff` bit 14): the value is not shown.
    pub password: bool,
    /// The /DA colour operator as written (`1 0 0 rg`, `0.5 g`, …); black
    /// when empty.
    pub color_op: &'a str,
}

/// `text` broken at its line ends and wrapped at word boundaries to `width`
/// (a word wider than the line stands on a line of its own).
fn wrap_lines(text: &str, width: f32, measure: &dyn Fn(&str) -> f32) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in text.split("\r\n").flat_map(|p| p.split(['\r', '\n'])) {
        let mut line = String::new();
        for word in paragraph.split(' ') {
            let candidate = if line.is_empty() {
                word.to_string()
            } else {
                format!("{line} {word}")
            };
            if !line.is_empty() && measure(&candidate) > width {
                lines.push(std::mem::take(&mut line));
                line = word.to_string();
            } else {
                line = candidate;
            }
        }
        lines.push(line);
    }
    lines
}

fn escape_pdf_string(s: &str) -> String {
    crate::fonts::encoding::winansi_literal_body(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_escape_pdf_string() {
        assert_eq!(escape_pdf_string("Hello"), "Hello");
        assert_eq!(escape_pdf_string("Hello (World)"), "Hello \\(World\\)");
        assert_eq!(escape_pdf_string("Back\\slash"), "Back\\\\slash");
    }

    /// Every character half an em wide.
    fn half_em(_: char) -> f32 {
        500.0
    }

    fn variable(text: &str, layout: VariableText<'_>) -> String {
        FormAppearanceGenerator::new().variable_text_appearance(
            Rect::new(0.0, 0.0, 200.0, 40.0),
            text,
            "/Helv",
            10.0,
            &layout,
            &half_em,
        )
    }

    /// The x of each `Tm` / `Td` placement, in order.
    fn placements(stream: &str) -> Vec<f32> {
        stream
            .lines()
            .filter_map(|l| {
                let t: Vec<&str> = l.split_whitespace().collect();
                match t.as_slice() {
                    [_, _, _, _, x, _, "Tm", ..] => x.parse().ok(),
                    [x, _, "Td"] => x.parse().ok(),
                    _ => None,
                }
            })
            .collect()
    }

    /// §12.7.3.3: the text is marked `/Tx BMC … EMC` and drawn in the /DA
    /// colour; /Q aligns it.
    #[test]
    fn test_variable_text_is_marked_coloured_and_aligned() {
        let left = variable(
            "abcd",
            VariableText {
                color_op: "1 0 0 rg",
                ..Default::default()
            },
        );
        assert!(left.contains("/Tx BMC") && left.trim_end().ends_with("EMC"), "{left}");
        assert!(left.contains("1 0 0 rg") && left.contains("(abcd) Tj"), "{left}");
        // "abcd" is 20 wide at 10 pt.
        assert_eq!(placements(&left), [2.0]);
        let centred = variable(
            "abcd",
            VariableText {
                quadding: 1,
                ..Default::default()
            },
        );
        assert_eq!(placements(&centred), [90.0]);
        let right = variable(
            "abcd",
            VariableText {
                quadding: 2,
                ..Default::default()
            },
        );
        assert_eq!(placements(&right), [178.0]);
        assert!(centred.contains("0 g"), "black when /DA gives no colour: {centred}");
    }

    /// §12.7.4.3: a comb field puts one character centred in each of its
    /// MaxLen cells; a password field is not shown; a multiline field breaks
    /// at line ends and wraps.
    #[test]
    fn test_comb_password_and_multiline_layouts() {
        let comb = variable(
            "ab",
            VariableText {
                comb: Some(4),
                ..Default::default()
            },
        );
        // Cells 50 wide, characters 5 wide: 22.5 and 72.5.
        assert_eq!(placements(&comb), [22.5, 72.5]);
        let masked = variable(
            "secret",
            VariableText {
                password: true,
                ..Default::default()
            },
        );
        assert!(!masked.contains("secret") && masked.contains("(******) Tj"), "{masked}");
        let lines = variable(
            "one two three\nfour",
            VariableText {
                multiline: true,
                ..Default::default()
            },
        );
        assert!(lines.contains("(one two three) Tj") && lines.contains("(four) Tj"), "{lines}");
        let wrapped = variable(
            &"word ".repeat(20),
            VariableText {
                multiline: true,
                ..Default::default()
            },
        );
        assert!(placements(&wrapped).len() >= 2, "a long line wraps: {wrapped}");
        let empty = variable("", VariableText::default());
        assert!(empty.contains("/Tx BMC") && !empty.contains("Tj"), "{empty}");
    }

    #[test]
    fn test_text_field_appearance() {
        let gen = FormAppearanceGenerator::new()
            .with_background(1.0, 1.0, 1.0)
            .with_border(1.0, 0.0, 0.0, 0.0);

        let rect = Rect::new(0.0, 0.0, 200.0, 20.0);
        let stream = gen.text_field_appearance(rect, "Hello", "/Helv", 12.0, (0.0, 0.0, 0.0));

        assert!(stream.contains("rg")); // Fill color
        assert!(stream.contains("re")); // Rectangle
        assert!(stream.contains("BT")); // Begin text
        assert!(stream.contains("(Hello)")); // Text
        assert!(stream.contains("ET")); // End text
    }

    #[test]
    fn test_checkbox_on_appearance() {
        let gen = FormAppearanceGenerator::new()
            .with_background(1.0, 1.0, 1.0)
            .with_border(1.0, 0.0, 0.0, 0.0);

        let rect = Rect::new(0.0, 0.0, 15.0, 15.0);
        let stream = gen.checkbox_on_appearance(rect, (0.0, 0.0, 0.0));

        assert!(stream.contains("re")); // Border rectangle
        assert!(stream.contains("m")); // Move to (checkmark start)
        assert!(stream.contains("l")); // Line to (checkmark)
    }

    #[test]
    fn test_checkbox_off_appearance() {
        let gen = FormAppearanceGenerator::new()
            .with_background(1.0, 1.0, 1.0)
            .with_border(1.0, 0.0, 0.0, 0.0);

        let rect = Rect::new(0.0, 0.0, 15.0, 15.0);
        let stream = gen.checkbox_off_appearance(rect);

        assert!(stream.contains("re")); // Border rectangle
                                        // Should not contain checkmark paths
        assert!(!stream.contains("("));
    }

    #[test]
    fn test_radio_on_appearance() {
        let gen = FormAppearanceGenerator::new()
            .with_background(1.0, 1.0, 1.0)
            .with_border(1.0, 0.0, 0.0, 0.0);

        let rect = Rect::new(0.0, 0.0, 15.0, 15.0);
        let stream = gen.radio_on_appearance(rect, (0.0, 0.0, 0.0));

        assert!(stream.contains("c")); // Bezier curves for circle
        assert!(stream.contains("f")); // Fill (for inner circle)
    }

    #[test]
    fn test_radio_off_appearance() {
        let gen = FormAppearanceGenerator::new()
            .with_background(1.0, 1.0, 1.0)
            .with_border(1.0, 0.0, 0.0, 0.0);

        let rect = Rect::new(0.0, 0.0, 15.0, 15.0);
        let stream = gen.radio_off_appearance(rect);

        assert!(stream.contains("c")); // Circle outline
    }

    #[test]
    fn test_button_appearance() {
        let gen = FormAppearanceGenerator::new()
            .with_background(0.85, 0.85, 0.85)
            .with_border(1.0, 0.0, 0.0, 0.0);

        let rect = Rect::new(0.0, 0.0, 80.0, 25.0);
        let stream = gen.button_appearance(rect, "Submit", "/Helv", 12.0, (0.0, 0.0, 0.0));

        assert!(stream.contains("re")); // Background
        assert!(stream.contains("(Submit)")); // Caption
    }

    #[test]
    fn test_circle_path() {
        let path = circle_path(10.0, 10.0, 5.0);

        assert!(path.contains("m")); // Move to
        assert!(path.contains("c")); // Bezier curves
    }

    #[test]
    fn test_empty_text_field() {
        let gen = FormAppearanceGenerator::new().with_background(1.0, 1.0, 1.0);

        let rect = Rect::new(0.0, 0.0, 200.0, 20.0);
        let stream = gen.text_field_appearance(rect, "", "/Helv", 12.0, (0.0, 0.0, 0.0));

        // Should not contain text operations for empty text
        assert!(!stream.contains("BT"));
    }

    /// A field's text is written in the WinAnsi encoding its `/DR` font
    /// declares, not as UTF-8 bytes.
    #[test]
    fn test_field_text_is_written_as_winansi_bytes() {
        let gen = FormAppearanceGenerator::new();
        let rect = Rect::new(0.0, 0.0, 100.0, 20.0);
        let text = gen.text_field_appearance(rect, "Café", "/Helv", 12.0, (0.0, 0.0, 0.0));
        let button = gen.button_appearance(rect, "Café", "/Helv", 12.0, (0.0, 0.0, 0.0));
        for stream in [text, button] {
            assert!(stream.contains("(Caf\\351)"), "{stream}");
            assert!(!stream.contains('é'), "{stream}");
        }
    }

    #[test]
    fn test_winansi_operand_escapes_delimiters_and_refuses_unencodable_text() {
        assert_eq!(winansi_operand("a)(\\ b").as_deref(), Some("(a\\)\\(\\\\ b)"));
        assert_eq!(winansi_operand("caf\u{e9}").as_deref(), Some("(caf\\351)"));
        assert_eq!(winansi_operand("\u{43f}"), None);
    }

    #[test]
    fn test_a_non_finite_size_or_unknown_font_is_invalid() {
        let style = |font: &'static str, size: f32| WidgetStyle {
            rect: Rect::new(0.0, 0.0, 10.0, 10.0),
            font_name: font,
            font_size: size,
            text_color: (0.0, 0.0, 0.0),
            border: None,
            border_width: 1.0,
            background: None,
        };
        assert!(style("Helv", 12.0).check().is_ok());
        assert!(matches!(style("Helv", f32::NAN).check(), Err(AppearanceFault::Invalid(_))));
        assert!(matches!(style("Helv", f32::INFINITY).check(), Err(AppearanceFault::Invalid(_))));
        assert!(matches!(style("ZaDb", 12.0).check(), Err(AppearanceFault::Invalid(_))));
    }
}
