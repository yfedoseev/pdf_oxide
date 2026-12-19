//! PDF annotations support.
//!
//! Provides access to PDF annotations including text notes, highlights,
//! comments, and other markup per PDF spec ISO 32000-1:2008, Section 12.5.
//!
//! # Supported Annotation Types
//!
//! - Text (sticky notes)
//! - Link (hyperlinks)
//! - Text Markup (Highlight, Underline, StrikeOut, Squiggly)
//! - FreeText (text boxes)
//! - Shape (Line, Square, Circle, Polygon, PolyLine)
//! - Stamp, Ink, FileAttachment, Popup, Caret, Redact, Widget

use crate::annotation_types::{AnnotationFlags, AnnotationSubtype, WidgetFieldType};
use crate::document::PdfDocument;
use crate::error::Result;
use crate::object::Object;

/// A PDF annotation.
///
/// Represents all PDF annotation types per ISO 32000-1:2008, Section 12.5.
#[derive(Debug, Clone)]
pub struct Annotation {
    /// Type of annotation (always "Annot" for annotations)
    pub annotation_type: String,

    /// Annotation subtype (Text, Highlight, Link, etc.)
    pub subtype: Option<String>,

    /// Parsed annotation subtype enum
    pub subtype_enum: AnnotationSubtype,

    /// Text contents of the annotation
    pub contents: Option<String>,

    /// Rectangle bounds [x1, y1, x2, y2]
    pub rect: Option<[f64; 4]>,

    /// Author/creator of the annotation (T entry)
    pub author: Option<String>,

    /// Creation date
    pub creation_date: Option<String>,

    /// Modification date (M entry)
    pub modification_date: Option<String>,

    /// Subject of the annotation
    pub subject: Option<String>,

    /// Link destination (for Link annotations)
    /// PDF Spec: ISO 32000-1:2008, Section 12.3.2 - Destinations
    pub destination: Option<LinkDestination>,

    /// Link action (for Link annotations)
    /// PDF Spec: ISO 32000-1:2008, Section 12.6 - Actions
    pub action: Option<LinkAction>,

    /// A URI action's `/IsMap` (Table 206): the mouse position is appended
    /// to the URI when the link is activated.
    pub uri_is_map: bool,

    /// The border's width, style and dash (Table 166): from `/BS`, which
    /// supersedes `/Border` (Table 164), or else from `/Border`'s width and
    /// optional fourth element, a dash array.
    pub border_style: Option<crate::extractors::forms::BorderStyle>,

    /// A GoToR or Launch action's `/NewWindow` (Tables 200, 203): `true`
    /// opens the target in a new window, `false` replaces the current one,
    /// and `None` leaves it to the reader.
    pub new_window: Option<bool>,

    /// The file a link's GoToR, GoToE or Launch action names (`/F`), or a
    /// file attachment annotation's file (`/FS`), read by the file
    /// specification rules of §7.11: a URL when its file system is `/URL`,
    /// otherwise a file specification string.
    pub file_specification: Option<crate::file_spec::FileSpecification>,

    /// The annotation name (`/NM`, Table 164), unique on its page.
    pub name: Option<String>,

    /// The pop-up annotation for entering or editing this one's text
    /// (`/Popup`, Table 170).
    pub popup: Option<crate::object::ObjectRef>,

    /// The annotation this one replies to (`/IRT`, Table 170).
    pub in_reply_to: Option<crate::object::ObjectRef>,

    /// How this annotation relates to `in_reply_to` (`/RT`, default
    /// Reply); `None` when it replies to nothing.
    pub reply_type: Option<crate::annotation_types::ReplyType>,

    /// The review or marked state (`/State`, Table 171): when absent with a
    /// `/StateModel`, its default (Unmarked for Marked, None for Review).
    pub state: Option<String>,

    /// The state model (`/StateModel`, Table 171): when absent with a
    /// `/State`, the model that state belongs to.
    pub state_model: Option<String>,

    /// The trigger events (`/AA`, Table 194) and their actions, by trigger
    /// name in name order.
    pub additional_actions: Vec<(String, LinkAction)>,

    /// The entries particular to the annotation's subtype (§12.5.6), for
    /// FreeText, Line, Link, FileAttachment, Sound, Movie, Screen, Redact
    /// and 3D.
    pub subtype_entries: Option<SubtypeEntries>,

    /// QuadPoints for text markup annotations (Highlight, Underline, StrikeOut, Squiggly)
    /// Each quad is 8 values: x1,y1, x2,y2, x3,y3, x4,y4
    /// PDF Spec: ISO 32000-1:2008, Section 12.5.6.10
    pub quad_points: Option<Vec<[f64; 8]>>,

    /// Color array (C entry) - RGB or other color space
    pub color: Option<Vec<f64>>,

    /// Opacity (CA entry) - 0.0 to 1.0
    pub opacity: Option<f64>,

    /// Annotation flags (F entry)
    pub flags: AnnotationFlags,

    /// Border style array (Border entry)
    pub border: Option<[f64; 3]>,

    /// Interior color for closed shapes (IC entry)
    pub interior_color: Option<Vec<f64>>,

    // ===== Widget annotation fields (form fields) =====
    /// Field type for Widget annotations (FT entry: Btn, Tx, Ch, Sig)
    pub field_type: Option<WidgetFieldType>,

    /// Field name for Widget annotations (T entry)
    /// Note: This is different from author (also T entry) for other annotation types
    pub field_name: Option<String>,

    /// Field value for Widget annotations (V entry)
    pub field_value: Option<String>,

    /// Default value for Widget annotations (DV entry)
    pub default_value: Option<String>,

    /// Field flags for Widget annotations (Ff entry)
    pub field_flags: Option<u32>,

    /// Options for choice fields (Opt entry)
    pub options: Option<Vec<String>>,

    /// Appearance state for checkboxes/radios (AS entry)
    pub appearance_state: Option<String>,

    /// The 3D annotation and view this markup belongs to, when its `/ExData`
    /// is a `/Markup3D` external data dictionary (§13.6.6, Table 313). Such
    /// a markup is shown only while that view is the 3D annotation's
    /// current view.
    pub markup_3d: Option<Markup3D>,

    // ===== Round-trip preservation =====
    /// Raw annotation dictionary for preserving unknown properties during round-trip.
    ///
    /// This contains the complete original PDF dictionary, enabling faithful
    /// preservation of properties that aren't explicitly parsed (appearance streams,
    /// popup references, vendor-specific extensions, etc.).
    pub raw_dict: Option<std::collections::HashMap<String, crate::object::Object>>,
}

/// A markup annotation's link to a 3D annotation's view (§13.6.6, Table
/// 313).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Markup3D {
    /// `/3DA` given as a reference: the 3D annotation the markup applies to.
    pub annotation: Option<crate::object::ObjectRef>,
    /// `/3DA` given as a text string: the 3D annotation's `/NM`, on the same
    /// page.
    pub annotation_name: Option<String>,
    /// `/3DV`: the view while which the markup is shown. Views are matched
    /// by object, not by equivalent content.
    pub view: Option<crate::object::ObjectRef>,
    /// `/MD5`: the checksum of the 3D stream data the markup was made for.
    pub md5: Option<Vec<u8>>,
}

/// The `/Markup3D` external data of an annotation dictionary, if any.
/// Indirect entries are resolved with `resolve`.
pub(crate) fn markup_3d(
    dict: &std::collections::HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
) -> Option<Markup3D> {
    let ex = resolve(dict.get("ExData")?)?;
    let ex = ex.as_dict()?;
    if ex.get("Subtype").and_then(|s| s.as_name()) != Some("Markup3D") {
        return None;
    }
    let (annotation, annotation_name) = match ex.get("3DA") {
        Some(Object::Reference(r)) => match resolve(&Object::Reference(*r)) {
            Some(Object::String(s)) => (None, Some(crate::text_string::decode_text_string(&s))),
            _ => (Some(*r), None),
        },
        Some(Object::String(s)) => (None, Some(crate::text_string::decode_text_string(s))),
        _ => (None, None),
    };
    Some(Markup3D {
        annotation,
        annotation_name,
        view: ex.get("3DV").and_then(|v| v.as_reference()),
        md5: ex
            .get("MD5")
            .and_then(resolve)
            .and_then(|m| m.as_string().map(<[u8]>::to_vec)),
    })
}

/// Link destination within a PDF document.
///
/// Specifies a location within the PDF to navigate to.
#[derive(Debug, Clone, PartialEq)]
pub enum LinkDestination {
    /// Named destination (string reference to destination dictionary)
    Named(String),
    /// Explicit destination: [page fit_type params...]
    Explicit {
        /// Target page number (0-indexed)
        page: u32,
        /// Fit type (XYZ, Fit, FitH, FitV, FitR, FitB, FitBH, FitBV)
        fit_type: String,
        /// Additional parameters (coordinates, zoom factor, etc.), in their
        /// positions: `None` is a `null`, which Table 151 reads as "leave the
        /// current value unchanged" (`[p /XYZ null null 2]` is left and top
        /// unchanged, zoom 2).
        params: Vec<Option<f32>>,
    },
}

/// Link action associated with an annotation.
///
/// Specifies what happens when the annotation is activated.
#[derive(Debug, Clone, PartialEq)]
pub enum LinkAction {
    /// URI action - navigate to a web URL
    Uri(String),
    /// GoTo action - navigate to a destination within the document
    GoTo(LinkDestination),
    /// GoToR action - navigate to a destination in another document
    GoToRemote {
        /// File specification
        file: String,
        /// Destination in remote file
        destination: Option<LinkDestination>,
    },
    /// GoToE action - navigate to a destination in an embedded document
    /// (§12.6.4.4)
    GoToEmbedded {
        /// The file containing the target (`/F`); `None` is this document
        file: Option<String>,
        /// Destination in the target document (`/D`)
        destination: Option<LinkDestination>,
        /// Path from the file to the target document (`/T`), outermost
        /// step first
        target: Vec<EmbeddedTarget>,
    },
    /// Launch action - launch an application or open a document (`/F`)
    Launch {
        /// The application or document (`/F`)
        file: Option<String>,
    },
    /// Thread action - begin reading an article thread (§12.6.4.6)
    Thread {
        /// The file containing the thread (`/F`); `None` is this document
        file: Option<String>,
        /// The thread (`/D`): its object, index or title
        thread: Option<ActionTarget>,
        /// The bead to start at (`/B`): its object or index
        bead: Option<ActionTarget>,
    },
    /// Named action (`/N`): NextPage, PrevPage, FirstPage, LastPage or a
    /// viewer-specific name (§12.6.4.11)
    Named(String),
    /// JavaScript action: the script (`/JS`, a text string or stream)
    JavaScript(String),
    /// Hide action - hide or show annotations or fields (§12.6.4.10)
    Hide {
        /// The annotations or fields (`/T`), by object or field name
        targets: Vec<ActionTarget>,
        /// Whether to hide (`true`, the default) or show (`/H`)
        hide: bool,
    },
    /// SubmitForm action (§12.7.5.2)
    SubmitForm {
        /// Where the form is submitted (`/F`, a URL)
        url: Option<String>,
        /// The fields included or excluded (`/Fields`)
        fields: Vec<ActionTarget>,
        /// The submit flags (`/Flags`, Table 237)
        flags: u32,
    },
    /// ResetForm action (§12.7.5.3)
    ResetForm {
        /// The fields reset or kept (`/Fields`)
        fields: Vec<ActionTarget>,
        /// The reset flags (`/Flags`, Table 239)
        flags: u32,
    },
    /// ImportData action - import field values from a file (`/F`)
    ImportData {
        /// The FDF file (`/F`)
        file: Option<String>,
    },
    /// SetOCGState action - change optional content group states
    /// (§12.6.4.12)
    SetOcgState {
        /// The `/State` array as (ON, OFF or Toggle, groups) runs
        state: Vec<(String, Vec<crate::object::ObjectRef>)>,
        /// Whether radio-button state relationships are kept (`/PreserveRB`)
        preserve_rb: bool,
    },
    /// Rendition action - control a media rendition (§12.6.4.13)
    Rendition {
        /// The operation (`/OP`, Table 214)
        operation: Option<i64>,
        /// The screen annotation it plays in (`/AN`)
        annotation: Option<crate::object::ObjectRef>,
        /// The script run instead of or before the operation (`/JS`)
        javascript: Option<String>,
        /// The rendition it plays (`/R`, §13.2.3), with its tree
        rendition: Option<Box<crate::multimedia::Rendition>>,
    },
    /// Sound action - play a sound (§12.6.4.8, Table 208)
    Sound {
        /// The sound stream (`/Sound`)
        sound: Option<crate::object::ObjectRef>,
        /// Its parameters (Table 294)
        params: Option<crate::multimedia::SoundParams>,
        /// `/Volume`, -1.0 to 1.0 (default 1.0)
        volume: f64,
        /// `/Synchronous` (default false)
        synchronous: bool,
        /// `/Repeat` (default false)
        repeat: bool,
        /// `/Mix` (default false)
        mix: bool,
    },
    /// Movie action - play a movie annotation (§12.6.4.9, Table 209)
    Movie {
        /// The movie annotation (`/Annotation`)
        annotation: Option<crate::object::ObjectRef>,
        /// Its title (`/T`), when the annotation is named instead
        title: Option<String>,
        /// `/Operation`: `Play` (the default), `Stop`, `Pause` or `Resume`
        operation: String,
        /// The activation entries the action also carries (Table 209: its
        /// contents are those of a movie activation dictionary), with their
        /// defaults
        activation: Option<Box<crate::multimedia::MovieActivation>>,
    },
    /// Other action types (Trans, GoTo3DView, and names
    /// outside Table 198)
    Other {
        /// Action type (/S field)
        action_type: String,
    },
}

/// The entries particular to an annotation's subtype (ISO 32000-1
/// §12.5.6), read with their defaults.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub enum SubtypeEntries {
    /// A free text annotation (Table 174).
    FreeText {
        /// `/DA`: the default appearance string.
        default_appearance: Option<String>,
        /// `/Q`: 0 left, 1 centred, 2 right (default 0).
        quadding: i64,
        /// `/RC`: the rich text (XHTML) contents.
        rich_text: Option<String>,
        /// `/DS`: the default style string.
        default_style: Option<String>,
        /// `/CL`: the callout line, four or six numbers.
        callout: Vec<f64>,
        /// `/IT`: `FreeText`, `FreeTextCallout` or `FreeTextTypeWriter`.
        intent: Option<String>,
        /// `/BE`: the border effect.
        border_effect: Option<BorderEffect>,
        /// `/RD`: the inner rectangle's differences from `/Rect`.
        rect_differences: Option<[f64; 4]>,
        /// `/LE`: the callout line's ending style (default `None`).
        line_ending: String,
    },
    /// A line annotation (Table 175).
    Line {
        /// `/L`: the start and end points, x1 y1 x2 y2.
        points: Option<[f64; 4]>,
        /// `/LE`: the start and end line ending styles (default `None`).
        line_endings: [String; 2],
        /// `/LL`: the leader line length (default 0).
        leader_length: f64,
        /// `/LLE`: the leader line extension (default 0).
        leader_extension: f64,
        /// `/LLO`: the leader line offset (default 0).
        leader_offset: f64,
        /// `/Cap`: whether the contents are a caption on the line.
        caption: bool,
        /// `/CP`: `Inline` (the default) or `Top`.
        caption_position: String,
        /// `/CO`: the caption's offset (default 0 0).
        caption_offset: [f64; 2],
        /// `/IT`: `LineArrow` or `LineDimension`.
        intent: Option<String>,
        /// `/Measure`: the measure dictionary, when indirect.
        measure: Option<crate::object::ObjectRef>,
    },
    /// A link annotation (Table 173).
    Link {
        /// `/H`: the highlighting mode, `N`, `I` (the default), `O` or `P`.
        highlight: String,
        /// `/PA`: the URI action Web Capture replaced with a go-to action.
        #[serde(serialize_with = "crate::read_json::link_action_opt")]
        previous_uri_action: Option<LinkAction>,
    },
    /// A text annotation, a "sticky note" (Table 172).
    Text {
        /// `/Name`: the icon (default `Note`).
        icon: String,
    },
    /// A file attachment annotation (Table 184); its `/FS` is
    /// [`Annotation::file_specification`].
    FileAttachment {
        /// `/Name`: the icon (default `PushPin`).
        icon: String,
    },
    /// A sound annotation (Table 185).
    Sound {
        /// `/Sound`: the sound stream.
        sound: Option<crate::object::ObjectRef>,
        /// The sound stream's parameters (Table 294), when it can be read.
        params: Option<crate::multimedia::SoundParams>,
        /// `/Name`: the icon (default `Speaker`).
        icon: String,
    },
    /// A movie annotation (Table 186).
    Movie {
        /// `/T`: the title movie actions refer to it by.
        title: Option<String>,
        /// `/Movie`: the movie dictionary (§13.4), resolved.
        #[serde(serialize_with = "crate::read_json::object_opt")]
        movie: Option<Object>,
        /// `/A`: `false`, `true` (the default) or a movie activation
        /// dictionary, resolved.
        #[serde(serialize_with = "crate::read_json::object_opt")]
        activation: Option<Object>,
        /// The movie dictionary, read (Table 295).
        movie_info: Option<Box<crate::multimedia::MovieInfo>>,
        /// The activation, read with its defaults (Table 296); `None` when
        /// `/A` is `false`.
        activation_info: Option<Box<crate::multimedia::MovieActivation>>,
    },
    /// A screen annotation (Table 187).
    Screen {
        /// `/T`: the title.
        title: Option<String>,
        /// `/A`: the action performed when it is activated, typically a
        /// rendition action.
        #[serde(serialize_with = "crate::read_json::link_action_opt")]
        action: Option<LinkAction>,
        /// `/MK`: the appearance characteristics (Table 189), resolved.
        #[serde(serialize_with = "crate::read_json::object_opt")]
        appearance_characteristics: Option<Object>,
    },
    /// A redaction annotation (Table 192); its regions are
    /// [`Annotation::quad_points`], else its `/Rect`.
    Redact {
        /// `/RO`: the overlay form XObject drawn after the content is
        /// removed.
        overlay: Option<crate::object::ObjectRef>,
        /// `/OverlayText`: text drawn over the region (ignored with `/RO`).
        overlay_text: Option<String>,
        /// `/Repeat`: whether the overlay text is repeated to fill the
        /// region (default false).
        repeat: bool,
        /// `/DA`: the overlay text's appearance string.
        default_appearance: Option<String>,
        /// `/Q`: the overlay text's quadding, 0 left (the default), 1
        /// centred, 2 right.
        quadding: i64,
    },
    /// A 3D annotation (Table 298).
    ThreeD {
        /// `/3DD`: the 3D stream or 3D reference dictionary.
        artwork: Option<crate::object::ObjectRef>,
        /// `/3DV`: the default view, resolved.
        #[serde(serialize_with = "crate::read_json::object_opt")]
        view: Option<Object>,
        /// `/3DA`: the activation dictionary, resolved.
        #[serde(serialize_with = "crate::read_json::object_opt")]
        activation: Option<Object>,
        /// `/3DI`: whether it is interactive (default true).
        interactive: bool,
        /// `/3DB`: the 3D view box.
        view_box: Option<[f64; 4]>,
    },
}

/// A border effect dictionary (Table 167).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct BorderEffect {
    /// `/S`: `S` (none, the default) or `C` (cloudy).
    pub style: String,
    /// `/I`: the effect's intensity, 0 to 2 (default 0).
    pub intensity: f64,
}

/// What a document does when opened (the catalog's `/OpenAction`, Table 28).
#[derive(Debug, Clone, PartialEq)]
pub enum OpenAction {
    /// Go to a destination
    Destination(LinkDestination),
    /// Perform an action
    Action(LinkAction),
}

/// An object an action names: by reference, by name or title, or by index.
#[derive(Debug, Clone, PartialEq)]
pub enum ActionTarget {
    /// An indirect object
    Object(crate::object::ObjectRef),
    /// A field name or thread title
    Name(String),
    /// A thread or bead index
    Index(i64),
}

/// One step of a GoToE target path (§12.6.4.4, Table 202).
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddedTarget {
    /// `true` for the parent of the current document (`/R /P`), `false`
    /// for an embedded child (`/R /C`)
    pub parent: bool,
    /// The embedded file's name in the `/EmbeddedFiles` tree (`/N`)
    pub name: Option<String>,
    /// The page holding the file attachment annotation (`/P`): an index
    /// or a named destination
    pub page: Option<ActionTarget>,
    /// The file attachment annotation (`/A`): an index or its `/NM`
    pub annotation: Option<ActionTarget>,
}

/// An action's `/Flags`, 0 when absent (Tables 236 and 238).
fn action_flags(dict: &std::collections::HashMap<String, Object>) -> u32 {
    dict.get("Flags")
        .and_then(|f| f.as_integer())
        .and_then(|f| u32::try_from(f).ok())
        .unwrap_or(0)
}

/// An object an action names: a reference, a name or title string, or an
/// index.
fn action_target(obj: &Object) -> Option<ActionTarget> {
    match obj {
        Object::Reference(r) => Some(ActionTarget::Object(*r)),
        Object::String(s) => Some(ActionTarget::Name(crate::text_string::decode_text_string(s))),
        Object::Integer(i) => Some(ActionTarget::Index(*i)),
        _ => None,
    }
}

/// The objects an action names: one target or an array of them.
fn action_targets(obj: Option<&Object>) -> Vec<ActionTarget> {
    match obj {
        Some(Object::Array(items)) => items.iter().filter_map(action_target).collect(),
        Some(other) => action_target(other).into_iter().collect(),
        None => Vec::new(),
    }
}

impl PdfDocument {
    /// Get all annotations for a specific page.
    ///
    /// Returns a list of annotations (comments, highlights, notes, etc.)
    /// present on the specified page.
    ///
    /// # Arguments
    ///
    /// * `page_index` - Zero-based page index
    ///
    /// # Returns
    ///
    /// - `Ok(Vec<Annotation>)` - List of annotations (may be empty)
    /// - `Err` - Error accessing page or annotations
    ///
    /// # Example
    ///
    /// ```no_run
    /// use pdf_oxide::PdfDocument;
    ///
    /// let mut doc = PdfDocument::open("sample.pdf")?;
    /// let annotations = doc.get_annotations(0)?;
    ///
    /// for annot in annotations {
    ///     if let Some(contents) = annot.contents {
    ///         println!("Comment: {}", contents);
    ///     }
    /// }
    /// # Ok::<(), pdf_oxide::error::Error>(())
    /// ```
    pub fn get_annotations(&self, page_index: usize) -> Result<Vec<Annotation>> {
        // Annotation text is made of encrypted strings: a locked document
        // refuses.
        self.require_strings_readable()?;
        Ok(self
            .get_annotations_with_slots(page_index)?
            .into_iter()
            .map(|(_, a)| a)
            .collect())
    }

    /// [`Self::get_annotations`], each with its position in the page's
    /// `/Annots` array, so an edit can name the entries it consumed.
    pub(crate) fn get_annotations_with_slots(
        &self,
        page_index: usize,
    ) -> Result<Vec<(usize, Annotation)>> {
        #[cfg(test)]
        self.annotation_list_reads
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::work::add(crate::work::Work::AnnotsWalks, 1);
        // The page's own dictionary, from the page cache. Resolving the page's
        // reference instead walked the page tree from its root on every call
        // — O(pages) per page — and `get_page` numbers pages the same way.
        let page_obj = self.page_object(page_index)?;

        // What cannot be read is reported with the page, not dropped: an
        // empty or short list is otherwise indistinguishable from a page
        // that has fewer annotations.
        let skipped = |message: String| {
            log::warn!("{message}");
            crate::extractors::warnings::push_global_warning(
                crate::extractors::warnings::Warning {
                    category: crate::extractors::warnings::WarningCategory::ContentSkipped,
                    page: Some(page_index),
                    message,
                    spec_section: Some("12.5.2"),
                },
            );
        };

        // Get annotations array (Table 30: /Annots is an array)
        let annots = match page_obj.as_dict() {
            Some(dict) => match dict.get("Annots") {
                Some(Object::Array(arr)) => arr.clone(),
                Some(Object::Reference(annot_ref)) => {
                    // Annotations can be indirect
                    match self.load_object(*annot_ref)? {
                        Object::Array(arr) => arr,
                        Object::Null => return Ok(Vec::new()),
                        other => {
                            skipped(format!(
                                "page {page_index}: /Annots is {}, not an array; no annotations read",
                                other.type_name()
                            ));
                            return Ok(Vec::new());
                        },
                    }
                },
                None | Some(Object::Null) => return Ok(Vec::new()), // No annotations
                Some(other) => {
                    skipped(format!(
                        "page {page_index}: /Annots is {}, not an array; no annotations read",
                        other.type_name()
                    ));
                    return Ok(Vec::new());
                },
            },
            None => return Ok(Vec::new()),
        };

        let mut result = Vec::new();
        // One budget for the whole list: the objects the entries name are
        // read once for the page, however many annotations name them.
        // Only distinct entries count toward the allowance and are read: a
        // reference repeated in /Annots names the same annotation again.
        let mut seen = std::collections::HashSet::new();
        let distinct = annots
            .iter()
            .filter(|a| match a {
                Object::Reference(r) => seen.insert(*r),
                Object::Dictionary(_) => true,
                _ => false,
            })
            .count();
        let scope = ResolveScope::enter(annotation_resolve_budget(distinct));
        let mut seen = std::collections::HashSet::new();
        let mut repeats = 0usize;

        // Parse each annotation
        for (slot, annot_obj) in annots.into_iter().enumerate() {
            // Table 30 asks for references, but an annotation written inline
            // in /Annots is shown by viewers and read here the same way.
            let (loaded, label) = match annot_obj {
                Object::Reference(r) => {
                    if !seen.insert(r) {
                        repeats += 1;
                        continue;
                    }
                    (self.load_object(r), r.to_string())
                },
                inline @ Object::Dictionary(_) => (Ok(inline), "inline".to_string()),
                _ => continue,
            };
            with_scope(|b| b.slot = slot);
            match loaded.and_then(|obj| self.parse_annotation(&obj)) {
                Ok(annotation) => result.push((slot, annotation)),
                Err(e) => skipped(format!("page {page_index}: annotation {label} not read: {e}")),
            }
        }

        if repeats > 0 {
            skipped(format!(
                "page {page_index}: {repeats} entries of /Annots repeat an earlier annotation \
                 and are not read again"
            ));
        }
        self.report_resolve_refused(Some(page_index), &scope.finish());

        Ok(result)
    }

    /// The annotation dictionary's value entries with any indirect reference
    /// followed (§7.3.10: a reference stands wherever the object could), and
    /// the numbers of the array-valued ones too. Entries that are meant to be
    /// references (`/Popup`, `/IRT`, `/P`, `/Parent`, ...) are left as they
    /// are, and so is an entry whose object cannot be loaded.
    fn resolve_annotation_entries(
        &self,
        dict: &std::collections::HashMap<String, Object>,
    ) -> std::collections::HashMap<String, Object> {
        const VALUES: &[&str] = &[
            "Type",
            "Subtype",
            "Contents",
            "T",
            "CreationDate",
            "M",
            "Subj",
            "F",
            "CA",
            "NM",
            "State",
            "StateModel",
            "AS",
            "RT",
            "DA",
            "DS",
            "Q",
            "IT",
            "LL",
            "LLE",
            "LLO",
            "Cap",
            "CP",
            "H",
            "Name",
        ];
        // Flat arrays of numbers (or names): the array and its elements.
        const FLAT_ARRAYS: &[&str] = &[
            "Rect",
            "C",
            "IC",
            "QuadPoints",
            "L",
            "Vertices",
            "CL",
            "RD",
            "CO",
            "LE",
        ];
        let mut resolved = dict.clone();
        for key in VALUES {
            if let Some(value) = dict.get(*key) {
                set_key(key);
                let value = self.resolve_within(value);
                resolved.insert((*key).to_string(), value);
            }
        }
        for key in FLAT_ARRAYS {
            if let Some(value) = dict.get(*key) {
                set_key(key);
                let value = self.resolve_elements(value);
                resolved.insert((*key).to_string(), value);
            }
        }
        // /Border (Table 164): three numbers and a dash array of numbers.
        if let Some(value) = dict.get("Border") {
            set_key("Border");
            let mut value = self.resolve_elements(value);
            if let Object::Array(items) = &mut value {
                if let Some(dash) = items.get_mut(3) {
                    *dash = self.resolve_elements(dash);
                }
            }
            resolved.insert("Border".to_string(), value);
        }
        // /InkList (Table 182): an array of arrays of numbers.
        if let Some(value) = dict.get("InkList") {
            set_key("InkList");
            let mut value = self.resolve_within(value);
            if let Object::Array(strokes) = &mut value {
                for stroke in strokes.iter_mut() {
                    *stroke = self.resolve_elements(stroke);
                }
            }
            resolved.insert("InkList".to_string(), value);
        }
        // /BS (Table 166): entries that may be indirect, and the dash array /D.
        if let Some(value) = dict.get("BS") {
            set_key("BS");
            let mut value = self.resolve_within(value);
            if let Object::Dictionary(entries) = &mut value {
                // In key order: which entries resolve when the budget runs
                // short must not depend on the map's iteration order.
                let mut keys: Vec<String> = entries.keys().cloned().collect();
                keys.sort_unstable();
                for key in keys {
                    if let Some(entry) = entries.get_mut(&key) {
                        *entry = self.resolve_within(entry);
                    }
                }
                if let Some(dash) = entries.get_mut("D") {
                    *dash = self.resolve_elements(dash);
                }
            }
            resolved.insert("BS".to_string(), value);
        }
        // /BE (Table 167): entries that may be indirect.
        if let Some(value) = dict.get("BE") {
            set_key("BE");
            let mut value = self.resolve_within(value);
            if let Object::Dictionary(entries) = &mut value {
                let mut keys: Vec<String> = entries.keys().cloned().collect();
                keys.sort_unstable();
                for key in keys {
                    if let Some(entry) = entries.get_mut(&key) {
                        *entry = self.resolve_within(entry);
                    }
                }
            }
            resolved.insert("BE".to_string(), value);
        }
        resolved
    }

    /// The structured warnings for entries left unresolved because what they
    /// name did not fit the page's allowance: one for each of the first few,
    /// naming the annotation and the entry, then one for the rest.
    fn report_resolve_refused(&self, page: Option<usize>, budget: &ResolveBudget) {
        let warn = |message: String| {
            self.push_structured_warning(crate::extractors::warnings::Warning {
                category: crate::extractors::warnings::WarningCategory::ContentSkipped,
                page,
                message,
                spec_section: Some("7.3.10"),
            });
        };
        for (slot, key) in &budget.refused {
            warn(format!(
                "annotation {slot}: /{key} names indirect objects that do not fit what is left of \
                 the {} bytes the page's annotations may pull in, each use being charged its \
                 size; it is left unresolved",
                budget.limit
            ));
        }
        let more = budget.refused_total.saturating_sub(budget.refused.len());
        if more > 0 {
            warn(format!("{more} more entries of the page's annotations were left unresolved"));
        }
    }

    /// `value` with its own reference followed once, when the page's
    /// allowance has room for what it names; otherwise as it is. An object is
    /// read once per page, however many entries name it, and each use is
    /// charged its deep size. An object that does not fit what is left is
    /// refused for good, and the entries after it are still resolved; the
    /// reading itself is bounded by the total size of what has been read.
    /// `/Subtype` and `/F`, a name or a number that says how to read the
    /// annotation, are never refused.
    fn resolve_within(&self, value: &Object) -> Object {
        match value.as_reference() {
            Some(reference) => self
                .resolve_cached(reference, false)
                .unwrap_or_else(|| value.clone()),
            None => value.clone(),
        }
    }

    /// The object `reference` names under the page's allowance (see
    /// [`Self::resolve_within`]); with `decode`, a stream is its decoded text
    /// as a string, and what is charged is the decoded size. `None` when it
    /// cannot be read, does not fit, or no page is being read.
    fn resolve_cached(&self, reference: crate::object::ObjectRef, decode: bool) -> Option<Object> {
        let key = (reference, decode);
        let node = std::mem::size_of::<Object>();
        let cached = with_scope(|b| b.loaded.contains_key(&key))?;
        if !cached {
            if with_scope(|b| b.loaded_bytes > LOAD_CEILING)? {
                with_scope(ResolveBudget::refuse);
                return None;
            }
            let entry = match self.load_object(reference) {
                Ok(object) => {
                    let object = match &object {
                        Object::Stream { .. } if decode => {
                            match self.decode_stream_with_encryption(&object, reference) {
                                Ok(bytes) => Object::String(bytes),
                                Err(_) => Object::Null,
                            }
                        },
                        _ => object,
                    };
                    let size = deep_size(&object);
                    let exempt = with_scope(|b| b.key_is_required())? && is_small_required(&object);
                    with_scope(|b| {
                        b.loaded_bytes = b.loaded_bytes.saturating_add(size);
                        if size > b.left && !exempt {
                            Loaded::Refused
                        } else {
                            Loaded::Object(object, size)
                        }
                    })?
                },
                Err(e) => {
                    log::warn!("Failed to resolve indirect reference {:?}: {}", reference, e);
                    Loaded::Missing
                },
            };
            with_scope(|b| b.loaded.insert(key, entry));
        }
        with_scope(|b| {
            let exempt = b.key_is_required();
            let outcome = match b.loaded.get(&key) {
                Some(Loaded::Object(object, size))
                    if *size <= b.left || (exempt && is_small_required(object)) =>
                {
                    Some((Some(object.clone()), *size))
                },
                Some(Loaded::Missing) if node <= b.left => Some((None, node)),
                _ => None,
            };
            match outcome {
                Some((object, cost)) => {
                    b.left = b.left.saturating_sub(cost);
                    object
                },
                None => {
                    b.loaded.insert(key, Loaded::Refused);
                    b.refuse();
                    None
                },
            }
        })?
    }

    /// The inheritable entries of a field's parent (§12.7.3.1: `/FT`, `/Ff`,
    /// `/V`, `/DV`) and its own `/Parent`. Under a page's allowance the parent
    /// is read once for the page and only these entries are kept, so walking
    /// the chain does not charge for the rest of the dictionary (a long
    /// `/Kids`); what an annotation takes from it is charged by
    /// [`charge_inherited`].
    fn parent_fields(
        &self,
        reference: crate::object::ObjectRef,
    ) -> Option<std::rc::Rc<ParentFields>> {
        let build = |object: &Object| {
            let dict = object.as_dict()?;
            Some(std::rc::Rc::new(ParentFields {
                // A field type is a short name; a longer one is not read.
                ft: dict
                    .get("FT")
                    .and_then(|f| f.as_name())
                    .filter(|n| n.len() <= 127)
                    .map(str::to_string),
                ff: match dict.get("Ff") {
                    Some(Object::Integer(n)) => Some(*n as u32),
                    _ => None,
                },
                v: dict.get("V").cloned(),
                dv: dict.get("DV").cloned(),
                parent: dict.get("Parent").and_then(Object::as_reference),
            }))
        };
        if with_scope(|_| ()).is_none() {
            return build(&self.load_object(reference).ok()?);
        }
        if let Some(cached) = with_scope(|b| b.parents.get(&reference).cloned())? {
            return cached;
        }
        if with_scope(|b| b.loaded_bytes > LOAD_CEILING)? {
            with_scope(ResolveBudget::refuse);
            return None;
        }
        let object = self.load_object(reference).ok();
        let size = object.as_ref().map_or(0, deep_size);
        let fields = object.as_ref().and_then(build);
        with_scope(|b| {
            b.loaded_bytes = b.loaded_bytes.saturating_add(size);
            b.parents.insert(reference, fields.clone());
        });
        fields
    }

    /// [`Self::load_object`], under the page's allowance while its
    /// annotations are being read: what an action, a file specification or a
    /// field's parent names is read once for the page and charged on every
    /// use.
    fn scoped_load(&self, reference: crate::object::ObjectRef) -> Result<Object> {
        if with_scope(|_| ()).is_none() {
            return self.load_object(reference);
        }
        self.resolve_cached(reference, false).ok_or_else(|| {
            crate::error::Error::InvalidPdf(format!(
                "{reference} is not read: it is missing or the page's annotations have no room \
                 for it"
            ))
        })
    }

    /// `value` resolved, and, when it is an array, each element resolved.
    fn resolve_elements(&self, value: &Object) -> Object {
        match self.resolve_within(value) {
            Object::Array(items) => {
                Object::Array(items.iter().map(|item| self.resolve_within(item)).collect())
            },
            other => other,
        }
    }

    /// Parse a single annotation object.
    fn parse_annotation(&self, annot_obj: &Object) -> Result<Annotation> {
        let raw_dict = annot_obj.as_dict().ok_or_else(|| {
            crate::error::Error::InvalidPdf("Annotation is not a dictionary".to_string())
        })?;
        let resolved = self.resolve_annotation_entries(raw_dict);
        let dict = &resolved;

        // Get annotation type and subtype
        let annotation_type = dict
            .get("Type")
            .and_then(|t| t.as_name())
            .unwrap_or("Unknown")
            .to_string();

        let subtype = dict
            .get("Subtype")
            .and_then(|s| s.as_name())
            .map(|s| s.to_string());

        // Parse subtype to enum
        let subtype_enum = subtype
            .as_deref()
            .map(AnnotationSubtype::from_pdf_name)
            .unwrap_or(AnnotationSubtype::Unknown);

        // Get contents (text)
        let contents = dict.get("Contents").and_then(|c| match c {
            Object::String(s) => Some(crate::text_string::decode_text_string(s)),
            _ => None,
        });

        // Get rectangle, normalised to lower-left then upper-right.
        //
        // ISO 32000-1:2008 §7.9.5: an annotation's /Rect may name either pair
        // of diagonally opposite corners. This field is public API, so handing
        // the file's ordering straight to a caller gives it a negative width
        // from a conforming document.
        let rect = dict.get("Rect").and_then(|r| match r {
            Object::Array(arr) if arr.len() == 4 => {
                let mut rect_arr = [0.0f64; 4];
                for (i, obj) in arr.iter().enumerate() {
                    rect_arr[i] = match obj {
                        Object::Integer(n) => *n as f64,
                        Object::Real(f) => *f,
                        _ => 0.0,
                    };
                }
                Some(crate::geometry::normalized_corners(
                    rect_arr[0],
                    rect_arr[1],
                    rect_arr[2],
                    rect_arr[3],
                ))
            },
            _ => None,
        });

        // Get author/title (T field)
        let author = dict.get("T").and_then(|t| match t {
            Object::String(s) => Some(crate::text_string::decode_text_string(s)),
            _ => None,
        });

        // Get creation date
        let creation_date = dict.get("CreationDate").and_then(|d| match d {
            Object::String(s) => Some(crate::text_string::decode_text_string(s)),
            _ => None,
        });

        // Get modification date (M entry)
        let modification_date = dict.get("M").and_then(|d| match d {
            Object::String(s) => Some(crate::text_string::decode_text_string(s)),
            _ => None,
        });

        // Get subject
        let subject = dict.get("Subj").and_then(|s| match s {
            Object::String(s) => Some(crate::text_string::decode_text_string(s)),
            _ => None,
        });

        // Get annotation flags (F entry)
        let flags = dict
            .get("F")
            .and_then(|f| match f {
                Object::Integer(n) => Some(AnnotationFlags::new(*n as u32)),
                _ => None,
            })
            .unwrap_or_default();

        // Get color (C entry)
        let color = Self::parse_number_array(dict.get("C"));

        // Get opacity (CA entry)
        let opacity = dict.get("CA").and_then(|o| match o {
            Object::Real(f) => Some(*f),
            Object::Integer(n) => Some(*n as f64),
            _ => None,
        });

        // Get border (Border entry)
        let border = dict.get("Border").and_then(|b| match b {
            Object::Array(arr) if arr.len() >= 3 => {
                let mut border_arr = [0.0; 3];
                for (i, obj) in arr.iter().take(3).enumerate() {
                    border_arr[i] = match obj {
                        Object::Integer(n) => *n as f64,
                        Object::Real(f) => *f,
                        _ => 0.0,
                    };
                }
                Some(border_arr)
            },
            _ => None,
        });

        // Border style: /BS supersedes /Border (Table 164); a /Border with a
        // fourth element, a dash array, is dashed.
        let border_style = dict
            .get("BS")
            .map(|bs| self.resolve_obj_ref(bs))
            .and_then(|bs| crate::extractors::forms::FormExtractor::parse_border_style(&bs))
            .or_else(|| {
                let arr = dict.get("Border")?.as_array()?;
                let num = |o: &Object| match o {
                    Object::Integer(n) => Some(*n as f32),
                    Object::Real(f) => Some(*f as f32),
                    _ => None,
                };
                let width = arr.get(2).and_then(num)?;
                let dash_array: Option<Vec<f32>> = arr
                    .get(3)
                    .and_then(|d| d.as_array())
                    .map(|d| d.iter().filter_map(num).collect());
                Some(crate::extractors::forms::BorderStyle {
                    width,
                    style: if dash_array.is_some() {
                        crate::extractors::forms::BorderStyleType::Dashed
                    } else {
                        crate::extractors::forms::BorderStyleType::Solid
                    },
                    dash_array,
                })
            });

        // Get interior color (IC entry) for closed shapes
        let interior_color = Self::parse_number_array(dict.get("IC"));

        // Parse QuadPoints for text-markup annotations **and for links**.
        //
        // `/Link` is not a text-markup subtype, so a link's `/QuadPoints` was
        // never read and the field stayed `None` — the rest of the crate had no
        // way to know the annotation covers two disjoint quadrilaterals, and
        // fell back to the single `/Rect` bounding both of them.
        //
        // Table 173 (`pdf.md:26700`) defines the entry for links: "An array of
        // 8 x n numbers specifying the coordinates of n quadrilaterals in
        // default user space that comprise the region in which the link should
        // be activated. … **If this entry is not present** or the conforming
        // reader does not recognize it, the region specified by the **Rect**
        // entry should be used." The fallback is conditioned on absence, so
        // ignoring a supplied `/QuadPoints` is not a heuristic choice — it
        // discards the region the file specified.
        //
        // §14.8.4.4.2 (`pdf.md:37958`) says the same from the tagging side: a
        // link whose span "wraps from the end of one line to the beginning of
        // another" **"shall use the QuadPoint entry to denote the active areas
        // on the page."**
        //
        // Table 192: a redaction's /QuadPoints, when present, are the
        // regions to remove, rather than its /Rect.
        let quad_points = if subtype_enum.is_text_markup()
            || matches!(subtype_enum, AnnotationSubtype::Link | AnnotationSubtype::Redact)
        {
            Self::parse_quad_points(dict.get("QuadPoints"))
        } else {
            None
        };

        // Parse link-specific fields if this is a Link annotation
        // Table 173: a link has a destination or an action; Table 188 gives
        // a widget the same /A.
        let (destination, action) = match subtype_enum {
            AnnotationSubtype::Link => {
                let dest = dict
                    .get("Dest")
                    .and_then(|d| match self.parse_destination(d) {
                        Ok(dest) => Some(dest),
                        Err(e) => {
                            self.push_structured_warning(crate::extractors::warnings::Warning {
                                category:
                                    crate::extractors::warnings::WarningCategory::SpecViolation,
                                page: None,
                                message: format!(
                                "a link's /Dest is not a usable destination and is dropped: {e}"
                            ),
                                spec_section: Some("12.3.2"),
                            });
                            None
                        },
                    });
                let act = dict
                    .get("A")
                    .and_then(|a| self.parse_action_reporting(a, "a link's /A"));
                (dest, act)
            },
            AnnotationSubtype::Widget => (
                None,
                dict.get("A")
                    .and_then(|a| self.parse_action_reporting(a, "a widget's /A")),
            ),
            _ => (None, None),
        };
        let (uri_is_map, new_window) = dict
            .get("A")
            .filter(|_| subtype_enum == AnnotationSubtype::Link)
            .map_or((false, None), |a| self.action_window_flags(a));
        let text = |key: &str| match dict.get(key) {
            Some(Object::String(s)) => Some(crate::text_string::decode_text_string(s)),
            _ => None,
        };
        let name = text("NM");
        let popup = dict.get("Popup").and_then(|p| p.as_reference());
        let in_reply_to = dict.get("IRT").and_then(|r| r.as_reference());
        let reply_type = in_reply_to.map(|_| {
            dict.get("RT")
                .and_then(|r| r.as_name())
                .map_or_else(Default::default, crate::annotation_types::ReplyType::from_pdf_name)
        });
        // Table 171: /State and /StateModel each default from the other.
        let (state, state_model) = match (text("State"), text("StateModel")) {
            (Some(state), Some(model)) => (Some(state), Some(model)),
            (Some(state), None) => {
                let model = if matches!(state.as_str(), "Marked" | "Unmarked") {
                    "Marked"
                } else {
                    "Review"
                };
                (Some(state), Some(model.to_string()))
            },
            (None, Some(model)) => {
                let state = if model == "Marked" {
                    "Unmarked"
                } else {
                    "None"
                };
                (Some(state.to_string()), Some(model))
            },
            (None, None) => (None, None),
        };
        let additional_actions = self.additional_actions_of(dict.get("AA"));
        let subtype_entries =
            self.subtype_entries(dict.get("Subtype").and_then(|s| s.as_name()), dict);
        // A link's action names a file (GoToR, GoToE, Launch); a file
        // attachment's /FS is the file itself (Table 184).
        let file_specification = if subtype_enum == AnnotationSubtype::FileAttachment {
            dict.get("FS").and_then(|f| self.file_specification_of(f))
        } else {
            dict.get("A")
                .filter(|_| subtype_enum == AnnotationSubtype::Link)
                .and_then(|a| self.action_file_specification(a))
        };

        // Parse Widget-specific fields if this is a Widget annotation
        let (field_type, field_name, field_value, default_value, field_flags, options, _as) =
            if subtype_enum == AnnotationSubtype::Widget {
                self.parse_widget_fields(dict)
            } else {
                (None, None, None, None, None, None, None)
            };

        // `/AS` belongs to **every** annotation, not just `/Widget`.
        //
        // Table 164 (`pdf.md:26084`) lists it among the entries "common to all
        // annotation dictionaries", and the table's own scope sentence
        // (`pdf.md:26053`) says so in prose: "Table 164 shows the required and
        // optional entries that are **common to all annotation dictionaries**."
        // It is not in Table 188, which holds the widget-specific ones. §12.5.5
        // (`pdf.md:26333`) confirms the construct is general: "Each entry in the
        // appearance dictionary may contain either a single appearance stream or
        // an *appearance subdictionary*."
        //
        // Reading it inside `parse_widget_fields` meant a `/Square` or `/Stamp`
        // whose `/AP /N` is a state subdictionary rendered nothing — and the
        // renderer's own log line blamed the file ("the annotation has no /AS")
        // when in fact the parser had refused to read it.
        let appearance_state = dict
            .get("AS")
            .and_then(|a| a.as_name())
            .map(|s| s.to_string());

        Ok(Annotation {
            annotation_type,
            subtype,
            subtype_enum,
            contents,
            rect,
            author,
            creation_date,
            modification_date,
            subject,
            destination,
            action,
            uri_is_map,
            new_window,
            file_specification,
            name,
            popup,
            in_reply_to,
            reply_type,
            state,
            state_model,
            additional_actions,
            subtype_entries,
            border_style,
            quad_points,
            color,
            opacity,
            flags,
            border,
            interior_color,
            field_type,
            field_name,
            field_value,
            default_value,
            field_flags,
            options,
            appearance_state,
            markup_3d: markup_3d(dict, &|o| self.resolve_object(o).ok()),
            raw_dict: Some(raw_dict.clone()),
        })
    }

    /// Parse Widget annotation fields (form fields).
    ///
    /// PDF Spec: ISO 32000-1:2008, Section 12.7 (Interactive Forms)
    fn parse_widget_fields(
        &self,
        dict: &std::collections::HashMap<String, Object>,
    ) -> (
        Option<WidgetFieldType>,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<u32>,
        Option<Vec<String>>,
        Option<String>,
    ) {
        // Get field type (FT entry)
        let mut ft = dict
            .get("FT")
            .and_then(|f| f.as_name())
            .map(|s| s.to_string());

        // Get field flags (Ff entry)
        let mut field_flags = dict.get("Ff").and_then(|f| match f {
            Object::Integer(n) => Some(*n as u32),
            _ => None,
        });

        // Get field value (V entry)
        let mut field_value = Self::parse_string_value(dict.get("V"));

        // Get default value (DV entry)
        let mut default_value = Self::parse_string_value(dict.get("DV"));

        // Walk up /Parent chain to inherit missing fields (PDF spec 12.7.3.1)
        if ft.is_none() || field_flags.is_none() || field_value.is_none() || default_value.is_none()
        {
            let mut parent_ref = dict.get("Parent").and_then(|p| {
                if let Object::Reference(r) = p {
                    Some(*r)
                } else {
                    None
                }
            });
            let mut depth = 0;
            while let Some(pref) = parent_ref {
                if depth >= 10 {
                    break;
                }
                depth += 1;
                set_key("Parent");
                let Some(parent) = self.parent_fields(pref) else {
                    break;
                };
                if ft.is_none() {
                    ft = parent.ft.clone();
                }
                if field_flags.is_none() {
                    field_flags = parent.ff;
                }
                if field_value.is_none() {
                    set_key("V");
                    field_value = parent
                        .v
                        .as_ref()
                        .filter(|v| charge_inherited(v))
                        .and_then(|v| Self::parse_string_value(Some(v)));
                }
                if default_value.is_none() {
                    set_key("DV");
                    default_value = parent
                        .dv
                        .as_ref()
                        .filter(|v| charge_inherited(v))
                        .and_then(|v| Self::parse_string_value(Some(v)));
                }
                parent_ref = parent.parent;
            }
        }

        // Get field name (T entry)
        let field_name = dict.get("T").and_then(|t| match t {
            Object::String(s) => Some(crate::text_string::decode_text_string(s)),
            _ => None,
        });

        // Get appearance state (AS entry) for checkboxes/radios
        let appearance_state = dict
            .get("AS")
            .and_then(|a| a.as_name())
            .map(|s| s.to_string());

        // Get options (Opt entry) for choice fields
        let options = Self::parse_options_array(dict.get("Opt"));

        // Determine field type
        let field_type = match ft.as_deref() {
            Some("Tx") => Some(WidgetFieldType::Text),
            Some("Btn") => {
                // Button field — checkbox, radio, or push button, per
                // ISO 32000-1:2008 Table 226 (docs/spec/pdf.md:29082). Bit
                // positions there are 1-BASED: NoToggleToOff is 15, Radio is
                // **16** (`1 << 15`) and Pushbutton is **17** (`1 << 16`).
                //
                // These were read swapped — Radio tested `1 << 16` and
                // Pushbutton `1 << 15` — so a radio group reported as a push
                // button and a push button as a radio. The writer had the same
                // table exact all along in `ButtonFieldFlags`; the reader and
                // the writer disagreeing about one table was the defect, so the
                // reader now uses the writer's constants rather than a second
                // set of literals that can drift again.
                //
                // Pushbutton is tested first because Table 226 says Radio "may
                // be set only if the Pushbutton flag is clear": a field with
                // both is malformed, and this makes the resolution explicit
                // instead of a consequence of branch order.
                use crate::writer::form_fields::ButtonFieldFlags;
                let ff = ButtonFieldFlags::from_bits_truncate(field_flags.unwrap_or(0));
                if ff.contains(ButtonFieldFlags::PUSHBUTTON) {
                    Some(WidgetFieldType::Button)
                } else if ff.contains(ButtonFieldFlags::RADIO) {
                    Some(WidgetFieldType::Radio {
                        selected: appearance_state.clone(),
                    })
                } else {
                    // Checkbox
                    let checked = appearance_state
                        .as_deref()
                        .map(|s| s != "Off" && !s.is_empty())
                        .unwrap_or(false);
                    Some(WidgetFieldType::Checkbox { checked })
                }
            },
            Some("Ch") => {
                // Choice field
                Some(WidgetFieldType::Choice {
                    options: options.clone().unwrap_or_default(),
                    selected: field_value.clone(),
                })
            },
            Some("Sig") => Some(WidgetFieldType::Signature),
            _ => None,
        };

        (
            field_type,
            field_name,
            field_value,
            default_value,
            field_flags,
            options,
            appearance_state,
        )
    }

    /// Parse a string value from various PDF object types.
    fn parse_string_value(obj: Option<&Object>) -> Option<String> {
        match obj {
            Some(Object::String(s)) => Some(crate::text_string::decode_text_string(s)),
            Some(Object::Name(n)) => Some(n.clone()),
            Some(Object::Integer(i)) => Some(i.to_string()),
            Some(Object::Real(f)) => Some(f.to_string()),
            _ => None,
        }
    }

    /// Parse options array for choice fields.
    fn parse_options_array(obj: Option<&Object>) -> Option<Vec<String>> {
        match obj {
            Some(Object::Array(arr)) if !arr.is_empty() => {
                let opts: Vec<String> = arr
                    .iter()
                    .filter_map(|o| match o {
                        Object::String(s) => Some(crate::text_string::decode_text_string(s)),
                        Object::Name(n) => Some(n.clone()),
                        Object::Array(inner) if !inner.is_empty() => {
                            // Option can be [export_value, display_value]
                            inner.first().and_then(|first| match first {
                                Object::String(s) => {
                                    Some(crate::text_string::decode_text_string(s))
                                },
                                _ => None,
                            })
                        },
                        _ => None,
                    })
                    .collect();
                if opts.is_empty() {
                    None
                } else {
                    Some(opts)
                }
            },
            _ => None,
        }
    }

    /// Parse an array of numbers (for color, etc.)
    fn parse_number_array(obj: Option<&Object>) -> Option<Vec<f64>> {
        match obj {
            Some(Object::Array(arr)) if !arr.is_empty() => {
                let nums: Vec<f64> = arr
                    .iter()
                    .filter_map(|o| match o {
                        Object::Integer(n) => Some(*n as f64),
                        Object::Real(f) => Some(*f),
                        _ => None,
                    })
                    .collect();
                if nums.is_empty() {
                    None
                } else {
                    Some(nums)
                }
            },
            _ => None,
        }
    }

    /// Parse QuadPoints array into groups of 8 values.
    ///
    /// QuadPoints are 8 values per quad: x1,y1, x2,y2, x3,y3, x4,y4
    fn parse_quad_points(obj: Option<&Object>) -> Option<Vec<[f64; 8]>> {
        match obj {
            Some(Object::Array(arr)) if arr.len() >= 8 => {
                let nums: Vec<f64> = arr
                    .iter()
                    .filter_map(|o| match o {
                        Object::Integer(n) => Some(*n as f64),
                        Object::Real(f) => Some(*f),
                        _ => None,
                    })
                    .collect();

                // Group into 8-value quads
                let quads: Vec<[f64; 8]> = nums
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|chunk| {
                        let mut quad = [0.0; 8];
                        quad.copy_from_slice(chunk);
                        quad
                    })
                    .collect();

                if quads.is_empty() {
                    None
                } else {
                    Some(quads)
                }
            },
            _ => None,
        }
    }

    /// Parse a destination object.
    ///
    /// PDF Spec: ISO 32000-1:2008, Section 12.3.2 - Destinations
    fn parse_destination(&self, dest_obj: &Object) -> Result<LinkDestination> {
        self.parse_destination_at(dest_obj, 0)
    }

    /// [`Self::parse_destination`], `steps` references in. Objects that refer
    /// back to one another would otherwise be followed until the stack ran
    /// out; a real destination is one reference away.
    fn parse_destination_at(&self, dest_obj: &Object, steps: usize) -> Result<LinkDestination> {
        const MAX_DESTINATION_STEPS: usize = 16;
        if steps > MAX_DESTINATION_STEPS {
            return Err(crate::error::Error::InvalidPdf(format!(
                "destination not resolved after {MAX_DESTINATION_STEPS} references"
            )));
        }
        match dest_obj {
            // Named destination (string or name)
            // §12.3.2.3: a named destination's string may be a text string
            // (§7.9.2.2), UTF-16BE with a byte order mark included.
            Object::String(s) => {
                Ok(LinkDestination::Named(crate::text_string::decode_text_string(s)))
            },
            Object::Name(n) => Ok(LinkDestination::Named(n.clone())),
            // Explicit destination array: [page /FitType ...]
            Object::Array(arr) if !arr.is_empty() => {
                // First element is page reference or page number
                // ISO 32000-1:2008 §12.3.2.2: the first element is the target
                // page. An indirect reference names the page OBJECT, and the
                // destination's page is its 0-based POSITION in the page tree —
                // the two are unrelated numbers. This returned `r.id`, so a link
                // to page 2 whose page object is number 6 reported page 6
                //. An integer first element is already a 0-based page
                // number (the remote-destination form) and is kept as one.
                //
                // A reference that names no page in the tree cannot be resolved
                // to a position at all. Reporting 0 for it would be another
                // plausible-but-wrong target, so it is reported as a warning
                // first; `page` then carries 0 as the only value the type
                // admits, and the warning is what says it means nothing.
                let page = match &arr[0] {
                    Object::Integer(n) => *n as u32,
                    Object::Reference(r) => match self.page_index_of_ref(*r) {
                        Some(idx) => idx as u32,
                        None => {
                            self.push_structured_warning(crate::extractors::warnings::Warning {
                                category:
                                    crate::extractors::warnings::WarningCategory::SpecViolation,
                                page: None,
                                message: format!(
                                    "link destination names {r}, which is not a page in this                                      document's page tree; its destination page is unknown"
                                ),
                                spec_section: Some("12.3.2.2"),
                            });
                            0
                        },
                    },
                    _ => 0,
                };

                // Second element is fit type
                let fit_type = if arr.len() > 1 {
                    arr[1].as_name().unwrap_or("Fit").to_string()
                } else {
                    "Fit".to_string()
                };

                // Remaining elements are parameters
                let params: Vec<Option<f32>> = arr
                    .iter()
                    .skip(2)
                    .map(|obj| match obj {
                        Object::Integer(i) => Some(*i as f32),
                        Object::Real(r) => Some(*r as f32),
                        _ => None,
                    })
                    .collect();

                Ok(LinkDestination::Explicit {
                    page,
                    fit_type,
                    params,
                })
            },
            Object::Reference(r) => {
                // Indirect destination - load and parse
                let dest_loaded = self.load_object(*r)?;
                self.parse_destination_at(&dest_loaded, steps + 1)
            },
            _ => Err(crate::error::Error::InvalidPdf("Invalid destination format".to_string())),
        }
    }

    /// Parse an action dictionary.
    ///
    /// PDF Spec: ISO 32000-1:2008, Section 12.6 - Actions
    fn action_window_flags(&self, action_obj: &Object) -> (bool, Option<bool>) {
        let action = match action_obj {
            Object::Reference(r) => match self.load_object(*r) {
                Ok(obj) => obj,
                Err(_) => return (false, None),
            },
            other => other.clone(),
        };
        let Some(dict) = action.as_dict() else {
            return (false, None);
        };
        let flag = |key: &str| match dict.get(key) {
            Some(Object::Boolean(b)) => Some(*b),
            _ => None,
        };
        let kind = dict.get("S").and_then(|s| s.as_name());
        let is_map = kind == Some("URI") && flag("IsMap") == Some(true);
        let new_window = if matches!(kind, Some("GoToR" | "Launch" | "GoToE")) {
            flag("NewWindow")
        } else {
            None
        };
        (is_map, new_window)
    }

    /// The file a GoToR, GoToE or Launch action's `/F` names (§7.11).
    fn action_file_specification(
        &self,
        action_obj: &Object,
    ) -> Option<crate::file_spec::FileSpecification> {
        let action = self.resolve_for_file_spec(action_obj)?;
        let dict = action.as_dict()?;
        let kind = dict.get("S").and_then(|s| s.as_name());
        if !matches!(kind, Some("GoToR" | "Launch" | "GoToE")) {
            return None;
        }
        self.file_specification_of(dict.get("F")?)
    }

    /// Read a file specification string or dictionary, resolving indirect
    /// entries.
    fn file_specification_of(&self, obj: &Object) -> Option<crate::file_spec::FileSpecification> {
        let obj = self.resolve_for_file_spec(obj)?;
        crate::file_spec::FileSpecification::from_object(&obj, |o| self.resolve_for_file_spec(o))
    }

    /// The trigger events of an `/AA` additional-actions dictionary
    /// (Tables 194-197) and their actions, in trigger-name order. A trigger
    /// whose action cannot be read is left out.
    pub(crate) fn additional_actions_of(&self, aa: Option<&Object>) -> Vec<(String, LinkAction)> {
        let Some(aa) = aa.and_then(|a| self.resolve_for_file_spec(a)) else {
            return Vec::new();
        };
        let Some(aa) = aa.as_dict() else {
            return Vec::new();
        };
        let mut actions: Vec<(String, LinkAction)> = aa
            .iter()
            .filter_map(|(trigger, action)| {
                self.parse_action(action)
                    .ok()
                    .map(|action| (trigger.clone(), action))
            })
            .collect();
        actions.sort_by(|a, b| a.0.cmp(&b.0));
        actions
    }

    /// A page's trigger events (`/AA`, Table 195: `/O` opened, `/C`
    /// closed) and their actions.
    pub fn page_additional_actions(&self, page_index: usize) -> Result<Vec<(String, LinkAction)>> {
        self.require_strings_readable()?;
        let page = self.page_object(page_index)?;
        Ok(self.additional_actions_of(page.as_dict().and_then(|d| d.get("AA"))))
    }

    /// The document's trigger events (the catalog's `/AA`, Table 197:
    /// `/WC`, `/WS`, `/DS`, `/WP`, `/DP`) and their actions.
    pub fn document_additional_actions(&self) -> Result<Vec<(String, LinkAction)>> {
        self.require_strings_readable()?;
        let catalog = self.catalog()?;
        Ok(self.additional_actions_of(catalog.as_dict().and_then(|d| d.get("AA"))))
    }

    /// What the document does when opened (the catalog's `/OpenAction`,
    /// Table 28): a destination or an action. `None` when it has none.
    pub fn open_action(&self) -> Result<Option<OpenAction>> {
        self.require_strings_readable()?;
        let catalog = self.catalog()?;
        let Some(open) = catalog
            .as_dict()
            .and_then(|d| d.get("OpenAction"))
            .and_then(|o| self.resolve_for_file_spec(o))
        else {
            return Ok(None);
        };
        Ok(match open {
            Object::Dictionary(_) => Some(OpenAction::Action(self.parse_action(&open)?)),
            other => Some(OpenAction::Destination(self.parse_destination(&other)?)),
        })
    }

    /// The entries particular to an annotation's subtype (§12.5.6), with
    /// their defaults; `None` for a subtype without modelled entries.
    fn subtype_entries(
        &self,
        subtype: Option<&str>,
        dict: &std::collections::HashMap<String, Object>,
    ) -> Option<SubtypeEntries> {
        let resolved = |key: &str| {
            set_key(key);
            dict.get(key).and_then(|o| self.resolve_for_file_spec(o))
        };
        let load = |o: &Object| self.load_one_level(o);
        let name = |key: &str, default: &str| {
            resolved(key)
                .and_then(|o| o.as_name().map(str::to_string))
                .unwrap_or_else(|| default.to_string())
        };
        let text = |key: &str| match resolved(key) {
            Some(Object::String(s)) => Some(crate::text_string::decode_text_string(&s)),
            _ => None,
        };
        let number = |key: &str| match resolved(key) {
            Some(Object::Integer(i)) => Some(i as f64),
            Some(Object::Real(r)) => Some(r),
            _ => None,
        };
        let numbers =
            |key: &str| Self::parse_number_array(resolved(key).as_ref()).unwrap_or_default();
        let four = |key: &str| <[f64; 4]>::try_from(numbers(key)).ok();
        Some(match subtype? {
            "FreeText" => SubtypeEntries::FreeText {
                default_appearance: text("DA"),
                quadding: resolved("Q").and_then(|q| q.as_integer()).unwrap_or(0),
                rich_text: self.action_script(dict.get("RC"), "RC"),
                default_style: text("DS"),
                callout: numbers("CL"),
                intent: resolved("IT").and_then(|i| i.as_name().map(str::to_string)),
                border_effect: match resolved("BE") {
                    Some(Object::Dictionary(be)) => Some(BorderEffect {
                        style: be
                            .get("S")
                            .and_then(|s| s.as_name())
                            .unwrap_or("S")
                            .to_string(),
                        intensity: match be.get("I") {
                            Some(Object::Integer(i)) => *i as f64,
                            Some(Object::Real(r)) => *r,
                            _ => 0.0,
                        },
                    }),
                    _ => None,
                },
                rect_differences: four("RD"),
                line_ending: name("LE", "None"),
            },
            "Line" => {
                let endings: Vec<String> = match resolved("LE") {
                    Some(Object::Array(a)) => a
                        .iter()
                        .map(|e| e.as_name().unwrap_or("None").to_string())
                        .collect(),
                    _ => Vec::new(),
                };
                let ending = |i: usize| {
                    endings
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| "None".to_string())
                };
                let offset = numbers("CO");
                SubtypeEntries::Line {
                    points: four("L"),
                    line_endings: [ending(0), ending(1)],
                    leader_length: number("LL").unwrap_or(0.0),
                    leader_extension: number("LLE").unwrap_or(0.0),
                    leader_offset: number("LLO").unwrap_or(0.0),
                    caption: matches!(resolved("Cap"), Some(Object::Boolean(true))),
                    caption_position: name("CP", "Inline"),
                    caption_offset: match offset.as_slice() {
                        [h, v] => [*h, *v],
                        _ => [0.0, 0.0],
                    },
                    intent: resolved("IT").and_then(|i| i.as_name().map(str::to_string)),
                    measure: dict.get("Measure").and_then(|m| m.as_reference()),
                }
            },
            "Link" => SubtypeEntries::Link {
                highlight: name("H", "I"),
                previous_uri_action: dict
                    .get("PA")
                    .and_then(|a| self.parse_action_reporting(a, "a link's /PA")),
            },
            "Text" => SubtypeEntries::Text {
                icon: name("Name", "Note"),
            },
            "FileAttachment" => SubtypeEntries::FileAttachment {
                icon: name("Name", "PushPin"),
            },
            "Sound" => SubtypeEntries::Sound {
                sound: dict.get("Sound").and_then(|s| s.as_reference()),
                params: resolved("Sound").and_then(|s| {
                    s.as_dict()
                        .map(|d| crate::multimedia::sound_params(d, &load))
                }),
                icon: name("Name", "Speaker"),
            },
            "Movie" => {
                let movie = resolved("Movie");
                let activation = resolved("A");
                SubtypeEntries::Movie {
                    title: text("T"),
                    movie_info: movie
                        .as_ref()
                        .and_then(|m| m.as_dict())
                        .map(|d| Box::new(crate::multimedia::movie_info(d, &load))),
                    activation_info: crate::multimedia::movie_activation(activation.clone(), &load)
                        .map(Box::new),
                    movie,
                    activation,
                }
            },
            "Screen" => SubtypeEntries::Screen {
                title: text("T"),
                action: dict
                    .get("A")
                    .and_then(|a| self.parse_action_reporting(a, "an annotation's /A")),
                appearance_characteristics: resolved("MK"),
            },
            "Redact" => SubtypeEntries::Redact {
                overlay: dict.get("RO").and_then(|o| o.as_reference()),
                overlay_text: text("OverlayText"),
                repeat: matches!(resolved("Repeat"), Some(Object::Boolean(true))),
                default_appearance: text("DA"),
                quadding: resolved("Q").and_then(|q| q.as_integer()).unwrap_or(0),
            },
            "3D" => SubtypeEntries::ThreeD {
                artwork: dict.get("3DD").and_then(|d| d.as_reference()),
                view: resolved("3DV"),
                activation: resolved("3DA"),
                interactive: !matches!(resolved("3DI"), Some(Object::Boolean(false))),
                view_box: four("3DB"),
            },
            _ => return None,
        })
    }

    /// An action's `/F` file specification, as text (§7.11).
    fn action_file(&self, dict: &std::collections::HashMap<String, Object>) -> Option<String> {
        dict.get("F")
            .and_then(|f| self.file_specification_of(f))
            .map(|spec| spec.name().to_string())
    }

    /// A `/JS` script: a text string, or a stream of text (§12.6.4.16).
    fn action_script(&self, obj: Option<&Object>, key: &str) -> Option<String> {
        match obj? {
            Object::String(s) => Some(crate::text_string::decode_text_string(s)),
            Object::Reference(r) => {
                // Under a page's allowance a stream is read and decoded once
                // for the page, and every use is charged the decoded size.
                if with_scope(|_| ()).is_some() {
                    set_key(key);
                    return match self.resolve_cached(*r, true)? {
                        Object::String(s) => Some(crate::text_string::decode_text_string(&s)),
                        _ => None,
                    };
                }
                let object = self.load_object(*r).ok()?;
                match &object {
                    Object::String(s) => Some(crate::text_string::decode_text_string(s)),
                    Object::Stream { .. } => self
                        .decode_stream_with_encryption(&object, *r)
                        .ok()
                        .map(|bytes| crate::text_string::decode_text_string(&bytes)),
                    _ => None,
                }
            },
            _ => None,
        }
    }

    fn resolve_for_file_spec(&self, obj: &Object) -> Option<Object> {
        match obj {
            Object::Reference(r) => self.scoped_load(*r).ok(),
            other => Some(other.clone()),
        }
    }

    /// `o` resolved one level: a reference to the object it names (`None`
    /// when that cannot be loaded), anything else to itself.
    fn load_one_level(&self, o: &Object) -> Option<Object> {
        match o {
            Object::Reference(r) => self.scoped_load(*r).ok(),
            other => Some(other.clone()),
        }
    }

    /// [`Self::parse_action`] for an action the reader may skip: one that
    /// does not parse — no /S, a required entry missing (§12.6.2, Table 193
    /// and the tables of each type) — is dropped with a structured warning
    /// naming where it was and why, never silently.
    fn parse_action_reporting(&self, action_obj: &Object, context: &str) -> Option<LinkAction> {
        // The entry that holds the action: "a link's /PA" is /PA.
        set_key(context.rsplit('/').next().unwrap_or(context));
        match self.parse_action(action_obj) {
            Ok(action) => Some(action),
            Err(e) => {
                self.push_structured_warning(crate::extractors::warnings::Warning {
                    category: crate::extractors::warnings::WarningCategory::SpecViolation,
                    page: None,
                    message: format!("{context} is not a usable action and is dropped: {e}"),
                    spec_section: Some("12.6.2"),
                });
                None
            },
        }
    }

    fn parse_action(&self, action_obj: &Object) -> Result<LinkAction> {
        // Resolve reference if needed
        let action = if let Object::Reference(r) = action_obj {
            self.scoped_load(*r)?
        } else {
            action_obj.clone()
        };

        let dict = action.as_dict().ok_or_else(|| {
            crate::error::Error::InvalidPdf("Action is not a dictionary".to_string())
        })?;

        // Get action type (/S field)
        let action_type = dict.get("S").and_then(|s| s.as_name()).ok_or_else(|| {
            crate::error::Error::InvalidPdf("Action missing /S field".to_string())
        })?;

        match action_type {
            "URI" => {
                // URI action - extract URL
                let uri = dict
                    .get("URI")
                    .and_then(|u| match u {
                        Object::String(s) => Some(String::from_utf8_lossy(s).to_string()),
                        _ => None,
                    })
                    .ok_or_else(|| {
                        crate::error::Error::InvalidPdf("URI action missing /URI field".to_string())
                    })?;

                Ok(LinkAction::Uri(uri))
            },
            "GoTo" => {
                // GoTo action - navigate within document
                let dest_obj = dict.get("D").ok_or_else(|| {
                    crate::error::Error::InvalidPdf("GoTo action missing /D field".to_string())
                })?;

                let destination = self.parse_destination(dest_obj)?;
                Ok(LinkAction::GoTo(destination))
            },
            "GoToR" => {
                // GoToR action - navigate to remote document
                // §7.11.3: the dictionary's /UF, else /F, else a platform
                // entry; under /FS /URL, /F is a URL.
                let file = dict
                    .get("F")
                    .and_then(|f| self.file_specification_of(f))
                    .map(|spec| spec.name().to_string())
                    .ok_or_else(|| {
                        crate::error::Error::InvalidPdf("GoToR action missing /F field".to_string())
                    })?;

                let destination = dict.get("D").and_then(|d| self.parse_destination(d).ok());

                Ok(LinkAction::GoToRemote { file, destination })
            },
            "GoToE" => {
                let mut target = Vec::new();
                let mut next = dict.get("T").and_then(|t| self.resolve_for_file_spec(t));
                // Table 202's /T nests; a cycle or a runaway chain stops.
                while let Some(step) = next.take().filter(|_| target.len() < 32) {
                    let Some(step) = step.as_dict() else { break };
                    target.push(EmbeddedTarget {
                        parent: step.get("R").and_then(|r| r.as_name()) == Some("P"),
                        name: step
                            .get("N")
                            .and_then(|n| n.as_string())
                            .map(crate::text_string::decode_text_string),
                        page: step.get("P").and_then(action_target),
                        annotation: step.get("A").and_then(action_target),
                    });
                    next = step.get("T").and_then(|t| self.resolve_for_file_spec(t));
                }
                Ok(LinkAction::GoToEmbedded {
                    file: self.action_file(dict),
                    destination: dict.get("D").and_then(|d| self.parse_destination(d).ok()),
                    target,
                })
            },
            "Launch" => Ok(LinkAction::Launch {
                file: self.action_file(dict),
            }),
            "Thread" => Ok(LinkAction::Thread {
                file: self.action_file(dict),
                thread: dict.get("D").and_then(action_target),
                bead: dict.get("B").and_then(action_target),
            }),
            "Named" => dict
                .get("N")
                .and_then(|n| n.as_name())
                .map(|n| LinkAction::Named(n.to_string()))
                .ok_or_else(|| {
                    crate::error::Error::InvalidPdf("Named action missing /N".to_string())
                }),
            "JavaScript" => self
                .action_script(dict.get("JS"), "JS")
                .map(LinkAction::JavaScript)
                .ok_or_else(|| {
                    crate::error::Error::InvalidPdf("JavaScript action missing /JS".to_string())
                }),
            "Hide" => Ok(LinkAction::Hide {
                targets: action_targets(dict.get("T")),
                hide: !matches!(dict.get("H"), Some(Object::Boolean(false))),
            }),
            "SubmitForm" => Ok(LinkAction::SubmitForm {
                url: self.action_file(dict),
                fields: action_targets(dict.get("Fields")),
                flags: action_flags(dict),
            }),
            "ResetForm" => Ok(LinkAction::ResetForm {
                fields: action_targets(dict.get("Fields")),
                flags: action_flags(dict),
            }),
            "ImportData" => Ok(LinkAction::ImportData {
                file: self.action_file(dict),
            }),
            "SetOCGState" => {
                let mut state: Vec<(String, Vec<crate::object::ObjectRef>)> = Vec::new();
                let entries = dict
                    .get("State")
                    .and_then(|s| self.resolve_for_file_spec(s));
                for entry in entries
                    .as_ref()
                    .and_then(|e| e.as_array())
                    .into_iter()
                    .flatten()
                {
                    match entry {
                        Object::Name(op) => state.push((op.clone(), Vec::new())),
                        Object::Reference(group) => {
                            if let Some((_, groups)) = state.last_mut() {
                                groups.push(*group);
                            }
                        },
                        _ => {},
                    }
                }
                Ok(LinkAction::SetOcgState {
                    state,
                    preserve_rb: !matches!(dict.get("PreserveRB"), Some(Object::Boolean(false))),
                })
            },
            "Rendition" => {
                let load = |o: &Object| self.load_one_level(o);
                let mut tree = crate::multimedia::TreeReader::new(&load);
                let rendition = dict.get("R").and_then(|r| tree.rendition(r)).map(Box::new);
                if let Some(why) = tree.cut.take() {
                    self.push_structured_warning(crate::extractors::warnings::Warning {
                        category: crate::extractors::warnings::WarningCategory::SpecViolation,
                        page: None,
                        message: format!("a rendition tree was read only in part: {why}"),
                        spec_section: Some("13.2.3"),
                    });
                }
                Ok(LinkAction::Rendition {
                    operation: dict.get("OP").and_then(|o| o.as_integer()),
                    annotation: dict.get("AN").and_then(|a| a.as_reference()),
                    javascript: self.action_script(dict.get("JS"), "JS"),
                    rendition,
                })
            },
            "Sound" => {
                let load = |o: &Object| self.load_one_level(o);
                let number = |key: &str, default: f64| match dict.get(key).and_then(&load) {
                    Some(Object::Integer(i)) => i as f64,
                    Some(Object::Real(r)) => r,
                    _ => default,
                };
                let flag = |key: &str| {
                    matches!(dict.get(key).and_then(&load), Some(Object::Boolean(true)))
                };
                Ok(LinkAction::Sound {
                    sound: dict.get("Sound").and_then(|s| s.as_reference()),
                    params: dict.get("Sound").and_then(&load).and_then(|s| {
                        s.as_dict()
                            .map(|d| crate::multimedia::sound_params(d, &load))
                    }),
                    volume: number("Volume", 1.0),
                    synchronous: flag("Synchronous"),
                    repeat: flag("Repeat"),
                    mix: flag("Mix"),
                })
            },
            "Movie" => {
                let load = |o: &Object| self.load_one_level(o);
                // Table 209: exactly one of /Annotation and /T names the
                // movie annotation.
                if dict.contains_key("Annotation") == dict.contains_key("T") {
                    self.push_structured_warning(crate::extractors::warnings::Warning {
                        category: crate::extractors::warnings::WarningCategory::SpecViolation,
                        page: None,
                        message: "a movie action must name its movie annotation by exactly one \
                                  of /Annotation and /T"
                            .to_string(),
                        spec_section: Some("12.6.4.9"),
                    });
                }
                Ok(LinkAction::Movie {
                    activation: crate::multimedia::movie_activation(
                        Some(Object::Dictionary(dict.clone())),
                        &load,
                    )
                    .map(Box::new),
                    annotation: dict.get("Annotation").and_then(|a| a.as_reference()),
                    title: match dict.get("T").and_then(&load) {
                        Some(Object::String(s)) => Some(crate::text_string::decode_text_string(&s)),
                        _ => None,
                    },
                    operation: dict
                        .get("Operation")
                        .and_then(&load)
                        .and_then(|o| o.as_name().map(str::to_string))
                        .unwrap_or_else(|| "Play".to_string()),
                })
            },
            other => {
                // Other action types (Trans, GoTo3DView, ...)
                Ok(LinkAction::Other {
                    action_type: other.to_string(),
                })
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_markup_3d_external_data() {
        use crate::object::ObjectRef;
        use std::collections::HashMap;
        let resolve = |o: &Object| Some(o.clone());
        let ex = |entries: Vec<(&str, Object)>| {
            let mut ex: HashMap<String, Object> = entries
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
            ex.insert("Type".into(), Object::Name("ExData".into()));
            let mut annot = HashMap::new();
            annot.insert("ExData".to_string(), Object::Dictionary(ex));
            annot
        };
        let r = |id| Object::Reference(ObjectRef { id, gen: 0 });
        let m = markup_3d(
            &ex(vec![
                ("Subtype", Object::Name("Markup3D".into())),
                ("3DA", r(5)),
                ("3DV", r(9)),
                ("MD5", Object::String(vec![7; 16])),
            ]),
            &resolve,
        )
        .unwrap();
        assert_eq!(m.annotation, Some(ObjectRef { id: 5, gen: 0 }));
        assert_eq!(m.view, Some(ObjectRef { id: 9, gen: 0 }));
        assert_eq!(m.md5, Some(vec![7; 16]));

        let m = markup_3d(
            &ex(vec![
                ("Subtype", Object::Name("Markup3D".into())),
                ("3DA", Object::String(b"model".to_vec())),
            ]),
            &resolve,
        )
        .unwrap();
        assert_eq!((m.annotation, m.annotation_name.as_deref()), (None, Some("model")));

        // Another kind of external data is not a 3D markup.
        let other = ex(vec![("Subtype", Object::Name("Other".into()))]);
        assert_eq!(markup_3d(&other, &resolve), None);
        assert_eq!(markup_3d(&HashMap::new(), &resolve), None);
    }

    #[test]
    fn test_annotation_creation() {
        let annot = Annotation {
            annotation_type: "Annot".to_string(),
            subtype: Some("Text".to_string()),
            subtype_enum: AnnotationSubtype::Text,
            contents: Some("This is a comment".to_string()),
            rect: Some([100.0, 200.0, 150.0, 250.0]),
            author: Some("John Doe".to_string()),
            creation_date: Some("D:20231030120000".to_string()),
            modification_date: None,
            subject: Some("Review".to_string()),
            destination: None,
            action: None,
            quad_points: None,
            color: None,
            opacity: None,
            flags: AnnotationFlags::empty(),
            border: None,
            interior_color: None,
            field_type: None,
            field_name: None,
            field_value: None,
            default_value: None,
            field_flags: None,
            options: None,
            appearance_state: None,
            markup_3d: None,
            raw_dict: None,
            uri_is_map: false,
            new_window: None,
            file_specification: None,
            name: None,
            popup: None,
            in_reply_to: None,
            reply_type: None,
            state: None,
            state_model: None,
            additional_actions: Vec::new(),
            subtype_entries: None,
            border_style: None,
        };

        assert_eq!(annot.annotation_type, "Annot");
        assert_eq!(annot.subtype, Some("Text".to_string()));
        assert_eq!(annot.subtype_enum, AnnotationSubtype::Text);
        assert_eq!(annot.contents, Some("This is a comment".to_string()));
        assert!(annot.rect.is_some());
    }

    #[test]
    fn test_highlight_annotation() {
        let annot = Annotation {
            annotation_type: "Annot".to_string(),
            subtype: Some("Highlight".to_string()),
            subtype_enum: AnnotationSubtype::Highlight,
            contents: Some("Highlighted text".to_string()),
            rect: Some([100.0, 700.0, 200.0, 720.0]),
            author: Some("Reviewer".to_string()),
            creation_date: None,
            modification_date: None,
            subject: None,
            destination: None,
            action: None,
            quad_points: Some(vec![[100.0, 700.0, 200.0, 700.0, 200.0, 720.0, 100.0, 720.0]]),
            color: Some(vec![1.0, 1.0, 0.0]), // Yellow
            opacity: Some(0.5),
            flags: AnnotationFlags::printable(),
            border: None,
            interior_color: None,
            field_type: None,
            field_name: None,
            field_value: None,
            default_value: None,
            field_flags: None,
            options: None,
            appearance_state: None,
            markup_3d: None,
            raw_dict: None,
            uri_is_map: false,
            new_window: None,
            file_specification: None,
            name: None,
            popup: None,
            in_reply_to: None,
            reply_type: None,
            state: None,
            state_model: None,
            additional_actions: Vec::new(),
            subtype_entries: None,
            border_style: None,
        };

        assert!(annot.subtype_enum.is_text_markup());
        assert!(annot.quad_points.is_some());
        assert_eq!(annot.quad_points.as_ref().unwrap().len(), 1);
        assert_eq!(annot.color, Some(vec![1.0, 1.0, 0.0]));
        assert_eq!(annot.opacity, Some(0.5));
        assert!(annot.flags.is_printable());
    }

    #[test]
    fn test_parse_number_array() {
        use crate::object::Object;

        // RGB color
        let arr = vec![Object::Real(1.0), Object::Real(0.5), Object::Real(0.0)];
        let result = PdfDocument::parse_number_array(Some(&Object::Array(arr)));
        assert_eq!(result, Some(vec![1.0, 0.5, 0.0]));

        // Mixed integers and reals
        let arr2 = vec![Object::Integer(1), Object::Real(0.5)];
        let result2 = PdfDocument::parse_number_array(Some(&Object::Array(arr2)));
        assert_eq!(result2, Some(vec![1.0, 0.5]));

        // None
        let result3 = PdfDocument::parse_number_array(None);
        assert!(result3.is_none());
    }

    #[test]
    fn test_parse_quad_points() {
        use crate::object::Object;

        // Single quad (8 values)
        let arr: Vec<Object> = vec![
            Object::Real(100.0),
            Object::Real(700.0),
            Object::Real(200.0),
            Object::Real(700.0),
            Object::Real(200.0),
            Object::Real(720.0),
            Object::Real(100.0),
            Object::Real(720.0),
        ];
        let result = PdfDocument::parse_quad_points(Some(&Object::Array(arr)));
        assert!(result.is_some());
        let quads = result.unwrap();
        assert_eq!(quads.len(), 1);
        assert_eq!(quads[0][0], 100.0);
        assert_eq!(quads[0][6], 100.0);
    }

    #[test]
    fn test_widget_text_field_annotation() {
        let annot = Annotation {
            annotation_type: "Annot".to_string(),
            subtype: Some("Widget".to_string()),
            subtype_enum: AnnotationSubtype::Widget,
            contents: None,
            rect: Some([100.0, 700.0, 300.0, 720.0]),
            author: None,
            creation_date: None,
            modification_date: None,
            subject: None,
            destination: None,
            action: None,
            quad_points: None,
            color: None,
            opacity: None,
            flags: AnnotationFlags::empty(),
            border: None,
            interior_color: None,
            field_type: Some(WidgetFieldType::Text),
            field_name: Some("FirstName".to_string()),
            field_value: Some("John".to_string()),
            default_value: None,
            field_flags: None,
            options: None,
            appearance_state: None,
            markup_3d: None,
            raw_dict: None,
            uri_is_map: false,
            new_window: None,
            file_specification: None,
            name: None,
            popup: None,
            in_reply_to: None,
            reply_type: None,
            state: None,
            state_model: None,
            additional_actions: Vec::new(),
            subtype_entries: None,
            border_style: None,
        };

        assert_eq!(annot.subtype_enum, AnnotationSubtype::Widget);
        assert_eq!(annot.field_type, Some(WidgetFieldType::Text));
        assert_eq!(annot.field_name, Some("FirstName".to_string()));
        assert_eq!(annot.field_value, Some("John".to_string()));
    }

    #[test]
    fn test_widget_checkbox_annotation() {
        let annot = Annotation {
            annotation_type: "Annot".to_string(),
            subtype: Some("Widget".to_string()),
            subtype_enum: AnnotationSubtype::Widget,
            contents: None,
            rect: Some([100.0, 600.0, 120.0, 620.0]),
            author: None,
            creation_date: None,
            modification_date: None,
            subject: None,
            destination: None,
            action: None,
            quad_points: None,
            color: None,
            opacity: None,
            flags: AnnotationFlags::empty(),
            border: None,
            interior_color: None,
            field_type: Some(WidgetFieldType::Checkbox { checked: true }),
            field_name: Some("AcceptTerms".to_string()),
            field_value: Some("Yes".to_string()),
            default_value: None,
            field_flags: None,
            options: None,
            appearance_state: Some("Yes".to_string()),
            markup_3d: None,
            raw_dict: None,
            uri_is_map: false,
            new_window: None,
            file_specification: None,
            name: None,
            popup: None,
            in_reply_to: None,
            reply_type: None,
            state: None,
            state_model: None,
            additional_actions: Vec::new(),
            subtype_entries: None,
            border_style: None,
        };

        assert_eq!(annot.subtype_enum, AnnotationSubtype::Widget);
        match &annot.field_type {
            Some(WidgetFieldType::Checkbox { checked }) => assert!(*checked),
            _ => panic!("Expected Checkbox field type"),
        }
        assert_eq!(annot.appearance_state, Some("Yes".to_string()));
    }

    #[test]
    fn test_widget_choice_annotation() {
        let annot = Annotation {
            annotation_type: "Annot".to_string(),
            subtype: Some("Widget".to_string()),
            subtype_enum: AnnotationSubtype::Widget,
            contents: None,
            rect: Some([100.0, 500.0, 250.0, 520.0]),
            author: None,
            creation_date: None,
            modification_date: None,
            subject: None,
            destination: None,
            action: None,
            quad_points: None,
            color: None,
            opacity: None,
            flags: AnnotationFlags::empty(),
            border: None,
            interior_color: None,
            field_type: Some(WidgetFieldType::Choice {
                options: vec![
                    "Option A".to_string(),
                    "Option B".to_string(),
                    "Option C".to_string(),
                ],
                selected: Some("Option B".to_string()),
            }),
            field_name: Some("Selection".to_string()),
            field_value: Some("Option B".to_string()),
            default_value: Some("Option A".to_string()),
            field_flags: None,
            options: Some(vec![
                "Option A".to_string(),
                "Option B".to_string(),
                "Option C".to_string(),
            ]),
            appearance_state: None,
            markup_3d: None,
            raw_dict: None,
            uri_is_map: false,
            new_window: None,
            file_specification: None,
            name: None,
            popup: None,
            in_reply_to: None,
            reply_type: None,
            state: None,
            state_model: None,
            additional_actions: Vec::new(),
            subtype_entries: None,
            border_style: None,
        };

        assert_eq!(annot.subtype_enum, AnnotationSubtype::Widget);
        match &annot.field_type {
            Some(WidgetFieldType::Choice { options, selected }) => {
                assert_eq!(options.len(), 3);
                assert_eq!(selected, &Some("Option B".to_string()));
            },
            _ => panic!("Expected Choice field type"),
        }
        assert_eq!(annot.options.as_ref().unwrap().len(), 3);
    }

    #[test]
    fn test_widget_field_type_default() {
        assert_eq!(WidgetFieldType::default(), WidgetFieldType::Text);
    }

    #[test]
    fn test_parse_string_value() {
        assert_eq!(
            PdfDocument::parse_string_value(Some(&Object::String(b"Hello".to_vec()))),
            Some("Hello".to_string())
        );
        assert_eq!(
            PdfDocument::parse_string_value(Some(&Object::Name("MyName".to_string()))),
            Some("MyName".to_string())
        );
        assert_eq!(
            PdfDocument::parse_string_value(Some(&Object::Integer(42))),
            Some("42".to_string())
        );
        assert_eq!(PdfDocument::parse_string_value(None), None);
    }

    #[test]
    fn test_parse_options_array() {
        let arr = vec![
            Object::String(b"Option 1".to_vec()),
            Object::String(b"Option 2".to_vec()),
        ];
        let result = PdfDocument::parse_options_array(Some(&Object::Array(arr)));
        assert!(result.is_some());
        let opts = result.unwrap();
        assert_eq!(opts.len(), 2);
        assert_eq!(opts[0], "Option 1");
        assert_eq!(opts[1], "Option 2");

        // Test empty array
        let empty: Vec<Object> = vec![];
        assert!(PdfDocument::parse_options_array(Some(&Object::Array(empty))).is_none());

        // Test None
        assert!(PdfDocument::parse_options_array(None).is_none());
    }
}

/// The label a named stamp shows (ISO 32000-1:2008 Table 181): the standard
/// names spelt out in capitals (`NotApproved` is `NOT APPROVED`). Any other
/// name is an icon of the application that made the stamp, which a reader
/// has no predefined appearance for: `None`, and the stamp shows nothing
/// without its own `/AP`.
pub(crate) fn stamp_label(name: &str) -> Option<&'static str> {
    Some(match name {
        "Approved" => "APPROVED",
        "Experimental" => "EXPERIMENTAL",
        "NotApproved" => "NOT APPROVED",
        "AsIs" => "AS IS",
        "Expired" => "EXPIRED",
        "NotForPublicRelease" => "NOT FOR PUBLIC RELEASE",
        "Confidential" => "CONFIDENTIAL",
        "Final" => "FINAL",
        "Sold" => "SOLD",
        "Departmental" => "DEPARTMENTAL",
        "ForComment" => "FOR COMMENT",
        "TopSecret" => "TOP SECRET",
        "Draft" => "DRAFT",
        "ForPublicRelease" => "FOR PUBLIC RELEASE",
        _ => return None,
    })
}

#[cfg(test)]
mod stamp_label_tests {
    #[test]
    fn test_stamp_label_spells_out_the_standard_names() {
        assert_eq!(super::stamp_label("NotForPublicRelease"), Some("NOT FOR PUBLIC RELEASE"));
        assert_eq!(super::stamp_label("Draft"), Some("DRAFT"));
    }

    #[test]
    fn test_stamp_label_has_no_label_for_another_name() {
        assert_eq!(super::stamp_label("Custom"), None);
        assert_eq!(super::stamp_label("draft"), None);
    }
}

/// Bytes the indirect entries of one page's annotations may pull in all
/// together (see `deep_size`): at least what one annotation with long entries
/// needs, growing with the number of distinct annotations so that the count
/// alone never uses it up, up to a ceiling that bounds the work whatever the
/// count.
fn annotation_resolve_budget(annotations: usize) -> usize {
    const FLOOR: usize = 512 * 1024;
    const BASE: usize = 64 * 1024;
    const PER_ANNOTATION: usize = 4 * 1024;
    const CEILING: usize = 16 * 1024 * 1024;
    annotations
        .saturating_mul(PER_ANNOTATION)
        .saturating_add(BASE)
        .clamp(FLOOR, CEILING)
}

/// The most that is read from the file for one page's annotations, refused
/// objects included.
const LOAD_CEILING: usize = 64 * 1024 * 1024;

/// Whether `object` is small enough to be resolved whatever is left of the
/// allowance: a number, or a name within the implementation limit (Annex C,
/// Table C.1).
fn is_small_required(object: &Object) -> bool {
    const NAME_LIMIT: usize = 127;
    match object {
        Object::Integer(_) => true,
        Object::Name(name) => name.len() <= NAME_LIMIT,
        _ => false,
    }
}

/// What a field parent hands down to its kids (§12.7.3.1).
struct ParentFields {
    ft: Option<String>,
    ff: Option<u32>,
    v: Option<Object>,
    dv: Option<Object>,
    parent: Option<crate::object::ObjectRef>,
}

/// Charge the allowance for a value an annotation takes from its field's
/// parent; false, and the value is not taken, when it does not fit.
fn charge_inherited(value: &Object) -> bool {
    let size = deep_size(value);
    with_scope(|b| {
        if size <= b.left {
            b.left -= size;
            true
        } else {
            b.refuse();
            false
        }
    })
    .unwrap_or(true)
}

/// What was found when an indirect object was first named.
enum Loaded {
    /// It could not be read.
    Missing,
    /// It does not fit what is left of the allowance, now or later.
    Refused,
    /// The object and its deep size.
    Object(Object, usize),
}

/// What the indirect entries of one page's annotations may still pull in, the
/// objects read so far, and the entries that were refused.
struct ResolveBudget {
    limit: usize,
    left: usize,
    /// The inheritable entries of the field parents read so far.
    parents: std::collections::HashMap<crate::object::ObjectRef, Option<std::rc::Rc<ParentFields>>>,
    /// By reference and whether a stream was decoded to text.
    loaded: std::collections::HashMap<(crate::object::ObjectRef, bool), Loaded>,
    loaded_bytes: usize,
    /// The annotation and entry being resolved, for the report.
    slot: usize,
    key: String,
    /// The first few refused entries, and how many there were.
    refused: Vec<(usize, String)>,
    refused_total: usize,
}

thread_local! {
    /// The allowance of the page whose annotations this thread is reading.
    static RESOLVE_SCOPE: std::cell::RefCell<Option<ResolveBudget>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f` on the allowance of the page being read, if there is one.
fn with_scope<R>(f: impl FnOnce(&mut ResolveBudget) -> R) -> Option<R> {
    RESOLVE_SCOPE.with(|s| s.borrow_mut().as_mut().map(f))
}

/// Name the entry being resolved, for the report.
fn set_key(key: &str) {
    with_scope(|b| b.key = key.to_string());
}

/// The allowance of one page's annotations while they are read; the one it
/// replaces is put back when this ends.
struct ResolveScope {
    previous: Option<ResolveBudget>,
}

impl ResolveScope {
    fn enter(size: usize) -> Self {
        let previous = RESOLVE_SCOPE.with(|s| s.borrow_mut().replace(ResolveBudget::new(size)));
        Self { previous }
    }

    /// What the page used, and what was refused.
    fn finish(self) -> ResolveBudget {
        RESOLVE_SCOPE
            .with(|s| s.borrow_mut().take())
            .unwrap_or_else(|| ResolveBudget::new(0))
    }
}

impl Drop for ResolveScope {
    fn drop(&mut self) {
        let previous = self.previous.take();
        RESOLVE_SCOPE.with(|s| *s.borrow_mut() = previous);
    }
}

impl ResolveBudget {
    fn new(size: usize) -> Self {
        Self {
            limit: size,
            left: size,
            parents: std::collections::HashMap::new(),
            loaded: std::collections::HashMap::new(),
            loaded_bytes: 0,
            slot: 0,
            key: String::new(),
            refused: Vec::new(),
            refused_total: 0,
        }
    }

    /// Whether the entry being resolved is one that says how to read the
    /// annotation and is never refused.
    fn key_is_required(&self) -> bool {
        matches!(self.key.as_str(), "Subtype" | "F")
    }

    /// Note that the current entry was left unresolved.
    fn refuse(&mut self) {
        self.refused_total += 1;
        let entry = (self.slot, self.key.clone());
        if self.refused.len() < 8 && !self.refused.contains(&entry) {
            self.refused.push(entry);
        }
    }
}

/// The size of `object` in bytes, as cloning it costs: a fixed amount for
/// every value, plus the bytes of its strings, names, stream data and
/// dictionary keys, nested arrays and dictionaries included.
fn deep_size(object: &Object) -> usize {
    let node = std::mem::size_of::<Object>();
    let mut size = 0usize;
    let mut stack = vec![object];
    while let Some(next) = stack.pop() {
        size = size.saturating_add(node);
        match next {
            Object::String(bytes) => size = size.saturating_add(bytes.len()),
            Object::Name(name) => size = size.saturating_add(name.len()),
            Object::Array(items) => stack.extend(items.iter()),
            Object::Dictionary(entries) => {
                size = size.saturating_add(entries.keys().map(String::len).sum::<usize>());
                stack.extend(entries.values());
            },
            Object::Stream { dict, data } => {
                size = size.saturating_add(data.len());
                size = size.saturating_add(dict.keys().map(String::len).sum::<usize>());
                stack.extend(dict.values());
            },
            _ => {},
        }
    }
    size
}

/// A /DA string's font size (`Tf`) and its colour operator (`g`, `rg` or
/// `k`), black when it names none.
pub(crate) fn parse_da(da: &str) -> (f32, String) {
    let tokens: Vec<&str> = da.split_whitespace().collect();
    let mut size = 0.0;
    let mut colour = "0 g".to_string();
    for (i, t) in tokens.iter().enumerate() {
        let operands =
            |n: usize| -> Option<Vec<&str>> { (i >= n).then(|| tokens[i - n..i].to_vec()) };
        match *t {
            "Tf" => {
                if let Some(v) = operands(1).and_then(|o| o[0].parse::<f32>().ok()) {
                    size = v;
                }
            },
            "g" | "rg" | "k" => {
                let n = match *t {
                    "g" => 1,
                    "rg" => 3,
                    _ => 4,
                };
                if let Some(o) = operands(n)
                    .filter(|o| o.iter().all(|v| v.parse::<f32>().is_ok_and(f32::is_finite)))
                {
                    colour = format!("{} {}", o.join(" "), t);
                }
            },
            _ => {},
        }
    }
    (size, colour)
}

#[cfg(test)]
mod indirect_entry_tests {
    use super::{deep_size, ResolveScope};

    /// The allowance the amplification tests run under.
    const TEST_BUDGET: usize = 512 * 1024;
    use crate::document::PdfDocument;
    use crate::object::Object;

    fn document() -> PdfDocument {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>",
            "[10 20 30 40]",
            "2",
            "(note)",
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        let n = objects.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        PdfDocument::from_bytes(pdf).unwrap()
    }

    /// What the entries resolve to under one fresh budget, with the page's
    /// warning raised when it ran out.
    fn resolve(
        doc: &PdfDocument,
        dict: &std::collections::HashMap<String, Object>,
    ) -> std::collections::HashMap<String, Object> {
        let scope = ResolveScope::enter(TEST_BUDGET);
        let resolved = doc.resolve_annotation_entries(dict);
        doc.report_resolve_refused(None, &scope.finish());
        resolved
    }

    /// A document of one page and the given extra objects, numbered from 4.
    fn document_from(extra: &[(usize, &str)]) -> PdfDocument {
        let mut objects: Vec<String> = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_string(),
        ];
        for (id, body) in extra {
            while objects.len() < id - 1 {
                objects.push("null".to_string());
            }
            objects.push((*body).to_string());
        }
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        let n = objects.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        PdfDocument::from_bytes(pdf).unwrap()
    }

    #[test]
    fn test_annotation_entries_are_followed_through_references() {
        let doc = document();
        let reference = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
        let dict = [
            ("Subtype", Object::Name("Square".to_string())),
            ("Rect", reference(4)),
            ("F", reference(5)),
            ("Contents", reference(6)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        let _scope = ResolveScope::enter(TEST_BUDGET);
        let annotation = doc.parse_annotation(&Object::Dictionary(dict)).unwrap();
        assert_eq!(annotation.rect, Some([10.0, 20.0, 30.0, 40.0]));
        assert!(annotation.flags.is_hidden());
        assert_eq!(annotation.contents.as_deref(), Some("note"));
    }
    #[test]
    fn test_ink_list_strokes_and_their_numbers_are_followed_through_references() {
        let doc = document_from(&[(4, "[1 2 5 0 R 4]"), (5, "3"), (6, "[7 0 R 8]"), (7, "9")]);
        let dict = [(
            "InkList".to_string(),
            Object::Array(vec![
                Object::Array(vec![Object::Integer(0), Object::Integer(0)]),
                Object::Reference(crate::object::ObjectRef::new(4, 0)),
                Object::Reference(crate::object::ObjectRef::new(6, 0)),
            ]),
        )]
        .into_iter()
        .collect();
        let resolved = resolve(&doc, &dict);
        let strokes = resolved["InkList"].as_array().unwrap();
        assert_eq!(strokes[1].as_array().unwrap()[2], Object::Integer(3));
        assert_eq!(strokes[2].as_array().unwrap()[0], Object::Integer(9));
        assert!(doc.structured_warnings().is_empty());
    }

    /// Every element of the list names an array of references to one array of
    /// numbers: followed everywhere it is 50 x 50 x 50 objects.
    #[test]
    fn test_reference_amplification_in_an_ink_list_is_bounded_and_reported() {
        let numbers: Vec<String> = (0..50).map(|i| i.to_string()).collect();
        let to_b = vec!["5 0 R"; 50].join(" ");
        let doc = document_from(&[
            (4, &format!("[{to_b}]")),
            (5, &format!("[{}]", numbers.join(" "))),
        ]);
        let dict = [(
            "InkList".to_string(),
            Object::Array(
                (0..50)
                    .map(|_| Object::Reference(crate::object::ObjectRef::new(4, 0)))
                    .collect(),
            ),
        )]
        .into_iter()
        .collect();
        let started = std::time::Instant::now();
        let resolved = resolve(&doc, &dict);
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        let strokes = resolved["InkList"].as_array().unwrap();
        assert_eq!(strokes.len(), 50);
        // The elements of a stroke are resolved once, to the array of
        // numbers, and not followed again.
        let first = strokes[0].as_array().unwrap();
        assert!(first
            .iter()
            .all(|e| matches!(e, Object::Array(_) | Object::Reference(_))));
        assert!(
            doc.structured_warnings()
                .iter()
                .any(|w| w.message.contains("indirect objects")),
            "the exhausted budget is reported"
        );
    }
    /// One reference to a 100000-element array, named by every element of
    /// /Vertices and every stroke of /InkList.
    #[test]
    fn test_one_huge_array_named_many_times_is_not_copied_into_every_entry() {
        let huge: Vec<String> = (0..100_000).map(|i| i.to_string()).collect();
        let doc = document_from(&[(4, &format!("[{}]", huge.join(" ")))]);
        let name = Object::Reference(crate::object::ObjectRef::new(4, 0));
        let dict = [
            ("Vertices".to_string(), Object::Array(vec![name.clone(); 500])),
            ("InkList".to_string(), Object::Array(vec![name; 500])),
        ]
        .into_iter()
        .collect();
        let started = std::time::Instant::now();
        let resolved = resolve(&doc, &dict);
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        let kept: usize = resolved["Vertices"]
            .as_array()
            .unwrap()
            .iter()
            .chain(resolved["InkList"].as_array().unwrap())
            .map(|e| e.as_array().map_or(0, Vec::len))
            .sum();
        assert!(kept <= 65_536, "{kept} elements copied in");
        assert!(
            doc.structured_warnings()
                .iter()
                .any(|w| w.message.contains("indirect objects")),
            "the refused load is reported"
        );
    }
    /// A reference to a large string, and one to a large nested array, named
    /// thousands of times: each use is charged what it holds, so the output
    /// stays within the budget however many references there are.
    #[test]
    fn test_references_to_a_large_string_or_nested_array_are_charged_by_their_size() {
        let string = format!("({})", "a".repeat(100_000));
        let numbers: Vec<String> = (0..20_000).map(|i| i.to_string()).collect();
        let nested = format!("[[{}]]", numbers.join(" "));
        let doc = document_from(&[(4, &string), (5, &nested)]);
        let name = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
        let dict = [
            ("QuadPoints".to_string(), Object::Array(vec![name(4); 3_000])),
            ("L".to_string(), Object::Array(vec![name(5); 1_000])),
        ]
        .into_iter()
        .collect();
        let started = std::time::Instant::now();
        let resolved = resolve(&doc, &dict);
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        let pulled_in: usize = ["QuadPoints", "L"]
            .iter()
            .flat_map(|k| resolved[*k].as_array().unwrap())
            .filter(|e| !matches!(e, Object::Reference(_)))
            .map(deep_size)
            .sum();
        assert!(pulled_in <= TEST_BUDGET, "{pulled_in} bytes pulled in through references");
        assert!(
            doc.structured_warnings()
                .iter()
                .any(|w| w.message.contains("indirect objects")),
            "the refused loads are reported"
        );
    }

    /// An object that cannot be loaded costs a unit each time it is named.
    #[test]
    fn test_references_to_a_missing_object_are_charged_and_cannot_stall_the_read() {
        let doc = document_from(&[]);
        let missing = Object::Reference(crate::object::ObjectRef::new(900, 0));
        let dict = [("QuadPoints".to_string(), Object::Array(vec![missing; 100_000]))]
            .into_iter()
            .collect();
        let started = std::time::Instant::now();
        let resolved = resolve(&doc, &dict);
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        assert_eq!(resolved["QuadPoints"].as_array().unwrap().len(), 100_000);
    }

    /// Each of /D and /W fits the budget alone but not both: the one that
    /// resolves is the first in key order, on every run and however the map
    /// was built.
    #[test]
    fn test_budget_exhaustion_over_border_style_entries_is_deterministic() {
        // About 60% of the budget each.
        let each = (TEST_BUDGET * 6 / 10) / std::mem::size_of::<Object>();
        let numbers: Vec<String> = (0..each - 1).map(|i| (i % 10).to_string()).collect();
        let array = format!("[{}]", numbers.join(" "));
        let doc = document_from(&[(4, &array), (5, &array)]);
        let reference = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
        assert!(
            deep_size(
                &doc.load_object(crate::object::ObjectRef::new(4, 0))
                    .unwrap()
            ) < TEST_BUDGET
        );
        for run in 0..20 {
            // A fresh map every time: its iteration order differs between them.
            let mut bs = std::collections::HashMap::new();
            let mut entries = vec![("W", 5), ("D", 4)];
            if run % 2 == 1 {
                entries.reverse();
            }
            for (key, id) in entries {
                bs.insert(key.to_string(), reference(id));
            }
            let dict = [("BS".to_string(), Object::Dictionary(bs))]
                .into_iter()
                .collect();
            let resolved = resolve(&doc, &dict);
            let bs = resolved["BS"].as_dict().unwrap();
            assert!(matches!(bs["D"], Object::Array(_)), "run {run}: D resolves");
            assert!(matches!(bs["W"], Object::Reference(_)), "run {run}: W is left");
        }
    }

    /// With the allowance used up, an indirect /Subtype or /F (a name or a
    /// number that says how to read the annotation) still resolves, and an
    /// entry that is not one of them is refused.
    #[test]
    fn test_subtype_and_flags_are_resolved_when_the_allowance_is_used_up() {
        let node = std::mem::size_of::<Object>();
        // Leaves less than one node: not even a small entry is affordable.
        let text = format!("({})", "a".repeat(TEST_BUDGET - node - node / 2));
        let doc = document_from(&[(4, &text), (5, "/Highlight"), (6, "2"), (7, "3")]);
        let reference = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
        let first = [("Contents".to_string(), reference(4))]
            .into_iter()
            .collect();
        let second = [
            ("Subtype".to_string(), reference(5)),
            ("F".to_string(), reference(6)),
            ("Q".to_string(), reference(7)),
        ]
        .into_iter()
        .collect();
        // One page: the first annotation uses the allowance up.
        let _scope = ResolveScope::enter(TEST_BUDGET);
        let drained = doc.resolve_annotation_entries(&first);
        let resolved = doc.resolve_annotation_entries(&second);
        assert!(matches!(drained["Contents"], Object::String(_)), "the text fits");
        assert_eq!(resolved["Subtype"], Object::Name("Highlight".into()));
        assert_eq!(resolved["F"], Object::Integer(2));
        assert!(matches!(resolved["Q"], Object::Reference(_)), "no room for the rest");
    }

    /// An indirect /Subtype that is a multi-megabyte name is refused like any
    /// other entry, with a warning, while a normal one still resolves.
    #[test]
    fn test_an_oversized_subtype_name_is_refused() {
        let huge = format!("/{}", "n".repeat(5 * 1024 * 1024));
        let doc = document_from(&[(4, &huge), (5, "/Highlight")]);
        let reference = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
        let scope = ResolveScope::enter(TEST_BUDGET);
        let refused = doc.resolve_annotation_entries(
            &[("Subtype".to_string(), reference(4))]
                .into_iter()
                .collect(),
        );
        let normal = doc.resolve_annotation_entries(
            &[("Subtype".to_string(), reference(5))]
                .into_iter()
                .collect(),
        );
        doc.report_resolve_refused(None, &scope.finish());
        assert!(matches!(refused["Subtype"], Object::Reference(_)), "the huge name is refused");
        assert_eq!(normal["Subtype"], Object::Name("Highlight".into()));
        assert!(doc
            .structured_warnings()
            .iter()
            .any(|w| w.message.contains("/Subtype")));
    }

    /// A huge name, and a dictionary with enormous keys, each named by
    /// thousands of references: their bytes are charged like a string's.
    #[test]
    fn test_references_to_a_huge_name_or_large_keys_are_charged_by_their_size() {
        let name = format!("/{}", "n".repeat(100_000));
        let keys = format!("<< /{} 1 /{} 2 >>", "a".repeat(50_000), "b".repeat(50_000));
        let doc = document_from(&[(4, &name), (5, &keys)]);
        let reference = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
        let dict = [
            ("QuadPoints".to_string(), Object::Array(vec![reference(4); 5_000])),
            ("BS".to_string(), reference(5)),
            ("L".to_string(), Object::Array(vec![reference(5); 5_000])),
        ]
        .into_iter()
        .collect();
        let started = std::time::Instant::now();
        let resolved = resolve(&doc, &dict);
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        let pulled_in: usize = ["QuadPoints", "L"]
            .iter()
            .flat_map(|k| resolved[*k].as_array().unwrap())
            .filter(|e| !matches!(e, Object::Reference(_)))
            .map(deep_size)
            .sum();
        assert!(pulled_in <= TEST_BUDGET, "{pulled_in} bytes pulled in");
        assert!(
            doc.structured_warnings()
                .iter()
                .any(|w| w.message.contains("indirect objects")),
            "the refused loads are reported"
        );
    }
}
