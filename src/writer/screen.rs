//! Screen annotations for PDF generation.
//!
//! This module provides support for screen annotations per PDF spec Section 12.5.6.18.
//! Screen annotations provide the modern approach for embedding multimedia content
//! (video, audio) in PDFs, replacing the legacy Movie annotation.
//!
//! # Architecture
//!
//! Screen annotations use a Rendition system:
//! - ScreenAnnotation contains a Rendition Action
//! - Rendition Action references a Media Rendition
//! - Media Rendition references a Media Clip
//! - Media Clip contains or references the actual media data
//!
//! # Example
//!
//! ```ignore
//! use pdf_oxide::writer::{ScreenAnnotation, MediaClip, MediaRendition};
//! use pdf_oxide::geometry::Rect;
//!
//! // Create a screen annotation with video
//! let clip = MediaClip::new("demo.mp4", video_data)
//!     .with_mime_type("video/mp4");
//!
//! let rendition = MediaRendition::new(clip)
//!     .with_name("Demo Video");
//!
//! let screen = ScreenAnnotation::new(
//!     Rect::new(72.0, 400.0, 320.0, 240.0),
//!     rendition,
//! ).with_title("Video Player");
//! ```

use crate::annotation_types::AnnotationFlags;
use crate::error::{Error, Result};
use crate::geometry::Rect;
use crate::object::{Object, ObjectRef};
use std::collections::HashMap;

/// Media clip temporal access type.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TemporalAccess {
    /// Media can be accessed randomly
    #[default]
    Random,
    /// Media must be accessed sequentially
    Sequential,
}

impl TemporalAccess {
    /// Get the PDF name for this access type.
    pub fn pdf_name(&self) -> &'static str {
        match self {
            TemporalAccess::Random => "Random",
            TemporalAccess::Sequential => "Sequential",
        }
    }
}

/// When a viewer may write a temporary file to play a clip: the four
/// values of a media permissions dictionary's /TF (Table 275).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TempFileAccess {
    /// `TEMPNEVER`: never (the default).
    #[default]
    Never,
    /// `TEMPEXTRACT`: only if the document allows content extraction.
    Extract,
    /// `TEMPACCESS`: only if it allows extraction, including for
    /// accessibility.
    Access,
    /// `TEMPALWAYS`: always.
    Always,
}

impl TempFileAccess {
    /// The /TF string for this value.
    pub fn pdf_value(&self) -> &'static str {
        match self {
            TempFileAccess::Never => "TEMPNEVER",
            TempFileAccess::Extract => "TEMPEXTRACT",
            TempFileAccess::Access => "TEMPACCESS",
            TempFileAccess::Always => "TEMPALWAYS",
        }
    }
}

/// Media permissions for the clip.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MediaPermissions {
    /// When a temporary file may be written. Default `Never` (Table 275).
    pub temp_file_access: TempFileAccess,
}

impl MediaPermissions {
    /// Create default permissions.
    pub fn new() -> Self {
        Self::default()
    }

    /// Build the permissions dictionary.
    pub fn build(&self) -> HashMap<String, Object> {
        let mut dict = HashMap::new();

        dict.insert("Type".to_string(), Object::Name("MediaPermissions".to_string()));

        // TF - temp file permission
        dict.insert(
            "TF".to_string(),
            Object::String(self.temp_file_access.pdf_value().as_bytes().to_vec()),
        );

        dict
    }
}

/// Media clip data for Screen annotations.
///
/// Per PDF spec Section 13.2.4, a media clip dictionary specifies
/// the media data for playback.
#[derive(Debug, Clone)]
pub struct MediaClip {
    /// Name for the embedded file
    pub filename: String,
    /// Raw media data
    pub data: Vec<u8>,
    /// MIME type (Content-Type)
    pub content_type: Option<String>,
    /// Alternate text description
    pub alt_text: Option<String>,
    /// Temporal access type. Not written: a media clip has no such key.
    pub temporal_access: TemporalAccess,
    /// Media permissions
    pub permissions: MediaPermissions,
}

impl MediaClip {
    /// Create a new media clip.
    pub fn new(filename: impl Into<String>, data: Vec<u8>) -> Self {
        Self {
            filename: filename.into(),
            data,
            content_type: None,
            alt_text: None,
            temporal_access: TemporalAccess::default(),
            permissions: MediaPermissions::default(),
        }
    }

    /// Set the MIME content type.
    pub fn with_mime_type(mut self, mime: impl Into<String>) -> Self {
        self.content_type = Some(mime.into());
        self
    }

    /// Set alternate text description.
    pub fn with_alt_text(mut self, text: impl Into<String>) -> Self {
        self.alt_text = Some(text.into());
        self
    }

    /// Set temporal access type.
    ///
    /// ISO 32000-1 has no media clip entry for it, so nothing is written to
    /// the PDF: the setting has no effect.
    #[deprecated(note = "a media clip has no temporal access key; nothing is written")]
    pub fn with_temporal_access(mut self, access: TemporalAccess) -> Self {
        self.temporal_access = access;
        self
    }

    /// Build the MediaClip dictionary.
    ///
    /// Note: The file data needs to be embedded separately and referenced.
    pub fn build(&self, file_spec_ref: Option<ObjectRef>) -> HashMap<String, Object> {
        let mut dict = HashMap::new();

        // Required entries
        dict.insert("Type".to_string(), Object::Name("MediaClip".to_string()));
        dict.insert("S".to_string(), Object::Name("MCD".to_string())); // Media Clip Data

        // N - name/filename
        dict.insert("N".to_string(), Object::text_string(&self.filename));

        // D - file specification (if provided)
        if let Some(ref_obj) = file_spec_ref {
            dict.insert("D".to_string(), Object::Reference(ref_obj));
        }

        // CT - content type (MIME)
        if let Some(ref ct) = self.content_type {
            dict.insert("CT".to_string(), Object::text_string(ct));
        }

        // Alt - alternate text (array of language/text pairs)
        if let Some(ref alt) = self.alt_text {
            dict.insert(
                "Alt".to_string(),
                Object::Array(vec![
                    Object::String(Vec::new()), // empty string = default language
                    Object::text_string(alt),
                ]),
            );
        }

        // P - media permissions, left out when they are the defaults
        if self.permissions != MediaPermissions::default() {
            dict.insert("P".to_string(), Object::Dictionary(self.permissions.build()));
        }

        dict
    }
}

/// Media play parameters.
///
/// Per PDF spec Section 13.2.5, these control playback behavior.
#[derive(Debug, Clone)]
pub struct MediaPlayParams {
    /// Volume (0.0 to 1.0)
    pub volume: f32,
    /// Auto-play when page is displayed
    pub auto_play: bool,
    /// Repeat count (0 = infinite loop)
    pub repeat_count: u32,
    /// Show player controls
    pub show_controls: bool,
    /// How long the media plays; `None` leaves it to the reader
    pub duration: Option<MediaDuration>,
    /// Which media players to use (`/PL`, Table 290)
    pub players: Option<MediaPlayers>,
}

/// Window type for media playback.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WindowType {
    /// Play in annotation rectangle (default)
    #[default]
    Annotation,
    /// Play in floating window
    Floating,
    /// Play full screen
    FullScreen,
    /// Play hidden (audio only)
    Hidden,
}

impl WindowType {
    /// Get the PDF integer value.
    pub fn pdf_value(&self) -> i64 {
        match self {
            WindowType::Annotation => 3, // Window = 3 (annotation rectangle)
            WindowType::Floating => 0,   // Window = 0 (floating window)
            WindowType::FullScreen => 1, // Window = 1 (full screen)
            WindowType::Hidden => 2,     // Window = 2 (hidden)
        }
    }
}

impl Default for MediaPlayParams {
    fn default() -> Self {
        Self {
            volume: 1.0,
            auto_play: true,
            repeat_count: 1,
            show_controls: true,
            duration: None,
            players: None,
        }
    }
}

impl MediaPlayParams {
    /// Create default play parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set volume (0.0 to 1.0).
    pub fn with_volume(mut self, volume: f32) -> Self {
        self.volume = volume.clamp(0.0, 1.0);
        self
    }

    /// Set auto-play on page display.
    pub fn with_auto_play(mut self, auto: bool) -> Self {
        self.auto_play = auto;
        self
    }

    /// Set repeat count (0 = infinite loop).
    pub fn with_repeat(mut self, count: u32) -> Self {
        self.repeat_count = count;
        self
    }

    /// Set whether to show controls.
    pub fn with_controls(mut self, show: bool) -> Self {
        self.show_controls = show;
        self
    }

    /// Set which media players to use, avoid or accept.
    pub fn with_players(mut self, players: MediaPlayers) -> Self {
        self.players = Some(players);
        self
    }

    /// Set how long the media plays.
    pub fn with_duration(mut self, duration: MediaDuration) -> Self {
        self.duration = Some(duration);
        self
    }

    /// Build the MediaPlayParameters dictionary. Fails when the duration
    /// does (see [`MediaDuration::build`]).
    pub fn build(&self) -> Result<HashMap<String, Object>> {
        let mut dict = HashMap::new();

        dict.insert("Type".to_string(), Object::Name("MediaPlayParams".to_string()));

        // Table 279 allows only /Type, /PL, /MH and /BE at this level; the
        // play settings are entries of an MH or BE dictionary (Table 280).
        // They are preferences, so they go in BE (best effort): a viewer
        // that cannot honour one still plays the media.
        let mut be = HashMap::new();
        // V - volume (default 100 = 100%)
        if (self.volume - 1.0).abs() > 0.001 {
            be.insert("V".to_string(), Object::Integer((self.volume * 100.0) as i64));
        }
        // A - auto play
        if !self.auto_play {
            be.insert("A".to_string(), Object::Boolean(false));
        }
        // RC - repeat count (0 = infinite)
        if self.repeat_count != 1 {
            be.insert("RC".to_string(), Object::Real(self.repeat_count as f64));
        }
        // C - whether to show the player's controls
        if !self.show_controls {
            be.insert("C".to_string(), Object::Boolean(false));
        }
        // D - duration
        if let Some(duration) = self.duration {
            be.insert("D".to_string(), Object::Dictionary(duration.build()?));
        }
        // PL - media players (Table 279 puts it at the top level)
        if let Some(ref players) = self.players {
            dict.insert("PL".to_string(), Object::Dictionary(players.build()));
        }
        if !be.is_empty() {
            dict.insert("BE".to_string(), Object::Dictionary(be));
        }

        Ok(dict)
    }
}

/// Media screen parameters: where a media object plays.
///
/// Per PDF spec Section 13.2.6 (Tables 282 and 283), the window type,
/// background colour, opacity and monitor are entries of the media screen
/// parameters dictionary (a rendition's `/SP`), not of its play parameters.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MediaScreenParams {
    /// Window the media plays in (`/W`)
    pub window_type: WindowType,
    /// Background colour RGB, 0-255 each (`/B`)
    pub background: Option<(u8, u8, u8)>,
    /// Background opacity, 0.0 to 1.0 (`/O`)
    pub opacity: Option<f32>,
    /// Monitor specifier of Table 293 (`/M`)
    pub monitor: Option<u8>,
    /// Floating window parameters (`/F`), required for a floating window
    pub floating: Option<FloatingWindow>,
}

impl MediaScreenParams {
    /// Create default screen parameters (play in the annotation rectangle).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the window type.
    pub fn with_window_type(mut self, wtype: WindowType) -> Self {
        self.window_type = wtype;
        self
    }

    /// Play in a floating window with these parameters.
    pub fn with_floating_window(mut self, window: FloatingWindow) -> Self {
        self.window_type = WindowType::Floating;
        self.floating = Some(window);
        self
    }

    /// Set the background colour.
    pub fn with_background(mut self, r: u8, g: u8, b: u8) -> Self {
        self.background = Some((r, g, b));
        self
    }

    /// Set the background opacity (0.0 to 1.0).
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = Some(opacity.clamp(0.0, 1.0));
        self
    }

    /// Set the monitor a floating or full-screen window appears on.
    pub fn with_monitor(mut self, monitor: u8) -> Self {
        self.monitor = Some(monitor);
        self
    }

    /// Build the media screen parameters dictionary, or `None` when every
    /// entry has its default value.
    ///
    /// Like the play settings, the entries are preferences and go in `/BE`.
    /// A floating window without floating window parameters is an error:
    /// Table 283 requires `/F` when `/W` is 0.
    pub fn build(&self) -> Result<Option<HashMap<String, Object>>> {
        let mut be = HashMap::new();
        if self.window_type != WindowType::Annotation {
            be.insert("W".to_string(), Object::Integer(self.window_type.pdf_value()));
        }
        if let Some((r, g, b)) = self.background {
            be.insert(
                "B".to_string(),
                Object::Array(vec![
                    Object::Real(r as f64 / 255.0),
                    Object::Real(g as f64 / 255.0),
                    Object::Real(b as f64 / 255.0),
                ]),
            );
        }
        if let Some(opacity) = self.opacity {
            be.insert("O".to_string(), Object::Real(opacity as f64));
        }
        if let Some(monitor) = self.monitor {
            be.insert("M".to_string(), Object::Integer(monitor as i64));
        }
        match (&self.floating, self.window_type) {
            (Some(window), WindowType::Floating) => {
                be.insert("F".to_string(), Object::Dictionary(window.build()));
            },
            (None, WindowType::Floating) => {
                return Err(Error::InvalidOperation(
                    "a floating media window needs floating window parameters (/F)".to_string(),
                ));
            },
            _ => {},
        }
        if be.is_empty() {
            return Ok(None);
        }
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("MediaScreenParams".to_string()));
        dict.insert("BE".to_string(), Object::Dictionary(be));
        Ok(Some(dict))
    }
}

/// The window a floating window is positioned relative to (Table 284 `/RT`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WindowRelativeTo {
    /// The document window (default)
    #[default]
    Document,
    /// The application window
    Application,
    /// The full virtual desktop
    VirtualDesktop,
    /// The monitor given by the screen parameters' `/M`
    Monitor,
}

/// Where a floating window sits in the window it is relative to
/// (Table 284 `/P`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WindowPosition {
    /// Upper-left corner
    UpperLeft,
    /// Upper center
    UpperCenter,
    /// Upper-right corner
    UpperRight,
    /// Center left
    CenterLeft,
    /// Center (default)
    #[default]
    Center,
    /// Center right
    CenterRight,
    /// Lower-left corner
    LowerLeft,
    /// Lower center
    LowerCenter,
    /// Lower-right corner
    LowerRight,
}

/// What happens to a floating window placed offscreen (Table 284 `/O`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OffscreenBehavior {
    /// Take no special action
    Nothing,
    /// Move or resize the window on-screen (default)
    #[default]
    MoveOnScreen,
    /// Consider the media non-viable
    NonViable,
}

/// Whether the user may resize a floating window (Table 284 `/R`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WindowResize {
    /// May not be resized (default)
    #[default]
    Fixed,
    /// May be resized, keeping the aspect ratio
    KeepAspectRatio,
    /// May be resized freely
    Free,
}

/// Floating window parameters (PDF spec Table 284).
#[derive(Debug, Clone, PartialEq)]
pub struct FloatingWindow {
    /// Width of the media rectangle in pixels (`/D`)
    pub width: u32,
    /// Height of the media rectangle in pixels (`/D`)
    pub height: u32,
    /// Window the position is relative to (`/RT`)
    pub relative_to: WindowRelativeTo,
    /// Position within that window (`/P`)
    pub position: WindowPosition,
    /// Offscreen behaviour (`/O`)
    pub offscreen: OffscreenBehavior,
    /// Whether the window has a title bar (`/T`)
    pub title_bar: bool,
    /// Whether the user can close the window (`/UC`)
    pub user_close: bool,
    /// Whether the user can resize the window (`/R`)
    pub resize: WindowResize,
    /// Title bar text (`/TT`)
    pub title: Option<String>,
}

impl FloatingWindow {
    /// A floating window whose media rectangle is `width` x `height` pixels.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            relative_to: WindowRelativeTo::default(),
            position: WindowPosition::default(),
            offscreen: OffscreenBehavior::default(),
            title_bar: true,
            user_close: true,
            resize: WindowResize::default(),
            title: None,
        }
    }

    /// Set the window the position is relative to.
    pub fn relative_to(mut self, relative_to: WindowRelativeTo) -> Self {
        self.relative_to = relative_to;
        self
    }

    /// Set the position.
    pub fn at(mut self, position: WindowPosition) -> Self {
        self.position = position;
        self
    }

    /// Set the offscreen behaviour.
    pub fn when_offscreen(mut self, offscreen: OffscreenBehavior) -> Self {
        self.offscreen = offscreen;
        self
    }

    /// Set whether the window has a title bar.
    pub fn with_title_bar(mut self, title_bar: bool) -> Self {
        self.title_bar = title_bar;
        self
    }

    /// Set whether the user can close the window.
    pub fn with_user_close(mut self, user_close: bool) -> Self {
        self.user_close = user_close;
        self
    }

    /// Set whether the user can resize the window.
    pub fn with_resize(mut self, resize: WindowResize) -> Self {
        self.resize = resize;
        self
    }

    /// Set the title bar text.
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Build the floating window parameters dictionary. Entries at their
    /// Table 284 default are left out.
    pub fn build(&self) -> HashMap<String, Object> {
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("FWParams".to_string()));
        dict.insert(
            "D".to_string(),
            Object::Array(vec![
                Object::Integer(self.width as i64),
                Object::Integer(self.height as i64),
            ]),
        );
        let relative_to = self.relative_to as i64;
        if relative_to != 0 {
            dict.insert("RT".to_string(), Object::Integer(relative_to));
        }
        let position = self.position as i64;
        if position != 4 {
            dict.insert("P".to_string(), Object::Integer(position));
        }
        let offscreen = self.offscreen as i64;
        if offscreen != 1 {
            dict.insert("O".to_string(), Object::Integer(offscreen));
        }
        if !self.title_bar {
            dict.insert("T".to_string(), Object::Boolean(false));
        }
        if !self.user_close {
            dict.insert("UC".to_string(), Object::Boolean(false));
        }
        let resize = self.resize as i64;
        if resize != 0 {
            dict.insert("R".to_string(), Object::Integer(resize));
        }
        // TT is a multi-language text array (14.9.2.4): language and text
        // pairs, where an empty language means the default text.
        if let Some(ref title) = self.title {
            dict.insert(
                "TT".to_string(),
                Object::Array(vec![Object::String(Vec::new()), Object::text_string(title)]),
            );
        }
        dict
    }
}

/// A timespan dictionary of `seconds` (PDF spec Table 289).
fn timespan(seconds: f64) -> Object {
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("Timespan".to_string()));
    dict.insert("S".to_string(), Object::Name("S".to_string()));
    dict.insert("V".to_string(), Object::Real(seconds));
    Object::Dictionary(dict)
}

/// Refuse a negative or non-finite number of seconds, which no timespan in
/// a media offset or duration may hold (Tables 281, 286 and 289).
fn check_seconds(seconds: f64) -> Result<()> {
    if seconds.is_finite() && seconds >= 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidOperation(format!(
            "a media timespan must be a non-negative number of seconds, not {seconds}"
        )))
    }
}

/// An offset into a media object (PDF spec Section 13.2.6.2).
#[derive(Debug, Clone, PartialEq)]
pub enum MediaOffset {
    /// A time in seconds (Table 286)
    Time(f64),
    /// A frame number, counting from 0 (Table 287)
    Frame(u32),
    /// A named marker (Table 288)
    Marker(String),
}

impl MediaOffset {
    /// Build the media offset dictionary. A negative or non-finite time is
    /// refused (Table 286).
    pub fn build(&self) -> Result<HashMap<String, Object>> {
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("MediaOffset".to_string()));
        match self {
            MediaOffset::Time(seconds) => {
                check_seconds(*seconds)?;
                dict.insert("S".to_string(), Object::Name("T".to_string()));
                dict.insert("T".to_string(), timespan(*seconds));
            },
            MediaOffset::Frame(frame) => {
                dict.insert("S".to_string(), Object::Name("F".to_string()));
                dict.insert("F".to_string(), Object::Integer(*frame as i64));
            },
            MediaOffset::Marker(name) => {
                dict.insert("S".to_string(), Object::Name("M".to_string()));
                dict.insert("M".to_string(), Object::text_string(name));
            },
        }
        Ok(dict)
    }
}

/// How long media plays (PDF spec Table 281).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MediaDuration {
    /// The media's intrinsic duration
    Intrinsic,
    /// Forever
    Infinite,
    /// An explicit number of seconds
    Seconds(f64),
}

impl MediaDuration {
    /// Build the media duration dictionary. A negative or non-finite
    /// duration is refused (Table 281).
    pub fn build(&self) -> Result<HashMap<String, Object>> {
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("MediaDuration".to_string()));
        let subtype = match self {
            MediaDuration::Intrinsic => "I",
            MediaDuration::Infinite => "F",
            MediaDuration::Seconds(seconds) => {
                check_seconds(*seconds)?;
                dict.insert("T".to_string(), timespan(*seconds));
                "T"
            },
        };
        dict.insert("S".to_string(), Object::Name(subtype.to_string()));
        Ok(dict)
    }
}

/// A continuous section of a media clip (PDF spec Table 277).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MediaClipSection {
    /// Where the section begins (`/B`)
    pub begin: Option<MediaOffset>,
    /// Where the section ends (`/E`)
    pub end: Option<MediaOffset>,
    /// Section name (`/N`)
    pub name: Option<String>,
}

impl MediaClipSection {
    /// A section between two offsets; either may be absent.
    pub fn new(begin: Option<MediaOffset>, end: Option<MediaOffset>) -> Self {
        Self {
            begin,
            end,
            name: None,
        }
    }

    /// Set the section name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Build the media clip section dictionary over the clip `parent`
    /// (written separately), which it references as `/D`. The offsets are
    /// best-effort (`/BE`), like the other media settings.
    pub fn build(&self, parent: ObjectRef) -> Result<HashMap<String, Object>> {
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("MediaClip".to_string()));
        dict.insert("S".to_string(), Object::Name("MCS".to_string()));
        dict.insert("D".to_string(), Object::Reference(parent));
        if let Some(ref name) = self.name {
            dict.insert("N".to_string(), Object::text_string(name));
        }
        let mut be = HashMap::new();
        if let Some(ref begin) = self.begin {
            be.insert("B".to_string(), Object::Dictionary(begin.build()?));
        }
        if let Some(ref end) = self.end {
            be.insert("E".to_string(), Object::Dictionary(end.build()?));
        }
        if !be.is_empty() {
            dict.insert("BE".to_string(), Object::Dictionary(be));
        }
        Ok(dict)
    }
}

/// A software identifier (Table 292): a player by URI, with the version
/// range and operating systems it covers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoftwareIdentifier {
    /// `/U`: the software's URI, e.g. `vnd.adobe.swname:ADBE_Acrobat`.
    pub uri: String,
    /// `/L`: the lowest version (default: no lower bound).
    pub lower: Vec<i64>,
    /// `/LI`: whether the lower bound is inclusive (default true).
    pub lower_inclusive: bool,
    /// `/H`: the highest version (default: no upper bound).
    pub upper: Vec<i64>,
    /// `/HI`: whether the upper bound is inclusive (default true).
    pub upper_inclusive: bool,
    /// `/OS`: the operating systems it applies to (SMIL 2.0 values).
    pub os: Vec<String>,
}

impl SoftwareIdentifier {
    /// Any version of the software `uri`, on any system.
    pub fn new(uri: impl Into<String>) -> Self {
        Self {
            uri: uri.into(),
            lower: Vec::new(),
            lower_inclusive: true,
            upper: Vec::new(),
            upper_inclusive: true,
            os: Vec::new(),
        }
    }

    /// Restrict to versions from `lower` to `upper` (each a version array,
    /// empty for no bound).
    pub fn with_versions(mut self, lower: Vec<i64>, upper: Vec<i64>) -> Self {
        self.lower = lower;
        self.upper = upper;
        self
    }

    /// Restrict to the given operating systems.
    pub fn with_os(mut self, os: Vec<String>) -> Self {
        self.os = os;
        self
    }

    /// The software identifier dictionary; defaulted entries are left out.
    pub fn build(&self) -> HashMap<String, Object> {
        let versions = |v: &[i64]| Object::Array(v.iter().map(|n| Object::Integer(*n)).collect());
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("SoftwareIdentifier".to_string()));
        dict.insert("U".to_string(), Object::String(self.uri.as_bytes().to_vec()));
        if !self.lower.is_empty() {
            dict.insert("L".to_string(), versions(&self.lower));
        }
        if !self.lower_inclusive {
            dict.insert("LI".to_string(), Object::Boolean(false));
        }
        if !self.upper.is_empty() {
            dict.insert("H".to_string(), versions(&self.upper));
        }
        if !self.upper_inclusive {
            dict.insert("HI".to_string(), Object::Boolean(false));
        }
        if !self.os.is_empty() {
            dict.insert(
                "OS".to_string(),
                Object::Array(
                    self.os
                        .iter()
                        .map(|o| Object::String(o.as_bytes().to_vec()))
                        .collect(),
                ),
            );
        }
        dict
    }
}

/// A media players dictionary (Table 290): the players that must be used,
/// may be used, and must not be used.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MediaPlayers {
    /// `/MU`: one of these shall play the media.
    pub must_use: Vec<SoftwareIdentifier>,
    /// `/A`: any of these may.
    pub alternates: Vec<SoftwareIdentifier>,
    /// `/NU`: none of these shall.
    pub not_used: Vec<SoftwareIdentifier>,
}

impl MediaPlayers {
    /// The media players dictionary, each player as a media player info
    /// dictionary (Table 291).
    pub fn build(&self) -> HashMap<String, Object> {
        let infos = |players: &[SoftwareIdentifier]| {
            Object::Array(
                players
                    .iter()
                    .map(|p| {
                        let mut info = HashMap::new();
                        info.insert(
                            "Type".to_string(),
                            Object::Name("MediaPlayerInfo".to_string()),
                        );
                        info.insert("PID".to_string(), Object::Dictionary(p.build()));
                        Object::Dictionary(info)
                    })
                    .collect(),
            )
        };
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("MediaPlayers".to_string()));
        for (key, players) in [
            ("MU", &self.must_use),
            ("A", &self.alternates),
            ("NU", &self.not_used),
        ] {
            if !players.is_empty() {
                dict.insert(key.to_string(), infos(players));
            }
        }
        dict
    }
}

/// A selector rendition (`/S /SR`, Table 272): renditions in order of
/// preference, the first viable one playing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SelectorRendition {
    /// `/N`: the rendition's name.
    pub name: Option<String>,
}

impl SelectorRendition {
    /// The selector rendition dictionary over the renditions `choices`
    /// (written separately), most preferred first.
    pub fn build(&self, choices: &[ObjectRef]) -> HashMap<String, Object> {
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("Rendition".to_string()));
        dict.insert("S".to_string(), Object::Name("SR".to_string()));
        if let Some(ref name) = self.name {
            dict.insert("N".to_string(), Object::text_string(name));
        }
        dict.insert(
            "R".to_string(),
            Object::Array(choices.iter().map(|r| Object::Reference(*r)).collect()),
        );
        dict
    }
}

/// Media rendition for Screen annotations.
///
/// Per PDF spec Section 13.2.3, a rendition describes how to present media.
#[derive(Debug, Clone)]
pub struct MediaRendition {
    /// Media clip
    pub clip: MediaClip,
    /// Play parameters
    pub play_params: MediaPlayParams,
    /// Screen parameters
    pub screen_params: MediaScreenParams,
    /// Rendition name
    pub name: Option<String>,
}

impl MediaRendition {
    /// Create a new media rendition.
    pub fn new(clip: MediaClip) -> Self {
        Self {
            clip,
            play_params: MediaPlayParams::default(),
            screen_params: MediaScreenParams::default(),
            name: None,
        }
    }

    /// Set rendition name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Set play parameters.
    pub fn with_play_params(mut self, params: MediaPlayParams) -> Self {
        self.play_params = params;
        self
    }

    /// Set screen parameters.
    pub fn with_screen_params(mut self, params: MediaScreenParams) -> Self {
        self.screen_params = params;
        self
    }

    /// Set volume.
    pub fn with_volume(mut self, volume: f32) -> Self {
        self.play_params.volume = volume.clamp(0.0, 1.0);
        self
    }

    /// Set repeat count.
    pub fn with_repeat(mut self, count: u32) -> Self {
        self.play_params.repeat_count = count;
        self
    }

    /// Build the Rendition dictionary.
    ///
    /// Note: The MediaClip must be written separately and referenced.
    /// Fails when the screen parameters do (see [`MediaScreenParams::build`]).
    pub fn build(&self, clip_ref: Option<ObjectRef>) -> Result<HashMap<String, Object>> {
        let mut dict = HashMap::new();

        // Required entries
        dict.insert("Type".to_string(), Object::Name("Rendition".to_string()));
        dict.insert("S".to_string(), Object::Name("MR".to_string())); // Media Rendition

        // N - name
        if let Some(ref name) = self.name {
            dict.insert("N".to_string(), Object::text_string(name));
        }

        // C - media clip reference
        if let Some(ref_obj) = clip_ref {
            dict.insert("C".to_string(), Object::Reference(ref_obj));
        }

        // P - play parameters
        let play_dict = self.play_params.build()?;
        if !play_dict.is_empty() {
            dict.insert("P".to_string(), Object::Dictionary(play_dict));
        }

        // SP - screen parameters
        if let Some(screen_dict) = self.screen_params.build()? {
            dict.insert("SP".to_string(), Object::Dictionary(screen_dict));
        }

        Ok(dict)
    }

    /// Get the media clip reference.
    pub fn clip(&self) -> &MediaClip {
        &self.clip
    }
}

/// Rendition action operation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RenditionOperation {
    /// Play the rendition (operation 0)
    #[default]
    Play,
    /// Stop the rendition (operation 1)
    Stop,
    /// Pause the rendition (operation 2)
    Pause,
    /// Resume the rendition (operation 3)
    Resume,
    /// Play and associate (operation 4)
    PlayAssociate,
}

impl RenditionOperation {
    /// Get the PDF integer value.
    pub fn pdf_value(&self) -> i64 {
        match self {
            RenditionOperation::Play => 0,
            RenditionOperation::Stop => 1,
            RenditionOperation::Pause => 2,
            RenditionOperation::Resume => 3,
            RenditionOperation::PlayAssociate => 4,
        }
    }
}

/// A screen annotation for modern multimedia.
///
/// Per PDF spec Section 12.5.6.18, a screen annotation represents
/// a region on a page where media can be played.
#[derive(Debug, Clone)]
pub struct ScreenAnnotation {
    /// Bounding rectangle for the media display area
    pub rect: Rect,
    /// Media rendition
    pub rendition: MediaRendition,
    /// Annotation title
    pub title: Option<String>,
    /// Annotation flags
    pub flags: AnnotationFlags,
    /// Contents/description
    pub contents: Option<String>,
    /// Content stream of the normal appearance (`/AP /N`, §12.5.5), drawn
    /// in the annotation's rectangle; without one a grey `/MK /BG`
    /// background stands in
    pub appearance: Option<Vec<u8>>,
    /// Rendition operation
    pub operation: RenditionOperation,
    /// Renditions to fall back to, in order, when the first is not viable;
    /// with any, the action plays a selector rendition (Table 272)
    pub alternatives: Vec<MediaRendition>,
}

impl ScreenAnnotation {
    /// Create a new screen annotation.
    ///
    /// # Arguments
    ///
    /// * `rect` - Display area for the media
    /// * `rendition` - Media rendition to play
    pub fn new(rect: Rect, rendition: MediaRendition) -> Self {
        Self {
            rect,
            rendition,
            title: None,
            flags: AnnotationFlags::printable(),
            contents: None,
            appearance: None,
            operation: RenditionOperation::default(),
            alternatives: Vec::new(),
        }
    }

    /// Offer `rendition` as a fallback should the ones before it not be
    /// viable on the reader (§13.2.2): the annotation then plays a selector
    /// rendition over all of them.
    pub fn with_alternative(mut self, rendition: MediaRendition) -> Self {
        self.alternatives.push(rendition);
        self
    }

    /// Create a screen annotation from a media clip.
    pub fn from_clip(rect: Rect, clip: MediaClip) -> Self {
        Self::new(rect, MediaRendition::new(clip))
    }

    /// Create a video annotation.
    pub fn video(rect: Rect, filename: impl Into<String>, data: Vec<u8>) -> Self {
        let clip = MediaClip::new(filename, data).with_mime_type("video/mp4");
        Self::from_clip(rect, clip)
    }

    /// Create an audio annotation.
    pub fn audio(rect: Rect, filename: impl Into<String>, data: Vec<u8>) -> Self {
        let clip = MediaClip::new(filename, data).with_mime_type("audio/mpeg");
        Self::from_clip(rect, clip)
    }

    /// Set the title.
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Set rendition name.
    pub fn with_rendition_name(mut self, name: impl Into<String>) -> Self {
        self.rendition = self.rendition.with_name(name);
        self
    }

    /// Set volume.
    pub fn with_volume(mut self, volume: f32) -> Self {
        self.rendition.play_params.volume = volume.clamp(0.0, 1.0);
        self
    }

    /// Set repeat count (0 = infinite loop).
    pub fn with_repeat(mut self, count: u32) -> Self {
        self.rendition.play_params.repeat_count = count;
        self
    }

    /// Set auto-play.
    pub fn with_auto_play(mut self, auto: bool) -> Self {
        self.rendition.play_params.auto_play = auto;
        self
    }

    /// Set whether to show controls.
    pub fn with_controls(mut self, show: bool) -> Self {
        self.rendition.play_params.show_controls = show;
        self
    }

    /// Set window type.
    pub fn with_window_type(mut self, wtype: WindowType) -> Self {
        self.rendition.screen_params.window_type = wtype;
        self
    }

    /// Set description/contents.
    pub fn with_contents(mut self, contents: impl Into<String>) -> Self {
        self.contents = Some(contents.into());
        self
    }

    /// Set annotation flags.
    pub fn with_flags(mut self, flags: AnnotationFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Set rendition operation.
    pub fn with_operation(mut self, op: RenditionOperation) -> Self {
        self.operation = op;
        self
    }

    /// Build the annotation dictionary for PDF output.
    ///
    /// Note: The Rendition and MediaClip must be written separately.
    pub fn build(&self, _page_refs: &[ObjectRef]) -> HashMap<String, Object> {
        let mut dict = HashMap::new();

        // Required entries
        dict.insert("Type".to_string(), Object::Name("Annot".to_string()));
        dict.insert("Subtype".to_string(), Object::Name("Screen".to_string()));

        // Rectangle
        dict.insert(
            "Rect".to_string(),
            Object::Array(vec![
                Object::Real(self.rect.x as f64),
                Object::Real(self.rect.y as f64),
                Object::Real((self.rect.x + self.rect.width) as f64),
                Object::Real((self.rect.y + self.rect.height) as f64),
            ]),
        );

        // Title
        if let Some(ref title) = self.title {
            dict.insert("T".to_string(), Object::text_string(title));
        }

        // Flags
        if self.flags.bits() != 0 {
            dict.insert("F".to_string(), Object::Integer(self.flags.bits() as i64));
        }

        // Contents
        if let Some(ref contents) = self.contents {
            dict.insert("Contents".to_string(), Object::text_string(contents));
        }

        // MK - appearance characteristics (border)
        let mut mk = HashMap::new();
        mk.insert(
            "BG".to_string(),
            Object::Array(vec![
                Object::Real(0.9), // Light gray background
                Object::Real(0.9),
                Object::Real(0.9),
            ]),
        );
        dict.insert("MK".to_string(), Object::Dictionary(mk));

        // A - Rendition action
        // The rendition (/R) and this annotation (/AN) are filled in by the
        // writer (`Annotation::referenced_objects`)
        let mut action = HashMap::new();
        action.insert("S".to_string(), Object::Name("Rendition".to_string()));
        action.insert("OP".to_string(), Object::Integer(self.operation.pdf_value()));
        // AN - annotation reference (this annotation) - must be added by caller
        dict.insert("A".to_string(), Object::Dictionary(action));

        dict
    }

    /// Get the rendition reference.
    pub fn rendition(&self) -> &MediaRendition {
        &self.rendition
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Table 275: /TF has four values and defaults to TEMPNEVER, which a
    /// clip with default permissions leaves unwritten.
    #[test]
    fn test_media_permissions_follow_table_275() {
        assert_eq!(MediaPermissions::new().temp_file_access, TempFileAccess::Never);
        assert_eq!(
            MediaPermissions::default().temp_file_access,
            MediaPermissions::new().temp_file_access
        );
        for (access, value) in [
            (TempFileAccess::Never, "TEMPNEVER"),
            (TempFileAccess::Extract, "TEMPEXTRACT"),
            (TempFileAccess::Access, "TEMPACCESS"),
            (TempFileAccess::Always, "TEMPALWAYS"),
        ] {
            let dict = MediaPermissions {
                temp_file_access: access,
            }
            .build();
            assert_eq!(dict.get("TF"), Some(&Object::String(value.as_bytes().to_vec())));
        }
        let clip = MediaClip::new("clip.mp4", vec![0u8; 4]).build(None);
        assert!(!clip.contains_key("P"), "default permissions are written: {clip:?}");
    }

    #[test]
    fn test_media_clip_new() {
        let data = vec![0u8; 1000];
        let clip = MediaClip::new("video.mp4", data.clone());

        assert_eq!(clip.filename, "video.mp4");
        assert_eq!(clip.data, data);
        assert!(clip.content_type.is_none());
    }

    #[test]
    #[allow(deprecated)]
    fn test_media_clip_builder() {
        let clip = MediaClip::new("audio.mp3", vec![])
            .with_mime_type("audio/mpeg")
            .with_alt_text("Background music")
            .with_temporal_access(TemporalAccess::Sequential);

        assert_eq!(clip.content_type, Some("audio/mpeg".to_string()));
        assert_eq!(clip.alt_text, Some("Background music".to_string()));
        assert!(matches!(clip.temporal_access, TemporalAccess::Sequential));
    }

    #[test]
    fn test_media_clip_build() {
        let clip = MediaClip::new("test.mp4", vec![1, 2, 3]).with_mime_type("video/mp4");

        let dict = clip.build(None);

        assert_eq!(dict.get("Type"), Some(&Object::Name("MediaClip".to_string())));
        assert_eq!(dict.get("S"), Some(&Object::Name("MCD".to_string())));
        assert!(dict.contains_key("N"));
        assert!(dict.contains_key("CT"));
    }

    #[test]
    fn test_media_play_params_default() {
        let params = MediaPlayParams::default();

        assert_eq!(params.volume, 1.0);
        assert!(params.auto_play);
        assert_eq!(params.repeat_count, 1);
        assert!(params.show_controls);
    }

    #[test]
    fn test_media_play_params_builder() {
        let params = MediaPlayParams::new()
            .with_volume(0.5)
            .with_auto_play(false)
            .with_repeat(3)
            .with_controls(false);

        assert_eq!(params.volume, 0.5);
        assert!(!params.auto_play);
        assert_eq!(params.repeat_count, 3);
        assert!(!params.show_controls);
    }

    /// ISO 32000-1 Tables 282 and 283: the window type, background colour
    /// and opacity are media screen parameters, written in the rendition's
    /// `/SP`, and Table 284 gives a floating window its own parameters
    /// dictionary under `/F`. None of them belongs in the play parameters.
    #[test]
    fn test_screen_settings_are_written_as_screen_parameters() {
        let window = FloatingWindow::new(640, 360)
            .relative_to(WindowRelativeTo::Application)
            .at(WindowPosition::UpperRight)
            .when_offscreen(OffscreenBehavior::NonViable)
            .with_user_close(false)
            .with_resize(WindowResize::KeepAspectRatio)
            .with_title("Demo");
        let rendition = MediaRendition::new(MediaClip::new("clip.mp4", vec![0u8; 4]))
            .with_screen_params(
                MediaScreenParams::new()
                    .with_floating_window(window)
                    .with_background(255, 0, 0)
                    .with_opacity(0.5),
            );

        let dict = rendition.build(None).unwrap();

        let Some(Object::Dictionary(play)) = dict.get("P") else {
            panic!("no /P: {dict:?}");
        };
        for key in ["BG", "F", "W", "B", "O"] {
            assert!(!play.contains_key(key), "/{key} in the play parameters: {play:?}");
        }
        let Some(Object::Dictionary(sp)) = dict.get("SP") else {
            panic!("no /SP: {dict:?}");
        };
        assert_eq!(sp.get("Type"), Some(&Object::Name("MediaScreenParams".to_string())));
        let Some(Object::Dictionary(be)) = sp.get("BE") else {
            panic!("no /SP /BE: {sp:?}");
        };
        assert_eq!(be.get("W"), Some(&Object::Integer(0)));
        assert_eq!(
            be.get("B"),
            Some(&Object::Array(vec![Object::Real(1.0), Object::Real(0.0), Object::Real(0.0)]))
        );
        assert_eq!(be.get("O"), Some(&Object::Real(0.5)));
        let Some(Object::Dictionary(fw)) = be.get("F") else {
            panic!("no floating window parameters: {be:?}");
        };
        assert!(!fw.contains_key("W"), "/W in the floating window parameters");
        assert_eq!(
            fw.get("D"),
            Some(&Object::Array(vec![Object::Integer(640), Object::Integer(360)]))
        );
        assert_eq!(fw.get("RT"), Some(&Object::Integer(1)));
        assert_eq!(fw.get("P"), Some(&Object::Integer(2)));
        assert_eq!(fw.get("O"), Some(&Object::Integer(2)));
        assert_eq!(fw.get("UC"), Some(&Object::Boolean(false)));
        assert_eq!(fw.get("R"), Some(&Object::Integer(1)));
        assert!(!fw.contains_key("T"), "the default title bar is written");
        assert_eq!(
            fw.get("TT"),
            Some(&Object::Array(vec![Object::String(Vec::new()), Object::text_string("Demo")]))
        );

        // Default screen parameters write no /SP.
        let plain = MediaRendition::new(MediaClip::new("clip.mp4", vec![0u8; 4]));
        assert!(!plain.build(None).unwrap().contains_key("SP"));
    }

    /// Table 283 requires `/F` when `/W` is 0: a floating window with no
    /// size is refused rather than written incomplete.
    #[test]
    fn test_floating_window_without_parameters_is_refused() {
        let rendition = MediaRendition::new(MediaClip::new("clip.mp4", vec![0u8; 4]))
            .with_screen_params(MediaScreenParams::new().with_window_type(WindowType::Floating));
        assert!(rendition.build(None).is_err());
    }

    /// §13.2.6.2 and §13.2.6.3: a play duration (Table 281) and a clip
    /// section's begin and end (Table 277) are media duration and media
    /// offset dictionaries, whose times are timespan dictionaries.
    #[test]
    fn test_durations_and_clip_sections_use_offset_and_timespan_dictionaries() {
        let timespan = |seconds: f64| {
            let mut t = HashMap::new();
            t.insert("Type".to_string(), Object::Name("Timespan".to_string()));
            t.insert("S".to_string(), Object::Name("S".to_string()));
            t.insert("V".to_string(), Object::Real(seconds));
            Object::Dictionary(t)
        };

        let play = MediaPlayParams::new()
            .with_duration(MediaDuration::Seconds(12.5))
            .build()
            .unwrap();
        let Some(Object::Dictionary(be)) = play.get("BE") else {
            panic!("no /BE: {play:?}");
        };
        let Some(Object::Dictionary(duration)) = be.get("D") else {
            panic!("no duration: {be:?}");
        };
        assert_eq!(duration.get("S"), Some(&Object::Name("T".to_string())));
        assert_eq!(duration.get("T"), Some(&timespan(12.5)));
        let infinite = MediaDuration::Infinite.build().unwrap();
        assert_eq!(infinite.get("S"), Some(&Object::Name("F".to_string())));
        assert!(!infinite.contains_key("T"));

        let section = MediaClipSection::new(
            Some(MediaOffset::Time(10.0)),
            Some(MediaOffset::Marker("Chapter Two".to_string())),
        )
        .build(ObjectRef::new(7, 0))
        .unwrap();
        assert_eq!(section.get("S"), Some(&Object::Name("MCS".to_string())));
        assert_eq!(section.get("D"), Some(&Object::Reference(ObjectRef::new(7, 0))));
        let Some(Object::Dictionary(be)) = section.get("BE") else {
            panic!("no /BE: {section:?}");
        };
        let Some(Object::Dictionary(begin)) = be.get("B") else {
            panic!("no begin offset: {be:?}");
        };
        assert_eq!(begin.get("S"), Some(&Object::Name("T".to_string())));
        assert_eq!(begin.get("T"), Some(&timespan(10.0)));
        let Some(Object::Dictionary(end)) = be.get("E") else {
            panic!("no end offset: {be:?}");
        };
        assert_eq!(end.get("S"), Some(&Object::Name("M".to_string())));
        assert_eq!(end.get("M"), Some(&Object::text_string("Chapter Two")));
        let frame = MediaOffset::Frame(20).build().unwrap();
        assert_eq!(frame.get("F"), Some(&Object::Integer(20)));

        // Tables 281 and 286: a negative timespan is not allowed.
        assert!(MediaDuration::Seconds(-1.0).build().is_err());
        assert!(MediaOffset::Time(f64::NAN).build().is_err());
    }

    /// ISO 32000-1 Table 279: a media play parameters dictionary holds
    /// only `/Type`, `/PL`, `/MH` and `/BE` at its top level. Volume, auto
    /// play and repeat count are entries of the MH/BE dictionaries
    /// (Table 280); written at the top level, a conforming reader ignores
    /// them.
    #[test]
    fn test_play_settings_are_written_inside_the_best_effort_dictionary() {
        let params = MediaPlayParams::new()
            .with_volume(0.7)
            .with_auto_play(false)
            .with_repeat(0); // infinite

        let dict = params.build().unwrap();

        for key in ["V", "A", "RC"] {
            assert!(!dict.contains_key(key), "/{key} at the top level");
        }
        let Some(Object::Dictionary(be)) = dict.get("BE") else {
            panic!("no /BE dictionary: {dict:?}");
        };
        assert_eq!(be.get("V"), Some(&Object::Integer(70)));
        assert_eq!(be.get("A"), Some(&Object::Boolean(false)));
        assert_eq!(be.get("RC"), Some(&Object::Real(0.0)));
    }

    #[test]
    fn test_media_rendition_new() {
        let clip = MediaClip::new("video.mp4", vec![]);
        let rendition = MediaRendition::new(clip);

        assert!(rendition.name.is_none());
        assert_eq!(rendition.play_params.volume, 1.0);
    }

    #[test]
    fn test_media_rendition_builder() {
        let clip = MediaClip::new("video.mp4", vec![]);
        let rendition = MediaRendition::new(clip)
            .with_name("Demo Video")
            .with_volume(0.8)
            .with_repeat(2);

        assert_eq!(rendition.name, Some("Demo Video".to_string()));
        assert_eq!(rendition.play_params.volume, 0.8);
        assert_eq!(rendition.play_params.repeat_count, 2);
    }

    #[test]
    fn test_media_rendition_build() {
        let clip = MediaClip::new("test.mp4", vec![]);
        let rendition = MediaRendition::new(clip).with_name("Test");

        let dict = rendition.build(None).unwrap();

        assert_eq!(dict.get("Type"), Some(&Object::Name("Rendition".to_string())));
        assert_eq!(dict.get("S"), Some(&Object::Name("MR".to_string())));
        assert!(dict.contains_key("N"));
    }

    #[test]
    fn test_screen_annotation_new() {
        let rect = Rect::new(72.0, 400.0, 320.0, 240.0);
        let clip = MediaClip::new("video.mp4", vec![]);
        let rendition = MediaRendition::new(clip);
        let screen = ScreenAnnotation::new(rect, rendition);

        assert_eq!(screen.rect.x, 72.0);
        assert_eq!(screen.rect.width, 320.0);
        assert!(screen.title.is_none());
    }

    #[test]
    fn test_screen_annotation_video() {
        let rect = Rect::new(100.0, 300.0, 640.0, 480.0);
        let screen = ScreenAnnotation::video(rect, "demo.mp4", vec![0u8; 100]);

        assert_eq!(screen.rendition.clip.filename, "demo.mp4");
        assert_eq!(screen.rendition.clip.content_type, Some("video/mp4".to_string()));
    }

    #[test]
    fn test_screen_annotation_audio() {
        let rect = Rect::new(100.0, 700.0, 200.0, 50.0);
        let screen = ScreenAnnotation::audio(rect, "music.mp3", vec![]);

        assert_eq!(screen.rendition.clip.content_type, Some("audio/mpeg".to_string()));
    }

    #[test]
    fn test_screen_annotation_builder() {
        let rect = Rect::new(72.0, 400.0, 320.0, 240.0);
        let screen = ScreenAnnotation::video(rect, "video.mp4", vec![])
            .with_title("Video Player")
            .with_rendition_name("Main Video")
            .with_volume(0.5)
            .with_repeat(0)
            .with_auto_play(false)
            .with_controls(true)
            .with_contents("Demo video content");

        assert_eq!(screen.title, Some("Video Player".to_string()));
        assert_eq!(screen.rendition.name, Some("Main Video".to_string()));
        assert_eq!(screen.rendition.play_params.volume, 0.5);
        assert_eq!(screen.rendition.play_params.repeat_count, 0);
        assert!(!screen.rendition.play_params.auto_play);
        assert!(screen.rendition.play_params.show_controls);
        assert_eq!(screen.contents, Some("Demo video content".to_string()));
    }

    #[test]
    fn test_screen_annotation_build() {
        let rect = Rect::new(72.0, 400.0, 320.0, 240.0);
        let screen = ScreenAnnotation::video(rect, "test.mp4", vec![]).with_title("Test Video");

        let dict = screen.build(&[]);

        assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
        assert_eq!(dict.get("Subtype"), Some(&Object::Name("Screen".to_string())));
        assert!(dict.contains_key("Rect"));
        assert!(dict.contains_key("T")); // Title
        assert!(dict.contains_key("A")); // Action
        assert!(dict.contains_key("MK")); // Appearance
    }

    #[test]
    fn test_window_type_values() {
        assert_eq!(WindowType::Floating.pdf_value(), 0);
        assert_eq!(WindowType::FullScreen.pdf_value(), 1);
        assert_eq!(WindowType::Hidden.pdf_value(), 2);
        assert_eq!(WindowType::Annotation.pdf_value(), 3);
    }

    #[test]
    fn test_rendition_operation_values() {
        assert_eq!(RenditionOperation::Play.pdf_value(), 0);
        assert_eq!(RenditionOperation::Stop.pdf_value(), 1);
        assert_eq!(RenditionOperation::Pause.pdf_value(), 2);
        assert_eq!(RenditionOperation::Resume.pdf_value(), 3);
        assert_eq!(RenditionOperation::PlayAssociate.pdf_value(), 4);
    }

    #[test]
    fn test_temporal_access_names() {
        assert_eq!(TemporalAccess::Random.pdf_name(), "Random");
        assert_eq!(TemporalAccess::Sequential.pdf_name(), "Sequential");
    }
}
